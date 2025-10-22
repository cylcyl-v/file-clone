#!/usr/bin/env bash
set -euo pipefail

# One-click wrapper for VLMEval Geneval
# Usage:
#   bash scripts/run_vlmeval_oneclick.sh --dataset geneval --model Bagel-7B-gen
# Optional:
#   [--gpus N] [--model-args '<json>'] [--metadata <path>] [--num-images K] [--mmdet-config <cfg.py>]
#
# Output root is fixed to: ./outputs/{dataset}/{model}

# ===== defaults (edit if needed) =====
DATASET=""
MODEL=""
GPUS=1
MODEL_ARGS="{}"
META=""
NUM_IMAGES=4
RESOLUTION=512
MMDET_CFG_DEFAULT="/pfs/lichenyi/workspace/mmdetection-3.3/configs/mask2former/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py"
MMDET_CFG="$MMDET_CFG_DEFAULT"

# absolute torchrun from your envs
BAGEL_TORCHRUN="/pfs/lichenyi/miniconda3/envs/bagel/bin/torchrun"
MMDET_TORCHRUN="/pfs/lichenyi/miniconda3/envs/mmdet2/bin/torchrun"
MMDET_PY="/pfs/lichenyi/miniconda3/envs/mmdet2/bin/python"

# repo root (assuming this script lives under ./scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ===== arg parsing =====
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --model-args) MODEL_ARGS="$2"; shift 2;;
    --metadata) META="$2"; shift 2;;
    --num-images) NUM_IMAGES="$2"; shift 2;;
    --resolution) RESOLUTION="$2"; shift 2;;
    --mmdet-config) MMDET_CFG="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ -z "${DATASET}" || -z "${MODEL}" ]]; then
  echo "Usage: $0 --dataset geneval --model <name> [--gpus N] [--model-args '<json>'] [--metadata <path>] [--num-images K] [--mmdet-config <cfg.py>]"
  exit 1
fi

# currently only geneval is supported by this wrapper
if [[ "${DATASET}" != "geneval" ]]; then
  echo "ERROR: only --dataset geneval is supported in this wrapper."
  exit 1
fi

if [[ ! -f "${MMDET_CFG}" ]]; then
  echo "ERROR: mmdet config not found: ${MMDET_CFG}"
  exit 1
fi

if [[ ! -x "${BAGEL_TORCHRUN}" ]]; then
  echo "ERROR: torchrun not found at ${BAGEL_TORCHRUN}"
  exit 1
fi
if [[ ! -x "${MMDET_TORCHRUN}" ]]; then
  echo "ERROR: torchrun not found at ${MMDET_TORCHRUN}"
  exit 1
fi
if [[ ! -x "${MMDET_PY}" ]]; then
  echo "ERROR: python not found at ${MMDET_PY}"
  exit 1
fi

# ===== derive outputs =====
OUTROOT="/pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval/train_qwendit_unify_stage1/0000066000"
mkdir -p "${OUTROOT}"

# ===== helpers =====
free_port() {
  # choose a random high port; avoids common conflicts
  echo $(( ( RANDOM % 20000 ) + 30000 ))
}
PORT1="$(free_port)"
PORT2="$(free_port)"

echo "=================================================="
echo "Dataset      : ${DATASET}"
echo "Model        : ${MODEL}"
echo "GPUs         : ${GPUS}"
echo "Num Images   : ${NUM_IMAGES}"
echo "RESOLUTION   : ${RESOLUTION}"
echo "MMDet Config : ${MMDET_CFG}"
echo "OUTROOT      : ${OUTROOT}"
echo "REPO_ROOT    : ${REPO_ROOT}"
echo "=================================================="

# # ===== Step 1: generate =====
# echo "Step 1/3: Generating images with ${MODEL} ..."
# torchrun \
#   --nnodes=1 \
#   --node_rank=0 \
#   --nproc_per_node="${GPUS}" \
#   --master_addr=127.0.0.1 \
#   --master_port="${PORT1}" \
#   -m vlmeval.tasks.geneval.geneval_generate \
#   --model "${MODEL}" \
#   --model-args "${MODEL_ARGS}" \
#   --output-root "${OUTROOT}" \
#   --num-images "${NUM_IMAGES}" \
#   --resolution "${RESOLUTION}" \
#   ${META:+--metadata "${META}"}

# ===== Step 2: evaluate (detection) =====
echo "Step 2/3: Evaluating detections ..."
"${MMDET_TORCHRUN}" \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${GPUS}" \
  --master_addr=127.0.0.1 \
  --master_port="${PORT2}" \
  "${REPO_ROOT}/vlmeval/tasks/geneval/geneval_eval.py" \
  "${OUTROOT}/generation" \
  --outfile "${OUTROOT}/results.jsonl" \
  --model-config "${MMDET_CFG}"

# ===== Step 3: calculate metrics =====
echo "Step 3/3: Calculating metrics ..."
"${MMDET_PY}" "${REPO_ROOT}/vlmeval/tasks/geneval/geneval_calculate.py" "${OUTROOT}/results.jsonl"

echo "Done."
echo "Images  : ${OUTROOT}/images"
echo "Results : ${OUTROOT}/results.jsonl"
