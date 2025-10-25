#!/usr/bin/env bash
set -euo pipefail

# One-click wrapper for VLMEval Geneval
# Usage:
#   bash scripts/run_geneval_eval.sh --gpus 2

# ===== defaults (edit if needed) =====
DATASET="geneval"
GPUS=1
META=""
MMDET_CFG_DEFAULT="/pfs/lichenyi/workspace/mmdetection-3.3/configs/mask2former/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py"
MMDET_CFG="$MMDET_CFG_DEFAULT"

# absolute torchrun from your envs
MMDET_TORCHRUN="/pfs/lichenyi/miniconda3/envs/mmdet2/bin/torchrun"
MMDET_PY="/pfs/lichenyi/miniconda3/envs/mmdet2/bin/python"

# repo root (assuming this script lives under ./scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ===== derive outputs =====
OUTROOT="./outputs/geneval/UnifyModelEval/train_qwendit_unify_stage1/0000066000"
mkdir -p "${OUTROOT}"


# ===== arg parsing =====
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) OUTROOT="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --metadata) META="$2"; shift 2;;
    --mmdet-config) MMDET_CFG="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ ! -f "${MMDET_CFG}" ]]; then
  echo "ERROR: mmdet config not found: ${MMDET_CFG}"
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
# ===== helpers =====
free_port() {
  # choose a random high port; avoids common conflicts
  echo $(( ( RANDOM % 20000 ) + 30000 ))
}
PORT1="$(free_port)"
PORT2="$(free_port)"

echo "=================================================="
echo "Dataset      : ${DATASET}"
echo "GPUs         : ${GPUS}"
echo "MMDet Config : ${MMDET_CFG}"
echo "OUTROOT      : ${OUTROOT}"
echo "REPO_ROOT    : ${REPO_ROOT}"
echo "=================================================="

# ===== Step 1: evaluate (detection) =====
echo "Step 1/2: Evaluating detections ..."
"${MMDET_TORCHRUN}" \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${GPUS}" \
  --master_port="${PORT2}" \
  "${REPO_ROOT}/vlmeval/tasks/geneval/geneval_eval.py" \
  "${OUTROOT}/generation" \
  --outfile "${OUTROOT}/results.jsonl"  \
  --model-config "${MMDET_CFG}"

# ===== Step 2: calculate metrics =====
echo "Step 2/2: Calculating metrics ..."
"${MMDET_PY}" "${REPO_ROOT}/vlmeval/tasks/geneval/geneval_calculate.py" "${OUTROOT}/results.jsonl"

echo "Done."
echo "Images  : ${OUTROOT}/images"
echo "Results : ${OUTROOT}/results.jsonl"
