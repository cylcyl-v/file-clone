# environment paths
export LMUData=/pfs/shared_eval/datasets

# CUDA_VISIBLE_DEVICES=1 python run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose
# torchrun --master_port=12010 --nproc-per-node=2 run.py --data MME --model Bagel-7B

CKPT_DIR="/pfs/mgq/github/UnifyDiT/outputs/ckpts/train_qwendit_unify_interleave_stage1p5"
ITER=30000

EXP_NAME="$(basename "$CKPT_DIR")"          
ITER_PADDED="$(printf '%010d' "$ITER")"  
BASE="/pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval"

OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_generation_1.json --ckpt-iter ${ITER} --ckpt-dir ${CKPT_DIR} 
# bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

PAD=$(printf "%010d" "${ITER}")

IMAGE_ROOT_PATH="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_interleave_stage1p5/${PAD}/generation"
IMAGE_ROOT="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_interleave_stage1p5/${PAD}"
RESOLUTION=256
PIC_NUM=${PIC_NUM:-4}
PROCESSES=${PROCESSES:-2}
PORT=${PORT:-29500}

# /pfs/lichenyi/miniconda3/envs/bagel/bin/python /pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py --root ${IMAGE_ROOT_PATH}


ACCELERATE_MIXED_PRECISION=fp16 \
/pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" \
  /pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py \
  --image-root-path "$IMAGE_ROOT_PATH" \
  --resolution "$RESOLUTION" \
  --pic-num "$PIC_NUM" \
  --vqa-model mplug \
  --res-path "${IMAGE_ROOT}/outputs.txt" \


# ITER=168000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# # /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_generation_1.json --ckpt-iter ${ITER} --ckpt-dir ${CKPT_DIR} 
# bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# # /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

# PAD=$(printf "%010d" "${ITER}")

# IMAGE_ROOT_PATH="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}/generation"
# IMAGE_ROOT="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
# RESOLUTION=256
# PIC_NUM=${PIC_NUM:-4}
# PROCESSES=${PROCESSES:-2}
# PORT=${PORT:-29500}

# /pfs/lichenyi/miniconda3/envs/bagel/bin/python  /pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py --root ${IMAGE_ROOT_PATH}


# ACCELERATE_MIXED_PRECISION=fp16 \
# /pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" \
#   /pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py \
#   --image-root-path "$IMAGE_ROOT_PATH" \
#   --resolution "$RESOLUTION" \
#   --pic-num "$PIC_NUM" \
#   --vqa-model mplug \
#   --res-path "${IMAGE_ROOT}/outputs.txt" \

# ITER=172000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# # /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_generation_1.json --ckpt-iter ${ITER} --ckpt-dir ${CKPT_DIR} 
# # bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# # /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

# PAD=$(printf "%010d" "${ITER}")

# IMAGE_ROOT_PATH="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}/generation"
# IMAGE_ROOT="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
# RESOLUTION=256
# PIC_NUM=${PIC_NUM:-4}
# PROCESSES=${PROCESSES:-2}
# PORT=${PORT:-29500}

# /pfs/lichenyi/miniconda3/envs/bagel/bin/python  /pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py --root ${IMAGE_ROOT_PATH}


# ACCELERATE_MIXED_PRECISION=fp16 \
# /pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" \
#   /pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py \
#   --image-root-path "$IMAGE_ROOT_PATH" \
#   --resolution "$RESOLUTION" \
#   --pic-num "$PIC_NUM" \
#   --vqa-model mplug \
#   --res-path "${IMAGE_ROOT}/outputs.txt" \

# ITER=176000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# # /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_generation_1.json --ckpt-iter ${ITER} --ckpt-dir ${CKPT_DIR} 
# # bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# # /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

# PAD=$(printf "%010d" "${ITER}")

# IMAGE_ROOT_PATH="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}/generation"
# IMAGE_ROOT="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
# RESOLUTION=256
# PIC_NUM=${PIC_NUM:-4}
# PROCESSES=${PROCESSES:-2}
# PORT=${PORT:-29500}

# /pfs/lichenyi/miniconda3/envs/bagel/bin/python  /pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py --root ${IMAGE_ROOT_PATH}


# ACCELERATE_MIXED_PRECISION=fp16 \
# /pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" \
#   /pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py \
#   --image-root-path "$IMAGE_ROOT_PATH" \
#   --resolution "$RESOLUTION" \
#   --pic-num "$PIC_NUM" \
#   --vqa-model mplug \
#   --res-path "${IMAGE_ROOT}/outputs.txt" \

# ITER=180000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# # /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_generation_1.json --ckpt-iter ${ITER} --ckpt-dir ${CKPT_DIR} 
# # bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# # /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

# PAD=$(printf "%010d" "${ITER}")

# IMAGE_ROOT_PATH="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}/generation"
# IMAGE_ROOT="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
# RESOLUTION=256
# PIC_NUM=${PIC_NUM:-4}
# PROCESSES=${PROCESSES:-2}
# PORT=${PORT:-29500}

# /pfs/lichenyi/miniconda3/envs/bagel/bin/python  /pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py --root ${IMAGE_ROOT_PATH}


# ACCELERATE_MIXED_PRECISION=fp16 \
# /pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" \
#   /pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py \
#   --image-root-path "$IMAGE_ROOT_PATH" \
#   --resolution "$RESOLUTION" \
#   --pic-num "$PIC_NUM" \
#   --vqa-model mplug \
#   --res-path "${IMAGE_ROOT}/outputs.txt" \

# ITER=184000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# # /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_generation_1.json --ckpt-iter ${ITER} --ckpt-dir ${CKPT_DIR} 
# # bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# # /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

# PAD=$(printf "%010d" "${ITER}")

# IMAGE_ROOT_PATH="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}/generation"
# IMAGE_ROOT="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
# RESOLUTION=256
# PIC_NUM=${PIC_NUM:-4}
# PROCESSES=${PROCESSES:-2}
# PORT=${PORT:-29500}

# /pfs/lichenyi/miniconda3/envs/bagel/bin/python  /pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py --root ${IMAGE_ROOT_PATH}


# ACCELERATE_MIXED_PRECISION=fp16 \
# /pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" \
#   /pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py \
#   --image-root-path "$IMAGE_ROOT_PATH" \
#   --resolution "$RESOLUTION" \
#   --pic-num "$PIC_NUM" \
#   --vqa-model mplug \
#   --res-path "${IMAGE_ROOT}/outputs.txt" \