# environment paths
export LMUData=/pfs/shared_eval/datasets

# CUDA_VISIBLE_DEVICES=1 python run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose
# torchrun --master_port=12010 --nproc-per-node=2 run.py --data MME --model Bagel-7B

CKPT_DIR="/pfs/mgq/github/UnifyDiT/outputs/ckpts/train_qwendit_unify_interleave_stage1p5"
CKPT_ITER=2000

EXP_NAME="$(basename "$CKPT_DIR")"          
ITER_PADDED="$(printf '%010d' "$CKPT_ITER")"  
BASE="./outputs/geneval/UnifyModelEval"

OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# /pfs/lichenyi/miniconda3/envs/unified/bin/torchrun --master_port=12015 --nproc-per-node=2 run.py --config /pfs/lichenyi/station/VLMEval/config/unify_8b_understand_1.json --ckpt-iter ${CKPT_ITER} --ckpt-dir ${CKPT_DIR} 
bash /pfs/lichenyi/station/VLMEval/scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 
# /pfs/lichenyi/miniconda3/envs/unified/bin/python /pfs/lichenyi/station/VLMEval/scripts/geneval_visualize.py

# CKPT_ITER=176000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$CKPT_ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 

# CKPT_ITER=180000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$CKPT_ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 

# CKPT_ITER=184000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$CKPT_ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 

# CKPT_ITER=188000

# EXP_NAME="$(basename "$CKPT_DIR")"          
# ITER_PADDED="$(printf '%010d' "$CKPT_ITER")"  
# BASE="./outputs/geneval/UnifyModelEval"

# OUTPUT_DIR="$BASE/$EXP_NAME/$ITER_PADDED"

# bash scripts/run_geneval_eval.sh  --gpus 2 --output-dir ${OUTPUT_DIR} 