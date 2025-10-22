# for ITER in $(seq 144000 6000 151000); do
#   PAD=$(printf "%010d" "${ITER}")
#   DIR="/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
#   python scripts/eval_CoCo.py --input_file "${DIR}/UnifyModelEval_COCO_VAL.xlsx" || true
#   python scripts/eval_CoCo.py --input_file "${DIR}/consistency_results.jsonl"     || true
# done

# for ITER in $(seq 156000 6000 163000); do
#   PAD=$(printf "%010d" "${ITER}")
#   DIR="/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
#   python scripts/eval_CoCo.py --input_file "${DIR}/UnifyModelEval_COCO_VAL.xlsx" || true
#   python scripts/eval_CoCo.py --input_file "${DIR}/consistency_results.jsonl"     || true
# done

for ITER in $(seq 186000 6000 187000); do
  PAD=$(printf "%010d" "${ITER}")
  DIR="/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
  python scripts/eval_CoCo.py --input_file "${DIR}/UnifyModelEval_COCO_VAL.xlsx" || true
  python scripts/eval_CoCo.py --input_file "${DIR}/consistency_results.jsonl"     || true
done

# ITER=108000
# PAD=$(printf "%010d" "${ITER}")
# DIR="/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/${PAD}"
# python scripts/eval_CoCo.py --input_file "${DIR}/UnifyModelEval_COCO_VAL.xlsx" || true
# python scripts/eval_CoCo.py --input_file "${DIR}/consistency_results.jsonl"     || true