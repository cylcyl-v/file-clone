INPUT_DIR="/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/0000168000/T20251019_G78f0a75a"
OUTPUT_DIR="/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/0000168000/UnifyModelEval_COCO_VAL.xlsx"
python /pfs/lichenyi/station/VLMEval/scripts/merge_pkl.py --input-dir ${INPUT_DIR} --out ${OUTPUT_DIR}

python /pfs/lichenyi/station/VLMEval/scripts/copy_xlsx.py \
  --src "/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/0000082000/T20251014_G78f0a75a/UnifyModelEval_COCO_VAL.xlsx" \
  --dst ${OUTPUT_DIR} \