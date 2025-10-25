export LMUData=/pfs/shared_eval/datasets

torchrun --master_port=12015 --nproc-per-node=4 run.py --model Bagel-7B --data MME
# torchrun --master_port=12015 --nproc-per-node=4 run.py --model Bagel-7B --data MME ChartQA_TEST DocVQA_TEST MMMU_TEST INFOVQA_TEST