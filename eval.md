# 样例

激活预下载的模型和数据集:
```bash
export HF_HOME=/pfs/shared_eval/hf_home
export LMUData=/pfs/shared_eval/datasets
```

## 仅推理
Infer model `Qwen2.5-VL-3B-Instruct` on benchmark `MME`, save results to work dir `/path/to/your/work/dir`:
```bash
export WORK_DIR=/path/to/your/work/dir
CUDA_VISIBLE_DEVICES=1 python run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose --mode infer --work-dir $WORK_DIR
```

## 仅评测 
Locally deploy a judger LLM, *e.g.* `Qwen/Qwen3-30B-A3B-Instruct-2507`:
```bash
lmdeploy serve api_server Qwen/Qwen3-30B-A3B-Instruct-2507 --server-port 23456
export OPENAI_API_KEY=sk-123456
export OPENAI_API_BASE=http://0.0.0.0:23456/v1/chat/completions
export LOCAL_LLM=Qwen/Qwen3-30B-A3B-Instruct-2507
```
Then evaluate the results of `Qwen2.5-VL-3B-Instruct`:
```bash
export WORK_DIR=/path/to/your/work/dir
CUDA_VISIBLE_DEVICES=1 python run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose --work-dir $WORK_DIR --reuse 
```

## 推理和评测
Locally deploy a judger LLM, *e.g.* `Qwen/Qwen3-30B-A3B-Instruct-2507`:
```bash
lmdeploy serve api_server Qwen/Qwen3-30B-A3B-Instruct-2507 --server-port 23456
export OPENAI_API_KEY=sk-123456
export OPENAI_API_BASE=http://0.0.0.0:23456/v1/chat/completions
export LOCAL_LLM=Qwen/Qwen3-30B-A3B-Instruct-2507
```
Then infer and evaluate `Qwen2.5-VL-3B-Instruct` on benchmark `MME`, save results to `/path/to/your/work/dir`:
```bash
export WORK_DIR=/path/to/your/work/dir
CUDA_VISIBLE_DEVICES=1 python run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose --work-dir $WORK_DIR
```

## 多卡并行推理
可以使用torchrun在多卡上进行数据并行的推理，如在0、1号GPU上起2个模型实例
```bash
export WORK_DIR=/path/to/your/work/dir
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node=2 run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose --work-dir $WORK_DIR
```
也可以对模型进行切分，如在0、1、2、3号GPU上起2个模型实例，每个实例占2卡
```bash
export WORK_DIR=/path/to/your/work/dir
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node=2 run.py --data MME --model Qwen2.5-VL-3B-Instruct --verbose --work-dir $WORK_DIR
```