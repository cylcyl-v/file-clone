import argparse
import asyncio
import aiohttp
import json
import os
import statistics
import pandas as pd
import re
API_KEY = "pk-4fa7c33f-aa49-46bd-a43d-ae599f84dbae"
API_URL = "https://modelservice.jdcloud.com/v1"

os.environ["OPENAI_API_KEY"] = API_KEY
os.environ["OPENAI_API_BASE"] = API_URL
HEADERS = {
    "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
    "Content-Type": "application/json",
}
def parse_arguments():
    parser = argparse.ArgumentParser(description="Check semantic consistency between 'answer' and 'prediction'")
    parser.add_argument('--input_file', type=str, required=True, help="Path to input Excel (.xlsx) or JSONL file")
    parser.add_argument('--output_jsonl', type=str, default="consistency_results.jsonl", help="Path to save output JSONL")
    parser.add_argument('--model', type=str, default="gemini-2.5-flash", help="Model to use")
    parser.add_argument('--batch_size', type=int, default=20, help="Number of samples per request batch")
    parser.add_argument('--concurrency', type=int, default=20, help="Number of concurrent requests")
    return parser.parse_args()

def build_batch_prompt(batch):
    """
    构建批量 prompt，每个 pair 独立说明
    """
    prompt = (
        "You will be given multiple pairs of answers. "
        "For each pair, evaluate whether the prediction correctly expresses the meaning of the ground-truth.\n\n"
        "Special Rule for multiple-choice style ground-truth:\n"
        "- The ground-truth may include an option label (e.g., 'A.') followed by an explanation (e.g., 'A. Apple').\n"
        "- A prediction is considered correct if:\n"
        "  1) It gives the correct option label (e.g., 'A'), OR\n"
        "  2) It gives the correct explanation text (e.g., 'Apple'), even without the option label.\n\n"
        "Instructions:\n"
        "- Focus on semantic consistency.\n"
        "- Extra details in the prediction are acceptable as long as they do not contradict the ground-truth.\n"
        "- Output a single integer (0 or 1) for each pair, one per line:\n"
        "  - 1 means fully consistent\n"
        "  - 0 means completely inconsistent\n"
        # "  - Values between 0 and 1 mean partial consistency\n\n"
        "Reply ONLY with the numbers, one per line, in the same order.\n\n"
    )

    for idx, (gt, pred) in enumerate(batch, start=1):
        prompt += f"Pair {idx}:\n"
        prompt += f"Ground-truth: \"{gt}\"\n"
        prompt += f"Prediction: \"{pred}\"\n\n"

    return prompt

async def check_similarity_batch(session, batch, system_prompt, model):
    """批量推理，一个请求处理多个 (gt_answer, prediction)"""
    user_prompt = build_batch_prompt(batch)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 2000
    }

    try:
        async with session.post(API_URL, json=payload, headers=HEADERS, timeout=120) as resp:
            if resp.status == 200:
                data = await resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                # 只提取数字
                numbers = re.findall(r"\d*\.\d+|\d+", text)
                return [float(x) for x in numbers]
            else:
                err = await resp.text()
                print(f"❌ Error {resp.status}: {err}")
                return [-1.0] * len(batch)
    except Exception as e:
        print(f"❌ Exception: {str(e)}")
        return [-1.0] * len(batch)

async def worker(name, session, queue, fout, system_prompt, model):
    """并发 worker：从队列里取 batch，推理后写文件"""
    while True:
        item = await queue.get()
        if item is None:
            break

        idx, chunk = item
        # print(f"⚡ Worker {name}: 正在处理样本 {idx[0]+1} 到 {idx[1]}")

        # 只挑选需要上传的
        batch_pairs = []
        batch_indices = []
        for j, record in enumerate(chunk):
            score = record.get("similarity_score", None)
            if score is None or (isinstance(score, (int, float)) and score < 0):
                option = str(record.get("answer", "")).strip()
                gt = str(record.get("answer", "")).strip() + ' ' + str(record.get(option, "")).strip()
                # print(gt)
                pred = str(record.get("prediction", "")).strip().replace("</think>", "")
                batch_pairs.append((gt, pred) if gt and pred else ("", ""))
                batch_indices.append(j)

        # 如果需要上传，才请求 GPT-4o
        scores = []
        if batch_pairs:
            scores = await check_similarity_batch(session, batch_pairs, system_prompt, model)

        # 写回结果
        for j, record in enumerate(chunk):
            if j in batch_indices:  # 补充 GPT-4o 得到的分数
                score = scores[batch_indices.index(j)] if batch_indices.index(j) < len(scores) else -1.0
                try:
                    score = float(score)
                except:
                    score = -1.0
                record["similarity_score"] = score
            # 否则保留已有分数不变

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

        fout.flush()
        queue.task_done()

async def process_all(samples, system_prompt, model, output_path, batch_size=10, concurrency=5):
    queue = asyncio.Queue()
    async with aiohttp.ClientSession() as session:
        with open(output_path, "w", encoding="utf-8") as fout:
            # 启动 worker
            workers = [asyncio.create_task(worker(i, session, queue, fout, system_prompt, model))
                       for i in range(concurrency)]

            # 分批放入队列
            for i in range(0, len(samples), batch_size):
                chunk = samples[i:i+batch_size]
                queue.put_nowait(((i, min(i+batch_size, len(samples))), chunk))

            await queue.join()

            # 停止 worker
            for _ in workers:
                queue.put_nowait(None)
            await asyncio.gather(*workers)

    # 统计平均分
    with open(output_path, "r", encoding="utf-8") as f:
        scores = [json.loads(line).get("similarity_score", 0.0) for line in f]
    avg_score = statistics.mean([s for s in scores if isinstance(s, (int, float))]) if scores else 0.0
    print(f"✅ 全部完成！平均相似度: {avg_score:.4f} | 结果已保存至 {output_path}")
    return avg_score


if __name__ == "__main__":
    args = parse_arguments()

    # 读取输入文件
    samples = []
    if args.input_file.endswith(".xlsx"):
        df = pd.read_excel(args.input_file)
        samples = df.to_dict(orient="records")
    elif args.input_file.endswith(".jsonl"):
        with open(args.input_file, "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]
    else:
        raise ValueError("输入文件必须是 .xlsx 或 .jsonl 格式")

    print(f"🧠 准备处理 {len(samples)} 个样本...")
    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)

    avg = asyncio.run(process_all(
        samples,
        system_prompt="You are an evaluator. Judge how consistent a model prediction is with a ground-truth short answer.",
        model=args.model,
        output_path=args.output_jsonl,
        batch_size=args.batch_size,
        concurrency=args.concurrency
    ))

    print(f"🎯 最终平均分: {avg:.4f}")