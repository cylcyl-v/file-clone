import argparse
import asyncio
import aiohttp
import json
import os
import statistics
import pandas as pd
import re
from typing import List, Tuple, Any

# ==== 可配置：从环境变量读取，未设置则使用默认 ====
API_BASE = os.environ.get("OPENAI_API_BASE", "https://modelservice.jdcloud.com/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "pk-4fa7c33f-aa49-46bd-a43d-ae599f84dbae")  # 运行前请确保已设置
CHAT_COMPLETIONS_URL = f"{API_BASE.rstrip('/')}/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

def extract_assistant_text(resp_json) -> str:
    """
    兼容多种 OpenAI 兼容网关的返回结构，统一抽出 assistant 文本：
    - 标准：choices[0].message.content == str
    - 结构化：choices[0].message.content == list[ {type:'text', text:'...'}, ...]
    - 偶发：choices[0].message.content == dict / 或 choices[0].text / resp_json.output_text
    """
    try:
        choices = resp_json.get("choices") or []
        if not choices:
            # 兜底：直接把整体 JSON 打回字符串，避免 None
            return json.dumps(resp_json, ensure_ascii=False)

        ch = choices[0]

        # 标准 OpenAI chat 结构
        msg = ch.get("message") or {}
        content = msg.get("content")

        # 1) content 是纯字符串
        if isinstance(content, str):
            return content

        # 2) content 是列表（多段）
        if isinstance(content, list):
            parts = []
            for seg in content:
                if isinstance(seg, str):
                    parts.append(seg)
                elif isinstance(seg, dict):
                    # 常见键：text / content / value
                    for k in ("text", "content", "value"):
                        v = seg.get(k)
                        if isinstance(v, str):
                            parts.append(v)
            if parts:
                return "\n".join(parts)

        # 3) content 是单个 dict
        if isinstance(content, dict):
            for k in ("text", "content", "value"):
                v = content.get(k)
                if isinstance(v, str):
                    return v

        # 4) 一些网关把文本放在 choice 层级的 text
        if isinstance(ch.get("text"), str):
            return ch["text"]

        # 5) 有的直接放在顶层 output_text
        if isinstance(resp_json.get("output_text"), str):
            return resp_json["output_text"]

    except Exception:
        pass

    return ""


def parse_arguments():
    parser = argparse.ArgumentParser(description="Check semantic consistency between 'answer' and 'prediction'")
    parser.add_argument('--input_file', type=str, required=True, help="Path to input Excel (.xlsx) or JSONL file")
    parser.add_argument('--output_jsonl', type=str, default="consistency_results.jsonl",
                        help="Output JSONL file name (will be placed next to input_file)")
    parser.add_argument('--model', type=str, default="Gemini-2.5-flash",
                        help="Model name as recognized by your OpenAI-compatible gateway")
    parser.add_argument('--batch_size', type=int, default=5, help="Number of samples per request batch")
    parser.add_argument('--concurrency', type=int, default=1, help="Number of concurrent requests")
    return parser.parse_args()

def normalize_gts(val: Any) -> List[str]:
    """
    将各种可能形式的 ground-truth（answer）统一为 List[str]
    支持：
      - 已是 list[str]
      - 是 JSON 字符串（形如 '["a","b"]'）
      - 多行/分隔字符串（按 \n / || / ; 分割）
      - 其他类型 -> 转字符串后作为单元素列表（若非空）
    """
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip() != ""]
    if isinstance(val, str):
        s = val.strip()
        if s == "":
            return []
        # 如果看起来像 JSON 列表，尝试解析
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip() != ""]
            except Exception:
                pass
        # 常见分隔符：换行 / || / ; 
        parts = re.split(r"\n+|\s*\|\|\s*|\s*;\s*", s)
        parts = [p.strip() for p in parts if p.strip() != ""]
        if parts:
            return parts
        return [s]
    # 其他类型兜底
    s = str(val).strip()
    return [s] if s else []

def build_batch_prompt(batch: List[Tuple[List[str], str]]) -> str:
    """
    构建批量 prompt：batch = [([gt1, gt2, ...], pred), ...]
    """
    prompt = (
        "You will be given multiple caption evaluation tasks.\n"
        "For each task:\n"
        "- You will be given several ground-truth captions (short human-written descriptions).\n"
        "- You will also be given a prediction caption (longer machine-generated description).\n\n"
        "Instructions:\n"
        "- Focus on semantic consistency: does the prediction capture the meaning of the ground-truth captions?\n"
        "- Extra details in the prediction are acceptable as long as they do not contradict the ground-truth.\n"
        "- Consider ALL ground-truth captions together as reference.\n"
        "- Output a single floating point number between 0 and 1 for each task, one per line:\n"
        "  - 1 means fully consistent\n"
        "  - 0 means completely inconsistent\n"
        "  - Values between 0 and 1 mean partial consistency\n\n"
        "Reply ONLY with the numbers, one per line, in the same order.\n\n"
    )
    for idx, (gt_list, pred) in enumerate(batch, start=1):
        prompt += f"Task {idx}:\n"
        prompt += "Ground-truth captions:\n"
        for gt in gt_list:
            prompt += f"- {gt}\n"
        prompt += f"Prediction:\n{pred}\n\n"
    return prompt

def parse_scores_safely(text: str, n_expected: int) -> List[float]:
    """
    逐行优先解析，保障不把 'Task 1:' 的 '1' 当成分数。
    仅提取 [0,1] 间的数值，按行顺序取前 n_expected 个。
    不足时全局回退再补 -1.0。
    """
    scores: List[float] = []
    line_pat = re.compile(r"(?<![\d.])(0(?:\.\d+)?|1(?:\.0+)?)")
    for line in text.strip().splitlines():
        m = line_pat.search(line)
        if m:
            try:
                v = float(m.group(1))
                if 0.0 <= v <= 1.0:
                    scores.append(v)
            except Exception:
                pass
        if len(scores) >= n_expected:
            break
    if len(scores) < n_expected:
        # 回退：全局搜，补足需要数量
        all_found = [float(x) for x in line_pat.findall(text)]
        for v in all_found:
            if len(scores) >= n_expected:
                break
            scores.append(v)
    # 不足补 -1.0
    if len(scores) < n_expected:
        scores.extend([-1.0] * (n_expected - len(scores)))
    # 超出截断
    return scores[:n_expected]

async def check_similarity_batch(session: aiohttp.ClientSession,
                                 batch: List[Tuple[List[str], str]],
                                 system_prompt: str,
                                 model: str) -> List[float]:
    """批量推理，一个请求处理多个 (gt_list, prediction)"""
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
        async with session.post(CHAT_COMPLETIONS_URL, json=payload, headers=HEADERS, timeout=120) as resp:
            if resp.status == 200:
                data = await resp.json()
                text = extract_assistant_text(data)
                if not isinstance(text, str):
                    text = str(text)
                text = text.strip()
                return parse_scores_safely(text, n_expected=len(batch))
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
        print(f"⚡ Worker {name}: 正在处理样本 {idx[0]+1} 到 {idx[1]}")

        # 组装需要推理的样本
        batch_pairs: List[Tuple[List[str], str]] = []
        batch_map_idx: List[int] = []  # 记录chunk内的下标 -> 批次下标
        for j, record in enumerate(chunk):
            score = record.get("similarity_score", None)
            if score is None or (isinstance(score, (int, float)) and score < 0):
                # 兼容 'answer' 字段
                gt_raw = record.get("answer", "")
                gts = normalize_gts(gt_raw)
                pred = str(record.get("prediction", "")).strip()
                # 只对有效样本请求；否则直接记 -1
                if gts and pred:
                    batch_pairs.append((gts, pred))
                    batch_map_idx.append(j)
                else:
                    record["similarity_score"] = -1.0

        # 发送请求
        scores: List[float] = []
        if batch_pairs:
            scores = await check_similarity_batch(session, batch_pairs, system_prompt, model)

        # 将分数写回对应记录
        for local_pos, j in enumerate(batch_map_idx):
            try:
                record = chunk[j]
                record["similarity_score"] = float(scores[local_pos]) if local_pos < len(scores) else -1.0
            except Exception:
                chunk[j]["similarity_score"] = -1.0

        # 输出到文件（逐行 JSONL）
        for record in chunk:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        fout.flush()

        queue.task_done()

async def process_all(samples, system_prompt, model, output_path, batch_size=5, concurrency=5):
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

    # 统计平均分（仅统计 >=0 的有效分）
    with open(output_path, "r", encoding="utf-8") as f:
        raw_scores = []
        for line in f:
            try:
                s = json.loads(line).get("similarity_score", -1.0)
                if isinstance(s, (int, float)) and s >= 0:
                    raw_scores.append(float(s))
            except Exception:
                pass
    avg_score = statistics.mean(raw_scores) if raw_scores else 0.0
    print(f"✅ 全部完成！有效样本数: {len(raw_scores)} | 平均相似度: {avg_score:.4f} | 结果已保存至 {output_path}")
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

    # 输出路径：与输入文件同目录
    input_dir = os.path.dirname(os.path.abspath(args.input_file)) or "."
    out_name = os.path.basename(args.output_jsonl) if args.output_jsonl else "consistency_results.jsonl"
    output_jsonl_path = os.path.join(input_dir, out_name)
    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)

    # 运行
    avg = asyncio.run(process_all(
        samples,
        system_prompt="You are an evaluator. Judge how consistent a model prediction is with the ground-truth short captions.",
        model=args.model,
        output_path=output_jsonl_path,
        batch_size=args.batch_size,
        concurrency=args.concurrency
    ))

    print(f"🎯 最终平均分: {avg:.4f}")

    # 写入同名 .txt（同目录）
    txt_path = os.path.splitext(output_jsonl_path)[0] + ".txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{avg:.4f}\n")
    print(f"📄 平均分已写入: {txt_path}")
