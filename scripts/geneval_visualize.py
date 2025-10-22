#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt

# 允许的指标顺序（通常 geneval_results.txt 的表头）
DEFAULT_HEADERS = ["SO", "TO", "CT", "CL", "POS", "ATTR", "ALL"]

FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

def parse_geneval_file(fp: Path):
    """
    解析形如：
        SO   TO   CT   CL   POS  ATTR ALL
        0.31 0.22 0.62 0.44 0.19 0.82 0.44
    的 geneval_results.txt，返回 {metric: float} 字典。
    """
    if not fp.exists():
        return None

    lines = [ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return None

    header_line_idx = None
    headers = None
    for i, ln in enumerate(lines):
        toks = ln.split()
        # 粗略判断是不是表头：至少包含 ALL，且大写字母组成的短 token
        if "ALL" in toks and all(len(t) <= 5 for t in toks):
            header_line_idx = i
            headers = toks
            break

    # 若没找到表头，退回默认
    if header_line_idx is None:
        headers = DEFAULT_HEADERS
        # 尝试在所有行里找一行能匹配到 len(headers) 个浮点数
        for ln in lines:
            vals = FLOAT_RE.findall(ln)
            if len(vals) == len(headers):
                return {h: float(v) for h, v in zip(headers, vals)}
        return None

    # 找表头下一行的数值（跳过空行）
    for j in range(header_line_idx + 1, len(lines)):
        vals = FLOAT_RE.findall(lines[j])
        if len(vals) == len(headers):
            return {h: float(v) for h, v in zip(headers, vals)}

    return None


def collect_results(root: Path):
    """
    遍历 root 下所有名字为纯数字的子目录（如 0000066000），
    读取 geneval_results.txt，收集为 [{'iter': 66000, 'SO':..., ...}, ...]
    """
    rows = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        # 目录名必须是数字（允许有前导零）
        if not sub.name.isdigit():
            continue
        iter_num = int(sub.name)  # 去掉前导零后的迭代整数
        fp = sub / "geneval_results.txt"
        metrics = parse_geneval_file(fp)
        if metrics is None:
            continue

        row = {"iter": iter_num}
        # 确保各列都存在（缺失用 None）
        for h in DEFAULT_HEADERS:
            row[h] = metrics.get(h)
        rows.append(row)

    # 依据 iter 排序
    rows.sort(key=lambda r: r["iter"])
    return rows


def write_summary_csv(rows, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["iter"] + DEFAULT_HEADERS
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def plot_iter_vs_metrics(rows, metrics, out_png: Path):
    """
    在同一张图上绘制若干 metric（例如 ["ALL","TO"]）随迭代的变化曲线。
    """
    if not rows:
        return

    plt.figure()
    plotted_any = False
    for m in metrics:
        xs = []
        ys = []
        for r in rows:
            v = r.get(m)
            if v is not None:
                xs.append(r["iter"])
                ys.append(v)
        if xs and ys:
            plt.plot(xs, ys, marker="o", label=m)
            plotted_any = True

    if not plotted_any:
        return

    plt.xlabel("Iteration")
    plt.ylabel("Score")
    plt.title(f"Iteration vs Geneval {', '.join(metrics)}")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="汇总 geneval 结果并绘制 iter-指标 曲线（支持 ALL 与 TO 等多指标）")
    parser.add_argument(
        "--root",
        type=Path,
        default="/pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval/train_qwendit_unify_interleave_stage1p5",
        help="根目录，例如 /pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval/train_qwendit_unify_interleave_stage1p5",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default="/pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval/train_qwendit_unify_interleave_stage1p5/summary.csv",
        help="汇总 CSV 输出路径",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["ALL", "TO"],
        help="需要绘制的指标列表（默认 ALL TO）",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=None,
        help="图的输出路径；若不提供则自动命名为 root/iter_vs_<metrics>.png",
    )
    args = parser.parse_args()

    root = args.root
    out_csv = args.out_csv
    # 自动命名输出图文件
    out_png = args.out_png or (root / f"iter_vs_{'_'.join(args.metrics)}.png")

    rows = collect_results(root)
    if not rows:
        print(f"[WARN] 在 {root} 下未解析到任何 geneval_results.txt。")
        return

    write_summary_csv(rows, out_csv)
    plot_iter_vs_metrics(rows, args.metrics, out_png)

    print(f"[OK] 收集到 {len(rows)} 条记录")
    print(f"CSV: {out_csv}")
    print(f"Plot: {out_png}")
    print(f"Plotted metrics: {', '.join(args.metrics)}")


if __name__ == "__main__":
    main()
