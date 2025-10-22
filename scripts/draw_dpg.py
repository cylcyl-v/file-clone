#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从每个 ckpt 子目录的 outputs.txt 中提取最后一条 "DPG-Bench score: <float>"
并与迭代号（子目录名）配对，生成折线图与 CSV。

默认根目录：
/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_stage1
"""

import argparse
import re
from pathlib import Path
from typing import Optional, Tuple, List

import matplotlib
matplotlib.use("Agg")  # 服务器/无显示环境安全
import matplotlib.pyplot as plt

def find_last_score(txt_path: Path) -> Optional[float]:
    """
    在 outputs.txt 中从尾到头查找最后一次出现的
    'DPG-Bench score: <float>' 并返回分数；找不到则返回 None。
    """
    if not txt_path.is_file():
        return None

    pat = re.compile(r"DPG-Bench\s*score:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return None

    for line in reversed(lines):
        m = pat.search(line)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                return None
    return None

def collect_scores(root: Path) -> List[Tuple[int, float]]:
    """
    在 root 下查找所有仅由数字组成的子目录（如 0000144000），
    读取其 outputs.txt 的最后分数，返回 [(iter, score), ...]
    """
    pairs: List[Tuple[int, float]] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        name = p.name
        if not name.isdigit():
            continue
        # 迭代号用十进制整数表示；保留前导零仅用于显示
        it = int(name)
        score = find_last_score(p / "outputs.txt")
        if score is not None:
            pairs.append((it, score))
    pairs.sort(key=lambda x: x[0])
    return pairs

def save_csv(pairs: List[Tuple[int, float]], out_csv: Path):
    try:
        with open(out_csv, "w", encoding="utf-8") as f:
            f.write("iteration,score\n")
            for it, sc in pairs:
                f.write(f"{it},{sc}\n")
    except Exception as e:
        print(f"[WARN] 写入 CSV 失败：{e}")

def plot_pairs(pairs: List[Tuple[int, float]], out_png: Path, title: str):
    if not pairs:
        print("[WARN] 未发现任何可用数据，跳过绘图。")
        return

    xs = [it for it, _ in pairs]
    ys = [sc for _, sc in pairs]

    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, marker="o")   # 不指定颜色，遵循默认样式
    plt.xlabel("Iteration")
    plt.ylabel("DPG-Bench score")
    plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    try:
        plt.savefig(out_png, dpi=150)
        print(f"[OK] 图已保存：{out_png}")
    except Exception as e:
        print(f"[WARN] 保存图片失败：{e}")
    finally:
        plt.close()

def main():
    default_root = "/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_interleave_stage1p5"
    parser = argparse.ArgumentParser(description="提取 DPG-Bench 分数并作图")
    parser.add_argument("--root", type=str, default=default_root,
                        help="ckpt 根目录（包含 0000xxxxxx 子目录）")
    parser.add_argument("--out-png", type=str, default="/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/train_qwendit_unify_interleave_stage1p5/dpg_bench_scores.png",
                        help="输出折线图路径")
    parser.add_argument("--out-csv", type=str, default="dpg_bench_scores.csv",
                        help="输出 CSV 路径")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERR] 根目录不存在：{root}")
        return

    pairs = collect_scores(root)
    if not pairs:
        print("[WARN] 未找到任何 (iteration, score) 数据；请确认目录结构与 outputs.txt 内容。")
    else:
        # 输出一个简短预览
        print(f"[INFO] 共收集到 {len(pairs)} 条数据。前5项预览：")
        for it, sc in pairs[:5]:
            print(f"  iter={it}  score={sc}")

    # save_csv(pairs, Path(args.out_csv))
    title = f"DPG-Bench over Iterations ({root.name})"
    plot_pairs(pairs, Path(args.out_png), title)

if __name__ == "__main__":
    main()
