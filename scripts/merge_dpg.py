#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from pathlib import Path
from PIL import Image, ImageOps

NAMES = ('1.jpg', '2.jpg', '3.jpg', '4.jpg')  # 固定四张
GAP = 0                                       # 图像间距（像素）
BG_COLOR = (0, 0, 0)                          # 背景色
RESIZE_STRATEGY = 'first'  # 'first'：统一到第1张尺寸；'min'：统一到四张中最小尺寸

def build_grid_2x2(img_paths, gap=0, bg=(0,0,0), resize_strategy='first'):
    # 读取并纠正 EXIF 方向
    ims = []
    for p in img_paths:
        im = Image.open(p)
        im = ImageOps.exif_transpose(im).convert("RGB")
        ims.append(im)

    # 统一尺寸
    if resize_strategy == 'min':
        w = min(im.width for im in ims)
        h = min(im.height for im in ims)
    else:
        w, h = ims[0].width, ims[0].height
    ims = [im.resize((w, h), Image.LANCZOS) for im in ims]

    # 画布尺寸（2x2）
    grid_w = 2 * w + gap
    grid_h = 2 * h + gap
    canvas = Image.new('RGB', (grid_w, grid_h), color=bg)

    # 粘贴
    canvas.paste(ims[0], (0, 0))
    canvas.paste(ims[1], (w + gap, 0))
    canvas.paste(ims[2], (0, h + gap))
    canvas.paste(ims[3], (w + gap, h + gap))
    return canvas

def parse_args():
    parser = argparse.ArgumentParser(description="把子目录中的 1~4.jpg 合成 2x2 网格并输出到根目录下。")
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="根目录（其下每个子目录包含 1.jpg~4.jpg）"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    ROOT = Path(os.path.expanduser(os.path.expandvars(args.root)))

    if not ROOT.exists():
        raise FileNotFoundError(f"根目录不存在：{ROOT}")

    subdirs = [p for p in ROOT.iterdir() if p.is_dir()]
    total, ok = 0, 0
    for d in sorted(subdirs):
        total += 1
        img_paths = [d / n for n in NAMES]
        if not all(p.exists() for p in img_paths):
            miss = [p.name for p in img_paths if not p.exists()]
            print(f"[跳过] {d.name} 缺少：{miss}")
            continue

        try:
            grid = build_grid_2x2(
                img_paths,
                gap=GAP,
                bg=BG_COLOR,
                resize_strategy=RESIZE_STRATEGY
            )
            # 输出到 ROOT，文件名与子文件夹同名
            out_path = ROOT / f"{d.name}.jpg"
            grid.save(out_path, quality=95, subsampling=0)
            ok += 1
            print(f"[完成] {out_path}")
        except Exception as e:
            print(f"[失败] {d.name}: {e}")

    print(f"\n总目录数：{total}，成功：{ok}，失败/跳过：{total - ok}")

if __name__ == "__main__":
    main()
