# Copyright (c) 2023 Dhruba Ghosh
# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: MIT
#
# This file has been modified by ByteDance Ltd. and/or its affiliates. on 2025-05-20.
#
# Original file was released under MIT, with the full license text
# available at https://github.com/djghosh13/geneval/blob/main/LICENSE.
#
# This modified file is released under the same license.

import argparse
import json
import os
import re
import sys
import time
from tqdm import tqdm
import pathlib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.distributed as dist
import mmdet
from mmdet.apis import inference_detector, init_detector

import open_clip
from clip_benchmark.metrics import zeroshot_classification as zsc
zsc.tqdm = lambda it, *args, **kwargs: it


def setup_distributed():
    """初始化分布式环境"""
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


# Get directory path

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("imagedir", type=str)
    parser.add_argument("--outfile", type=str, default="results.jsonl")
    parser.add_argument("--model-config", type=str, default=None)
    parser.add_argument("--model-path", type=str, default="./")
    # Other arguments
    parser.add_argument("--options", nargs="*", type=str, default=[])
    args = parser.parse_args()
    args.options = dict(opt.split("=", 1) for opt in args.options)
    if args.model_config is None:
        args.model_config = os.path.join(
            "../configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth"
        )
        args.model_config = os.path.join(
            os.path.dirname(__file__),
            "../configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
        )
    # 健壮性检查：必须是配置文件类型
    if not re.search(r"\.(py|yml|yaml|json)$", args.model_config, re.IGNORECASE):
        raise ValueError(f"--model-config must be a config file (.py/.yml/.yaml/.json), got: {args.model_config}")
    if not os.path.isfile(args.model_config):
        raise FileNotFoundError(f"Config file not found: {args.model_config}")
    return args

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert DEVICE == "cuda"

def timed(fn):
    def wrapper(*args, **kwargs):
        startt = time.time()
        result = fn(*args, **kwargs)
        endt = time.time()
        print(f'Function {fn.__name__!r} executed in {endt - startt:.3f}s', file=sys.stderr)
        return result
    return wrapper

# Load models

@timed
def load_models(args):
    CONFIG_PATH = args.model_config
    OBJECT_DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
    CKPT_PATH = os.path.join(args.model_path, f"{OBJECT_DETECTOR}.pth")
    object_detector = init_detector(CONFIG_PATH, CKPT_PATH, device=DEVICE)
    assert os.path.isfile(CKPT_PATH), f"Checkpoint not found: {CKPT_PATH}"
    clip_arch = args.options.get('clip_model', "ViT-L-14")
    clip_model, _, transform = open_clip.create_model_and_transforms(clip_arch, pretrained="openai", device=DEVICE)
    tokenizer = open_clip.get_tokenizer(clip_arch)

    with open(os.path.join("vlmeval", "dataset", "geneval", "object_names.txt")) as cls_file:
        classnames = [line.strip() for line in cls_file]

    return object_detector, (clip_model, transform, tokenizer), classnames


COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
COLOR_CLASSIFIERS = {}

# Evaluation parts

class ImageCrops(torch.utils.data.Dataset):
    def __init__(self, image: Image.Image, objects):
        self._image = image.convert("RGB")
        bgcolor = args.options.get('bgcolor', "#999")
        if bgcolor == "original":
            self._blank = self._image.copy()
        else:
            self._blank = Image.new("RGB", image.size, color=bgcolor)
        self._objects = objects

    def __len__(self):
        return len(self._objects)

    def __getitem__(self, index):
        box, mask = self._objects[index]
        if mask is not None:
            assert tuple(self._image.size[::-1]) == tuple(mask.shape), (index, self._image.size[::-1], mask.shape)
            image = Image.composite(self._image, self._blank, Image.fromarray(mask))
        else:
            image = self._image
        if args.options.get('crop', '1') == '1':
            image = image.crop(box[:4])
        # if args.save:
        #     base_count = len(os.listdir(args.save))
        #     image.save(os.path.join(args.save, f"cropped_{base_count:05}.png"))
        return (transform(image), 0)


def color_classification(image, bboxes, classname):
    if classname not in COLOR_CLASSIFIERS:
        COLOR_CLASSIFIERS[classname] = zsc.zero_shot_classifier(
            clip_model, tokenizer, COLORS,
            [
                f"a photo of a {{c}} {classname}",
                f"a photo of a {{c}}-colored {classname}",
                f"a photo of a {{c}} object"
            ],
            DEVICE
        )
    clf = COLOR_CLASSIFIERS[classname]
    dataloader = torch.utils.data.DataLoader(
        ImageCrops(image, bboxes),
        batch_size=16, num_workers=4
    )
    with torch.no_grad():
        pred, _ = zsc.run_classification(clip_model, clf, dataloader, DEVICE)
        return [COLORS[index.item()] for index in pred.argmax(1)]


def compute_iou(box_a, box_b):
    area_fn = lambda box: max(box[2] - box[0] + 1, 0) * max(box[3] - box[1] + 1, 0)
    i_area = area_fn([
        max(box_a[0], box_b[0]), max(box_a[1], box_b[1]),
        min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    ])
    u_area = area_fn(box_a) + area_fn(box_b) - i_area
    return i_area / u_area if u_area else 0


def relative_position(obj_a, obj_b):
    """Give position of A relative to B, factoring in object dimensions"""
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    #
    revised_offset = np.maximum(np.abs(offset) - POSITION_THRESHOLD * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised_offset) < 1e-3):
        return set()
    #
    dx, dy = revised_offset / np.linalg.norm(offset)
    relations = set()
    if dx < -0.5: relations.add("left of")
    if dx > 0.5: relations.add("right of")
    if dy < -0.5: relations.add("above")
    if dy > 0.5: relations.add("below")
    return relations


def evaluate(image, objects, metadata):
    """
    Evaluate given image using detected objects on the global metadata specifications.
    Assumptions:
    * Metadata combines 'include' clauses with AND, and 'exclude' clauses with OR
    * All clauses are independent, i.e., duplicating a clause has no effect on the correctness
    * CHANGED: Color and position will only be evaluated on the most confidently predicted objects;
        therefore, objects are expected to appear in sorted order
    """
    correct = True
    reason = []
    matched_groups = []
    # Check for expected objects
    for req in metadata.get('include', []):
        classname = req['class']
        matched = True
        found_objects = objects.get(classname, [])[:req['count']]
        if len(found_objects) < req['count']:
            correct = matched = False
            reason.append(f"expected {classname}>={req['count']}, found {len(found_objects)}")
        else:
            if 'color' in req:
                # Color check
                colors = color_classification(image, found_objects, classname)
                if colors.count(req['color']) < req['count']:
                    correct = matched = False
                    reason.append(
                        f"expected {req['color']} {classname}>={req['count']}, found " +
                        f"{colors.count(req['color'])} {req['color']}; and " +
                        ", ".join(f"{colors.count(c)} {c}" for c in COLORS if c in colors)
                    )
            if 'position' in req and matched:
                # Relative position check
                expected_rel, target_group = req['position']
                if matched_groups[target_group] is None:
                    correct = matched = False
                    reason.append(f"no target for {classname} to be {expected_rel}")
                else:
                    for obj in found_objects:
                        for target_obj in matched_groups[target_group]:
                            true_rels = relative_position(obj, target_obj)
                            if expected_rel not in true_rels:
                                correct = matched = False
                                reason.append(
                                    f"expected {classname} {expected_rel} target, found " +
                                    f"{' and '.join(true_rels)} target"
                                )
                                break
                        if not matched:
                            break
        if matched:
            matched_groups.append(found_objects)
        else:
            matched_groups.append(None)
    # Check for non-expected objects
    for req in metadata.get('exclude', []):
        classname = req['class']
        if len(objects.get(classname, [])) >= req['count']:
            correct = False
            reason.append(f"expected {classname}<{req['count']}, found {len(objects[classname])}")
    return correct, "\n".join(reason)

def _load_metadata(folderpath: str):
    """兼容 metadata.json 与 metadata.jsonl（取首行）"""
    json_path = os.path.join(folderpath, "metadata.json")
    jsonl_path = os.path.join(folderpath, "metadata.jsonl")
    if os.path.isfile(json_path):
        with open(json_path) as fp:
            return json.load(fp)
    if os.path.isfile(jsonl_path):
        with open(jsonl_path) as fp:
            for line in fp:
                line = line.strip()
                if line:
                    return json.loads(line)
        raise ValueError(f"Empty metadata.jsonl in {folderpath}")
    raise FileNotFoundError(f"metadata.json or metadata.jsonl not found in {folderpath}")

def _to_bboxes_and_segms_by_class(result, model=None, num_classes=None):
    """
    返回：
      bbox_by_class: List[np.ndarray (Ni,5)]  每类一个 (x1,y1,x2,y2,score)
      segm_by_class: Optional[List[List[np.ndarray(H,W,bool)]]]  每类一个 list（与 bbox_by_class 对齐）
    """
    try:
        from mmdet.structures import DetDataSample
    except Exception:
        DetDataSample = None

    # batch -> 单图
    if isinstance(result, (list, tuple)) and result and DetDataSample and isinstance(result[0], DetDataSample):
        result = result[0]

    # mmdet2 风格：(bbox_result, segm_result)
    if isinstance(result, tuple) and len(result) >= 1 and isinstance(result[0], (list, tuple)):
        bbox_result = list(result[0])
        segm_result = list(result[1]) if len(result) > 1 and isinstance(result[1], (list, tuple)) else None
        # 统一为 np.ndarray
        bbox_by_class = [np.array(a, dtype=np.float32) if len(a) else np.zeros((0,5), np.float32)
                         for a in bbox_result]
        segm_by_class = segm_result  # 保持原样（poly/bitmap 由你下游处理）
        return bbox_by_class, segm_by_class

    # mmdet3 风格：DetDataSample
    if DetDataSample and isinstance(result, DetDataSample):
        inst = getattr(result, 'pred_instances', None)
        # 猜类别数
        if num_classes is None:
            if model is not None and hasattr(model, 'dataset_meta') and 'classes' in model.dataset_meta:
                num_classes = len(model.dataset_meta['classes'])
            else:
                num_classes = 80

        if inst is None or not inst:
            return [np.zeros((0,5), np.float32) for _ in range(num_classes)], None

        b = inst.bboxes.detach().cpu().numpy() if hasattr(inst, 'bboxes') else np.zeros((0,4), np.float32)
        s = inst.scores.detach().cpu().numpy().reshape(-1,1) if hasattr(inst, 'scores') else np.zeros((b.shape[0],1), np.float32)
        l = inst.labels.detach().cpu().numpy() if hasattr(inst, 'labels') else np.zeros((b.shape[0],), np.int64)

        # masks
        masks_nd = None
        if hasattr(inst, 'masks') and inst.masks is not None:
            m = inst.masks
            if hasattr(m, 'to_ndarray'):
                masks_nd = m.to_ndarray()  # (N,H,W) bool
            elif torch.is_tensor(m):
                masks_nd = m.detach().cpu().numpy()
            else:
                try:
                    masks_nd = np.asarray(m, dtype=bool)
                except Exception:
                    masks_nd = None

        bbox_by_class = [np.zeros((0,5), np.float32) for _ in range(num_classes)]
        segm_by_class = [[] for _ in range(num_classes)] if masks_nd is not None else None

        if b.shape[0] > 0:
            bs = np.hstack([b.astype(np.float32), s.astype(np.float32)])  # (N,5)
            for cls_id in range(num_classes):
                idx = np.where(l == cls_id)[0]
                if idx.size:
                    bbox_by_class[cls_id] = bs[idx]
                    if masks_nd is not None:
                        segm_by_class[cls_id] = [masks_nd[i] for i in idx]
        return bbox_by_class, segm_by_class

    raise TypeError(f"Unknown detection result type: {type(result)}")


def evaluate_image(filepath, metadata):
    # 1) 推理（修正变量名）
    result = inference_detector(object_detector, filepath)

    # 2) 适配成 2.x 风格
    num_classes = len(classnames) if 'classnames' in globals() else None
    bbox_by_class, segm_by_class = _to_bboxes_and_segms_by_class(result, model=object_detector, num_classes=num_classes)

    # 3) 读取图像
    image = ImageOps.exif_transpose(Image.open(filepath))

    detected = {}
    confidence_threshold = THRESHOLD if metadata.get('tag') != "counting" else COUNTING_THRESHOLD

    # 4) 遍历类别（全面改用 bbox_by_class / segm_by_class，彻底去掉 bbox[index]）
    for index, classname in enumerate(classnames):
        if index >= len(bbox_by_class) or bbox_by_class[index].size == 0:
            continue

        cls_boxes = bbox_by_class[index]              # (Ni,5)
        cls_scores = cls_boxes[:, 4]
        keep = cls_scores > confidence_threshold
        if not np.any(keep):
            continue

        ordering = np.argsort(cls_scores)[::-1]       # 按分数降序索引
        ordering = ordering[keep[ordering]]           # 阈值过滤
        ordering = ordering[:MAX_OBJECTS].tolist()    # 限制数量

        cls_segms = segm_by_class[index] if segm_by_class is not None and index < len(segm_by_class) else None

        picked = []
        while ordering:
            max_obj = ordering.pop(0)
            max_box = cls_boxes[max_obj]              # (5,)
            max_segm = None
            if cls_segms is not None and max_obj < len(cls_segms):
                max_segm = cls_segms[max_obj]

            picked.append((max_box, max_segm))

            # NMS：用当前类的框做抑制
            if NMS_THRESHOLD < 1:
                ordering = [
                    obj for obj in ordering
                    if compute_iou(max_box, cls_boxes[obj]) < NMS_THRESHOLD
                ]

        if picked:
            detected[classname] = picked

    # 若没有任何检测，按你的需求处理：要么返回空结果，要么当作不通过
    if not detected:
        return {
            'filename': filepath,
            'tag': metadata.get('tag'),
            'prompt': metadata.get('prompt'),
            'correct': False,
            'reason': 'No detections above threshold.',
            'metadata': json.dumps(metadata),
            'details': json.dumps({})
        }

    # 5) 评估与输出
    is_correct, reason = evaluate(image, detected, metadata)
    return {
        'filename': filepath,
        'tag': metadata.get('tag'),
        'prompt': metadata.get('prompt'),
        'correct': is_correct,
        'reason': reason,
        'metadata': json.dumps(metadata),
        'details': json.dumps({
            key: [box.tolist() for box, _ in value]
            for key, value in detected.items()
        })
    }


if __name__ == "__main__":
    args = parse_args()
    THRESHOLD = float(args.options.get('threshold', 0.3))
    COUNTING_THRESHOLD = float(args.options.get('counting_threshold', 0.9))
    MAX_OBJECTS = int(args.options.get('max_objects', 16))
    NMS_THRESHOLD = float(args.options.get('max_overlap', 1.0))
    POSITION_THRESHOLD = float(args.options.get('position_threshold', 0.1))

    # Initialize distributed environment
    setup_distributed()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = f"cuda:{rank}"

    # Load models
    if rank == 0:
        print(f"[Rank 0] Loading model...")
    object_detector, (clip_model, transform, tokenizer), classnames = load_models(args)

    full_results = []
    subfolders = [f for f in os.listdir(args.imagedir) if os.path.isdir(os.path.join(args.imagedir, f)) and f.isdigit()]
    total_subfolders = len(subfolders)
    # Divide subfolders to process by GPU
    subfolders_per_gpu = (total_subfolders + world_size - 1) // world_size
    start = rank * subfolders_per_gpu
    end = min(start + subfolders_per_gpu, total_subfolders)
    print(f"GPU {rank}: Processing {end - start} subfolders (index {start} to {end - 1})")

    for subfolder in tqdm(subfolders[start:end]):
        folderpath = os.path.join(args.imagedir, subfolder)
        metadata = _load_metadata(folderpath)
        # Evaluate each image
        for imagename in os.listdir(os.path.join(folderpath, "samples")):
            imagepath = os.path.join(folderpath, "samples", imagename)
            if not os.path.isfile(imagepath) or not re.match(r"\d+\.jpg", imagename):
                continue
            result = evaluate_image(imagepath, metadata)
            full_results.append(result)

    # Synchronize results from all GPUs
    all_results = [None] * world_size
    dist.all_gather_object(all_results, full_results)
    if rank == 0:
        # Merge results from all GPUs
        final_results = []
        for results in all_results:
            final_results.extend(results)
        # Save results
        if os.path.dirname(args.outfile):
            os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
        with open(args.outfile, "w") as fp:
            pd.DataFrame(final_results).to_json(fp, orient="records", lines=True)
        print("All GPUs have completed their tasks and the final results have been saved.")
    else:
        print(f"GPU {rank} has completed all tasks")
    try:
        dist.destroy_process_group()
    except Exception:
        pass
