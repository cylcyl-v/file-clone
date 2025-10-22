# -*- coding: utf-8 -*-
"""
UnifyDiT_gen_eval（无 Pipeline 版）
- 完全沿用你“标准生成脚本”的调用路径：tokenizer + DataProtocol + model.generate(hard_gen=True)
- 与 Bagel_gen_eval 对齐的接口：
    generate_image(prompt, num_images, resolution, ...) -> List[PIL.Image]
    generate_inner(message, num, resolution, ...) -> List[PIL.Image]
- 支持 yaml_path 读取配置，并允许 **kwargs 覆盖（支持点号路径）。
- 解析生成前后的新文件差集，从 data_proto.img_dir 中回收生成图片。

注意：resolution -> spatial_patch_size 的换算默认使用 upsample_factor=16。
若你的 VAE/生成链路放大倍数不是 16，请在 _resolution_to_spatial_patch_size 里改。
"""

import os
import glob
import time
from typing import List, Optional

import torch
from PIL import Image

from .UnifyDiT.udit.utils import seed_everything, adaptively_load_state_dict, fsdp_wrapper
from .UnifyDiT.udit.train import WanxVAE, T5EncoderModel
from .base import BaseModel
from .UnifyDiT.udit.train.modules.qwen.qwen_dit import Qwen3DiTModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from .UnifyDiT.udit.train.modules.qwen.configuration_qwen3 import Qwen3Config
from .UnifyDiT.udit.train.modules.qwen.data_proptocol import DataProtocol
from .UnifyDiT.udit.train import *
from .UnifyDiT.udit.train.modules.qwen.tokenization_qwen2 import Qwen2Tokenizer
from torch.distributed.tensor import DTensor
import os
import glob
import yaml

class DotConfig(dict):
    """递归字典，支持点号访问 config.a.b，并可 setattr。"""
    def __getattr__(self, k):
        v = self.get(k)
        if isinstance(v, dict) and not isinstance(v, DotConfig):
            v = DotConfig(v)
            self[k] = v
        if v is None:
            # 允许 hasattr 判断，但不屏蔽 KeyError
            return super().__getattribute__(k)
        return v
    def __setattr__(self, k, v):
        if isinstance(v, dict) and not isinstance(v, DotConfig):
            v = DotConfig(v)
        self[k] = v

def _load_cfg_from_yaml(yaml_path: str) -> DotConfig:
    if not yaml_path:
        raise ValueError("yaml_path is required（不再回退 parse_configs）")
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"配置文件不存在: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return DotConfig(raw)

def _set_by_dots(cfg: DotConfig, dotted_key: str, value):
    """支持点号路径的覆盖：_set_by_dots(cfg, 'vae.vae_pth', '/x/y')."""
    parts = dotted_key.split(".")
    node = cfg
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], (dict, DotConfig)):
            node[p] = DotConfig()
        node = node[p]
    node[parts[-1]] = value

def _apply_overrides(cfg: DotConfig, overrides: dict) -> DotConfig:
    for k, v in (overrides or {}).items():
        _set_by_dots(cfg, k, v)
    return cfg


# ---- DTensor 兼容导入 ----
try:
    from torch.distributed.tensor import DTensor  # PyTorch 2.4+
except Exception:
    try:
        from torch.distributed._tensor import DTensor
    except Exception:
        DTensor = tuple()


# -----------------------------
# Helpers
# -----------------------------

def _setattr_with_dots(root, dotted_key: str, value):
    parts = dotted_key.split(".")
    obj = root
    for p in parts[:-1]:
        if hasattr(obj, p):
            obj = getattr(obj, p)
        else:
            ns = type("CfgNode", (), {})()
            setattr(obj, p, ns)
            obj = ns
    setattr(obj, parts[-1], value)


def _apply_overrides(config, overrides: dict):
    if not overrides:
        return config
    for k, v in overrides.items():
        _setattr_with_dots(config, k, v)
    return config


def load_and_merge_fsdp_checkpoints(ckpt_dir: str, world_size: Optional[int] = None):
    if world_size is None:
        ckpt_files = glob.glob(os.path.join(ckpt_dir, "ckpt_*.pth"))
        world_size = len(ckpt_files)
        print(f"[merge] Auto-detected {world_size} checkpoint files in {ckpt_dir}")
        if world_size == 0:
            raise FileNotFoundError(f"No ckpt_*.pth under {ckpt_dir}")

    all_shards = []
    for rank in range(world_size):
        ckpt_path = os.path.join(ckpt_dir, f"ckpt_{rank}.pth")
        print(f"[merge] Loading {ckpt_path} ...")
        blob = torch.load(ckpt_path, map_location="cpu")
        state_dict = blob.get("models", blob.get("model", blob))
        if not isinstance(state_dict, dict):
            raise RuntimeError(f"Unexpected checkpoint format at {ckpt_path}")
        all_shards.append(state_dict)

    merged_state_dict = {}
    first_shard = all_shards[0]

    for key, first_param in first_shard.items():
        if DTensor and isinstance(first_param, DTensor):
            global_shape = first_param.shape
            local_shape = first_param.to_local().shape

            if global_shape != local_shape:
                parts = []
                for shard_sd in all_shards:
                    if key in shard_sd and isinstance(shard_sd[key], DTensor):
                        parts.append(shard_sd[key].to_local().cpu())
                shard_dim = None
                for dim in range(len(global_shape)):
                    if global_shape[dim] != local_shape[dim]:
                        shard_dim = dim
                        break
                if shard_dim is None:
                    print(f"[merge][warn] Cannot determine shard dim for {key}; use first local shard.")
                    merged_state_dict[key] = first_param.to_local().cpu()
                else:
                    try:
                        merged_state_dict[key] = torch.cat(parts, dim=shard_dim)
                    except Exception as e:
                        print(f"[merge][warn] concat failed for {key} along dim {shard_dim}: {e}")
                        merged_state_dict[key] = first_param.to_local().cpu()
            else:
                merged_state_dict[key] = first_param.to_local().cpu()
        else:
            merged_state_dict[key] = first_param.cpu() if isinstance(first_param, torch.Tensor) else first_param

    print(f"[merge] Done. Merged parameters: {len(merged_state_dict)}")
    return merged_state_dict


def load_pretrained_ckpt(config):
    ckpt = torch.load(config.ckpt_path, map_location="cpu")
    ckpt = ckpt.get("models", ckpt.get("model", ckpt))
    if getattr(config, "enable_ema", False):
        tmp_ckpt = {}
        prefix = "ema.ema."
        for k, v in ckpt.items():
            if k.startswith(prefix):
                tmp_ckpt[k[len(prefix):]] = v
        ckpt = tmp_ckpt
    return ckpt


def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)
    return d


def _list_images(d):
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = []
    for fn in os.listdir(d):
        if os.path.splitext(fn)[1].lower() in exts:
            files.append(fn)
    return set(files)


def _resolution_to_spatial_patch_size(resolution: int, upsample_factor: int = 16) -> int:
    """将目标分辨率映射到 data_proto 的 spatial_patch_size。
    默认假定 VAE/生成链路的放大倍数为 16（常见：latent 1/16）。
    若 res 不是 upsample_factor 的整数倍，做就近取整并给出提示。
    """
    if resolution % upsample_factor == 0:
        return resolution // upsample_factor
    # 就近取整
    up = (resolution + upsample_factor // 2) // upsample_factor
    approx = up * upsample_factor
    print(f"[warn] resolution={resolution} not divisible by {upsample_factor}; use nearest {approx}")
    return up


class UnifyDiT_gen_eval(BaseModel):
    """
    - 保持与 Bagel_gen_eval 的接口一致：generate_image / generate_inner。
    - 内部沿用你标准脚本：tokenizer + DataProtocol + model.generate(hard_gen=True)。
    - 通过对比 data_proto.img_dir 的前后文件集，回收生成图片。
    """

    INTERLEAVE = False

    def __init__(self, yaml_path: str = "", ckpt_path: str = "", **kwargs):
        """
        yaml_path: 配置文件路径（等价 test 脚本里的 -cfg）。
        """
        # 1) 解析配置
        self.config = _load_cfg_from_yaml(yaml_path)
        self.config = _apply_overrides(self.config, kwargs)

        # 2) 种子 & 设备
        seed_everything(getattr(self.config, "seed", 42))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 4) 构建基础模型并载权
        print("[init] Building base model ...")
        self.model = Qwen3DiTModel(self.config.model).to(self.device)

        try:
            print("[init] Merging FSDP shards ...")
            merged_state = load_and_merge_fsdp_checkpoints(ckpt_path)
        except Exception as e:
            print(f"[init][warn] FSDP merge failed: {e}. Fallback to load_pretrained_ckpt().")
            merged_state = load_pretrained_ckpt(self.config)

        print("[init] Loading state_dict into model ...")
        adaptively_load_state_dict(self.model, merged_state)
        self.model = self.model.eval()

        # 5) VAE / tokenizer / DataProtocol（完全沿用标准脚本）
        print("[init] Preparing VAE / tokenizer / DataProtocol ...")
        self.vae = eval(getattr(self.config.vae, "model_type"))(
            vae_pth=getattr(self.config.vae, "vae_pth")
        ).to(self.device).eval()

        # tokenizer 路径优先取 config.tokenizer.pretrained_path；否则回落到你的默认
        tok_path = getattr(getattr(self.config, "tokenizer", object()), "pretrained_path", None)
        if tok_path is None:
            tok_path = "/pfs/shared_models/Qwen/Qwen3-0.6B"
        from udit.train.modules.qwen.tokenization_qwen2 import Qwen2Tokenizer as _Tok
        self.tokenizer = _Tok.from_pretrained(tok_path, local_files_only=True)

        self.data_proto = DataProtocol(device=self.device, seq_dim=0, tokenizer=self.tokenizer, vae_tokenizer=self.vae)

        # 6) 默认输出目录（与标准脚本一致）
        self.default_img_dir = os.path.join("./outputs/debug_v1/", self.ckpt_exp_name, self.ckpt_iter, "generation")
        _ensure_dir(self.default_img_dir)

        print("[init] UnifyDiT_gen_eval (no-pipeline) ready.")

    @torch.no_grad()
    def _prepare_texts(self, prompt: str) -> List[str]:
        if getattr(self.config, "text_encoder", None) is not None and \
           getattr(self.config.text_encoder, "enable_prompt_template", True):
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return [text]
        else:
            return [prompt]

    @torch.no_grad()
    def generate_image(
        self,
        prompt: str,
        num_timesteps: int = 50,  # 保留形参以对齐（目前未直接使用，取决于 model.generate 内部实现）
        cfg_scale: float = 7.5,   # 同上
        cfg_interval: List[float] = (0.0, 1.0),  # 同上
        cfg_renorm_min: float = 0.0,             # 同上
        timestep_shift: float = 1.0,             # 同上
        num_images: int = 4,
        resolution: int = 1024,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        直接沿用标准脚本：
        - tokenizer -> model_inputs
        - model_inputs['data_proto'] = data_proto(..., spatial_patch_size=...)
        - data_proto.img_dir = ...; data_proto.prompt = prompt
        - model_inputs['hard_gen'] = True; model.generate(**model_inputs)
        - 对比 img_dir 前后文件集回收新增图片
        """
        device = device or self.device
        images: List[Image.Image] = []

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

        texts = self._prepare_texts(prompt)
        img_dir = _ensure_dir(self.default_img_dir)
        spatial_patch_size = _resolution_to_spatial_patch_size(
            resolution, upsample_factor=getattr(getattr(self.config, "model", object()), "upsample_factor", 16)
        )

        for i in range(num_images):
            # 记录生成前目录中的文件
            before = _list_images(img_dir)

            model_inputs = self.tokenizer(texts, return_tensors="pt").to(device)
            # DataProtocol：传入 input_ids[0] + 希望的 spatial_patch_size
            model_inputs["data_proto"] = self.data_proto(
                model_inputs["input_ids"][0], spatial_patch_size=spatial_patch_size
            )

            # 指定目录与 prompt（与标准脚本一致）
            self.data_proto.img_dir = img_dir
            self.data_proto.prompt = prompt

            model_inputs["hard_gen"] = True

            # AMP：与标准脚本一致（bfloat16）
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=256,
                )

            # （可选）解析 thinking/content —— 保留钩子，默认不打印
            try:
                output_ids = generated_ids[0][len(model_inputs["input_ids"][0]):].tolist()
                try:
                    # 151668 为 </think> 的 token id（来自你的标准脚本），找不到则 index=0
                    index = len(output_ids) - output_ids[::-1].index(151668)
                except ValueError:
                    index = 0
                thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
                content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
                # 如需调试可打开：
                # print("thinking:", thinking_content)
                # print("content:", content)
            except Exception:
                pass

            # 生成后扫描新增图片
            time.sleep(0.05)  # 等待磁盘刷新
            after = _list_images(img_dir)
            new_files = sorted(list(after - before), key=lambda fn: os.path.getmtime(os.path.join(img_dir, fn)))

            if not new_files:
                # 若没有差集，兜底取目录中最新的一张
                all_now = list(after)
                if not all_now:
                    raise RuntimeError("No image found in img_dir after generation. Please check DataProtocol saving.")
                newest = max(all_now, key=lambda fn: os.path.getmtime(os.path.join(img_dir, fn)))
                new_files = [newest]

            # 取新增里最新的一张作为本次样本（若一次生成多张，你也可以改成 extend 全部）
            newest = new_files[-1]
            path = os.path.join(img_dir, newest)
            try:
                img = Image.open(path).convert("RGB")
            except Exception:
                # 再试一次（可能 I/O 未落盘完全）
                time.sleep(0.05)
                img = Image.open(path).convert("RGB")
            images.append(img)

        return images

    @torch.no_grad()
    def generate_inner(self, message, num: int = 4, resolution: int = 1024, dataset=None):
        """
        解析 message（含 text / image），拼出 prompt，然后调 generate_image。
        返回：List[PIL.Image.Image]
        """
        prompt = ""
        ref_image = None
        for s in message:
            if s.get("type") == "text":
                prompt += s.get("value", "")
            elif s.get("type") == "image":
                ref_image = s.get("value")

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            images = self.generate_image(
                prompt=prompt,
                num_images=num,
                resolution=resolution,
            )
        return images
