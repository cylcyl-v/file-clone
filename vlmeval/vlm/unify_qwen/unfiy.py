from ..UnifyDiT.udit.utils import adaptively_load_state_dict
from ..UnifyDiT.udit.train.modules.qwen.data_proptocol import DataProtocol
from ..UnifyDiT.udit.train.modules.qwen.tokenization_qwen2 import Qwen2Tokenizer
import torch
from ..UnifyDiT.udit.train import *
from ..UnifyDiT.udit.utils import fsdp_wrapper
import os
import pandas as pd
from ..base import BaseModel
from .utils import load_image, get_local_rank_and_local_world_size
from types import SimpleNamespace
from dataclasses import make_dataclass
from torch.distributed.tensor import DTensor
import json
import glob

def _to_jsonable(v):
    if isinstance(v, pd.Series):
        return v.to_dict()
    # 避免写入非基本 JSON 类型
    if not isinstance(v, (dict, list, str, int, float, bool)) and v is not None:
        return {"value": str(v)}
    return v

def _num_visible_gpus():
    """
    优先从 CUDA_VISIBLE_DEVICES 里数 GPU；没有就用 torch.cuda.device_count()。
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env:
        return len([x for x in env.split(",") if x.strip() != ""])
    try:
        return torch.cuda.device_count()
    except Exception:
        return 0
    
def save_metadata_jsonl(message, out_path):
    # 1) 规范化 message
    if isinstance(message, str):
        try:
            message = json.loads(message)
        except Exception:
            # 不是有效 JSON，就当成原始字符串记录
            message = [{"type": "metadata", "value": {"raw": message}}]

    metas = []
    if isinstance(message, dict):
        if message.get("type") == "metadata":
            metas.append(_to_jsonable(message.get("value", {})))
    elif isinstance(message, list):
        for m in message:
            if isinstance(m, dict) and m.get("type") == "metadata":
                metas.append(_to_jsonable(m.get("value", {})))

    # 2) 写 JSONL：一行一个对象；没有任何方括号
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for v in metas:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")

def load_and_merge_fsdp_checkpoints(ckpt_dir, world_size=None):
    """
    加载所有 rank 的 FSDP checkpoint 并合并到 CPU 上
    
    Args:
        ckpt_dir: checkpoint 目录路径
        world_size: 训练时的 world_size，如果为 None 则自动检测
    
    Returns:
        merged_state_dict: 合并后的完整模型参数字典
    """
    # 自动检测 checkpoint 文件
    if world_size is None:
        ckpt_files = glob.glob(os.path.join(ckpt_dir, 'ckpt_*.pth'))
        world_size = len(ckpt_files)
        print(f"Auto-detected {world_size} checkpoint files")
    
    # 收集所有 rank 的参数
    all_shards = []
    for rank in range(world_size):
        ckpt_path = os.path.join(ckpt_dir, f'ckpt_{rank}.pth')
        print(f"Loading {ckpt_path}...")
        state_dict = torch.load(ckpt_path, map_location='cpu')['models']
        all_shards.append(state_dict)
    
    # 合并参数
    merged_state_dict = {}
    
    # 获取第一个 shard 的所有 key
    first_shard = all_shards[0]
    
    for key in first_shard.keys():
        # 先检查第一个 shard 中的参数类型
        first_param = first_shard[key]
        
        if isinstance(first_param, DTensor):
            # 是 DTensor，需要判断是否需要拼接
            global_shape = first_param.shape  # DTensor 的全局形状
            local_shape = first_param.to_local().shape  # 本地分片形状
            
            if global_shape != local_shape:
                # 全局形状和本地形状不同，说明是分片的，需要收集所有分片并拼接
                # print(f"Sharded DTensor: {key}, global: {global_shape}, local: {local_shape}")
                
                param_shards = []
                for rank_idx, shard in enumerate(all_shards):
                    if key in shard:
                        local_param = shard[key].to_local().cpu()
                        param_shards.append(local_param)
                
                # 找出哪个维度被分片了
                shard_dim = None
                for dim in range(len(global_shape)):
                    if global_shape[dim] != local_shape[dim]:
                        shard_dim = dim
                        break
                
                if shard_dim is not None:
                    # 在分片维度上拼接
                    try:
                        merged_param = torch.cat(param_shards, dim=shard_dim)
                        merged_state_dict[key] = merged_param
                        # print(f"  Merged along dim {shard_dim}: {[p.shape for p in param_shards]} -> {merged_param.shape}")
                    except Exception as e:
                        print(f"  Warning: Failed to concatenate {key} along dim {shard_dim}: {e}")
                        merged_state_dict[key] = first_param.to_local().cpu()
                else:
                    # 没找到分片维度，使用第一个
                    print(f"  Warning: Cannot determine shard dimension for {key}")
                    merged_state_dict[key] = first_param.to_local().cpu()
            else:
                # 全局形状和本地形状相同，说明是复制的参数，直接使用
                # print(f"Replicated DTensor: {key}, shape: {global_shape}")
                merged_state_dict[key] = first_param.to_local().cpu()
        else:
            # 不是 DTensor，直接使用第一个 shard 的参数
            merged_state_dict[key] = first_param.cpu() if isinstance(first_param, torch.Tensor) else first_param
    
    print(f"\nSuccessfully merged checkpoint with {len(merged_state_dict)} parameters")
    return merged_state_dict



def iter_dataclass(config: dict):
    for k, v in config.items():
        if isinstance(v, dict):
            config[k] = iter_dataclass(v)
    return make_dataclass(
                "MyDynamicallyCreatedDataclass", ((k, type(v)) for k, v in config.items())
            )(**config)


class UnifyModelEval(BaseModel):
    def __init__(self, config):
        config = SimpleNamespace(**config)
        self.config = config
        self.mode = config.mode  # generation or understand
        self.device = torch.device("cuda")
        self.aspect_size = config.img_aspect_size
        self.patch_size = config.model['patch_size']
        
        if config.ckpt_path.endswith('/'):
            config.ckpt_path = config.ckpt_path[:-1]
        self.ckpt_exp_name, self.ckpt_iter = config.ckpt_path.split('/')[-2:]
        
        self.gen_img_count = 0
        
        self.local_rank, self.rank, self.ws = get_local_rank_and_local_world_size()
        self.model = eval(config.model_name)(config.model).to(self.device)
        num_gpus = _num_visible_gpus()

        if False:
            _, device_mesh = fsdp_wrapper(self.model, SimpleNamespace(**config.dist))
            ckpt_file = os.path.join(config.ckpt_path, f"ckpt_{self.local_rank}.pth")
            state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=True)["models"]

            new_state_dict = {}
            for k, v in state_dict.items():
                if isinstance(v, DTensor):
                    # 关键：把 ckpt 中的 DTensor 绑定到当前进程的 device_mesh
                    v._spec.mesh = device_mesh
                new_state_dict[k] = v

            adaptively_load_state_dict(self.model, new_state_dict)

        else:
            new_state_dict = load_and_merge_fsdp_checkpoints(config.ckpt_path, world_size=None)
            adaptively_load_state_dict(self.model, new_state_dict)
        
        self.tokenizer = Qwen2Tokenizer.from_pretrained("/pfs/shared_models/Qwen/Qwen3-0.6B", local_files_only=True)
        self.vae_tokenizer = eval(config.vae['model_type'])(vae_pth=config.vae['vae_pth']).to(self.device).eval()
        super().__init__()
        
    def set_dump_image(self, dump_image_func):
        self.dump_image_func = dump_image_func

    def dump_image(self, line, dataset):
        return self.dump_image_func(line)

    def vqa_prompt_template(self, message):
        new_message = [
            {"role": "user", "content": f"{self.tokenizer.vision_start}{self.tokenizer.vision_end}" + s['value']} 
            for s in message  if s['type'] == 'text'
        ]
        img_list = [{'image': s['value']} for s in message if s['type'] == 'image' ]
        
        query = self.tokenizer.apply_chat_template(
            new_message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        ) 
        
        ## we only process single image
        img_pixels = load_image(img_list[0]['image'], aspect_size=self.aspect_size).unsqueeze(0)
        img = self.vae_tokenizer.encode(img_pixels.to(self.device))
        
        return query, img
        
    def t2i_prompt_template(self, message):
        new_message = [
            {"role": "user", "content": s['value']} 
            for s in message if s['type'] == 'text'
        ]
        query = self.tokenizer.apply_chat_template(
            new_message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        ) 
        return query
        
    def load_jsonl(self, jsonl_path):
        prompts = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    prompts.append(obj.get("prompt", ""))
        return prompts
    
    @torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True)
    def generate(self, message, dataset=None, num_images: int = 4):
        data_proto = DataProtocol(device=self.device, seq_dim=0,tokenizer=self.tokenizer, vae_tokenizer=self.vae_tokenizer)
        
        if self.mode == "understand":
            query, img = self.vqa_prompt_template(message)
            model_inputs = self.tokenizer([query], return_tensors="pt").to(self.device)
            model_inputs['data_proto'] = data_proto(model_inputs['input_ids'][0],image_paths=img,spatial_patch_size=self.patch_size)

            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=512,
            )
            output_ids = generated_ids[0][len(model_inputs['input_ids'][0]):].tolist()

            try:
                index = len(output_ids) - output_ids[::-1].index(151668)  # </think>
            except ValueError:
                index = 0

            input_content = self.tokenizer.decode(model_inputs['input_ids'][0], skip_special_tokens=True)
            thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
            content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
            return content

        # ======== T2I 生成逻辑 ========
        outroot = os.environ.get(
            "GEN_OUTROOT",
            os.path.join("./outputs", self.__class__.__name__, self.ckpt_exp_name, str(self.ckpt_iter))
        )
        outroot_lower = outroot.lower()
        use_geneval = ("geneval" in outroot_lower)
        use_dpg = ("dpg" in outroot_lower)

        # 仅文本进模型
        message_new = [m for m in message if m.get("type") != 'metadata']
        query = self.t2i_prompt_template(message_new)
        model_inputs = self.tokenizer([query], return_tensors="pt").to(self.device)

        base_out_dir = os.path.join(outroot, 'generation')

        # 通用 data_proto 设置（不改你的geneval逻辑）
        print(message_new)
        data_proto.gen_prompt = message_new
        data_proto.gen_apd_vis_id_after_text = self.config.text_encoder['apd_vis_id_after_text']
        data_proto.gen_enable_prompt_template = self.config.text_encoder['enable_prompt_template']
        data_proto.gen_patch_size = self.patch_size
        data_proto.gen_negative_prompt = ''

        # ========== 分支一：保持 geneval 原样（不做任何改动） ==========
        if use_geneval and not use_dpg:
            if hasattr(self, "shard_start"):
                global_id = int(self.shard_start) + int(self.gen_img_count)
            else:
                global_id = int(self.gen_img_count) * int(self.ws) + int(self.rank)

            per_json_dir = os.path.join(base_out_dir, f"{global_id:05d}")
            per_id_dir = os.path.join(per_json_dir, "samples")
            os.makedirs(per_id_dir, exist_ok=True)

            all_contents = []
            for rep in range(num_images):
                data_proto.gen_img_dir = per_id_dir
                data_proto.gen_img_path = f"{rep:05d}"   # 维持原来的 00000 命名
                data_proto.gen_repeat_idx = rep

                local_inputs = {
                    **{k: v for k, v in model_inputs.items()},
                    'hard_gen': True,
                    'data_proto': data_proto(model_inputs['input_ids'][0], spatial_patch_size=self.patch_size)
                }
                generated_ids = self.model.generate(
                    **local_inputs,
                    max_new_tokens=512,
                )
                output_ids = generated_ids[0][len(model_inputs['input_ids'][0]):].tolist()
                try:
                    idx = len(output_ids) - output_ids[::-1].index(151668)
                except ValueError:
                    idx = 0

                thinking_content = self.tokenizer.decode(output_ids[:idx], skip_special_tokens=True).strip("\n")
                content = self.tokenizer.decode(output_ids[idx:], skip_special_tokens=True).strip("\n")
                all_contents.append(content)

            os.makedirs(per_json_dir, exist_ok=True)
            out_path = os.path.join(per_json_dir, "metadata.jsonl")
            save_metadata_jsonl(message, out_path)

            self.gen_img_count += 1
            return all_contents[-1] if all_contents else ""

        # ========== 分支二：DPG 命名规范 ==========
        # 用 metadata.filename（无后缀）作为文件夹名，图像命名为 1..num_images
        stem = None
        for m in message:
            if m.get("type") == "metadata":
                v = m.get("value", {})
                if isinstance(v, dict) and v.get("filename"):
                    stem = str(v["filename"]).strip()
                    break
                elif isinstance(v, str) and v.strip():
                    stem = os.path.splitext(v.strip())[0]
                    break
        # 兜底：metadata 缺失时给一个稳定的 fallback（不影响 geneval 逻辑）
        if not stem:
            if hasattr(self, "shard_start"):
                fallback_id = int(self.shard_start) + int(self.gen_img_count)
            else:
                fallback_id = int(self.gen_img_count) * int(self.ws) + int(self.rank)
            stem = f"{fallback_id:05d}"

        per_json_dir = os.path.join(base_out_dir, stem)  # 目录名 = 无后缀文件名
        per_id_dir = per_json_dir                        # 不建 samples/ 子目录
        os.makedirs(per_id_dir, exist_ok=True)

        all_contents = []
        for rep in range(num_images):
            data_proto.gen_img_dir = per_id_dir
            data_proto.gen_img_path = str(rep + 1)   # 1,2,3,4 —— 你的 _dump_img 会自动加 .jpg
            data_proto.gen_repeat_idx = rep

            local_inputs = {
                **{k: v for k, v in model_inputs.items()},
                'hard_gen': True,
                'data_proto': data_proto(model_inputs['input_ids'][0], spatial_patch_size=self.patch_size)
            }
            generated_ids = self.model.generate(
                **local_inputs,
                max_new_tokens=512,
            )
            output_ids = generated_ids[0][len(model_inputs['input_ids'][0]):].tolist()
            try:
                idx = len(output_ids) - output_ids[::-1].index(151668)
            except ValueError:
                idx = 0

            thinking_content = self.tokenizer.decode(output_ids[:idx], skip_special_tokens=True).strip("\n")
            content = self.tokenizer.decode(output_ids[idx:], skip_special_tokens=True).strip("\n")
            all_contents.append(content)

        os.makedirs(per_json_dir, exist_ok=True)
        out_path = os.path.join(per_json_dir, "metadata.jsonl")
        save_metadata_jsonl(message, out_path)

        self.gen_img_count += 1
        return all_contents[-1] if all_contents else ""


    