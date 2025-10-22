import os
import torch
import io
import aiofiles
import asyncio
import threading
import functools
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Union
from loguru import logger
import copy
from .utils import complex_to_device
from torch.distributed.fsdp import (
    fully_shard,
    FSDPModule,
    MixedPrecisionPolicy
)
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.distributed.checkpoint.state_dict import _init_optim_state
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.distributed.checkpoint.state_dict import _init_optim_state
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)


def adaptively_load_state_dict(target, state_dict, print_common_dict=False, ignore_prefixs=None, printable=True):
    """
    Function to adaptively load state_dict into target models, optimizers, or schedulers.

    Args:
        target: The model, optimizer, or scheduler to load the state_dict into.
        state_dict: The pretrained state_dict.
        print_common_dict: Whether to print common loaded weights (default is False).
        ignore_prefixs: List of prefixes to ignore when loading state_dict (default is None).
        printable: Whether to print warnings and info (default is True).
    """
    # Check if target is a model (has state_dict method)
    if isinstance(target, torch.nn.Module):
        target_dict = target.state_dict()
    elif isinstance(target, torch.optim.Optimizer):
        target_dict = target.state_dict()  # Optimizer state dict
    elif isinstance(target, torch.optim.lr_scheduler._LRScheduler):
        target_dict = target.state_dict()  # Scheduler state dict
    else:
        raise ValueError(f"Unsupported target type: {type(target)}")

    # Handle ignoring specific prefixes in state_dict
    if ignore_prefixs is not None:
        for ig_p in ignore_prefixs:
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(ig_p)}

    try:
        common_dict = {k: v for k, v in state_dict.items() if k in target_dict and ((isinstance(v, torch.Tensor) and v.size() == target_dict[k].size()) or not isinstance(v, torch.Tensor))}

    except Exception as e:
        if printable:
            logger.error(f'Load error {e}')
            logger.error(f"state_dict.keys(): {str(state_dict.keys())}")
        common_dict = {k: v for k, v in state_dict.items() if k in target_dict}

    # Handle param_groups mismatch for optimizer state_dict
    if isinstance(target, torch.optim.Optimizer) and 'param_groups' in common_dict:
        if common_dict['param_groups'][0]['params'] != target.state_dict()['param_groups'][0]['params']:
            if printable:
                logger.error('Detected mismatch params, auto adapt state_dict to current')
            common_dict = target.state_dict()

    # Update target state_dict
    target_dict.update(common_dict)

    if isinstance(target, torch.nn.Module):
        target.load_state_dict(target_dict)
    # elif isinstance(target, torch.optim.Optimizer):
    #     target.load_state_dict(target_dict)
    elif isinstance(target, torch.optim.lr_scheduler._LRScheduler):
        target.load_state_dict(target_dict)

    # Identify missing and unexpected keys
    missing_keys = [k for k in target_dict.keys() if k not in common_dict]
    unexpected_keys = [k for k in state_dict.keys() if k not in common_dict]

    # Print warnings if necessary
    if printable and int(os.getenv('RANK', '-1')) in [0, 1, -1]:
        if len(unexpected_keys) != 0:
            logger.warning(f"{len(unexpected_keys)} weights in pretrained model, not used in your model: {unexpected_keys}")
        if len(missing_keys) != 0:
            logger.warning(f"{len(missing_keys)} weights in your model, not used in pretrained model: {missing_keys}")
        if len(common_dict) != 0 and print_common_dict:
            logger.warning(f"{len(common_dict)} weights in your model and pretrained model, successfully loaded: {list(common_dict.keys())}")
        if len(unexpected_keys) == 0 and len(missing_keys) == 0:
            logger.warning("Strictly loaded state_dict.")
            

class AsyncCheckpointSaver:
    def __init__(self, max_workers: int = 2):
        """
        :param max_workers: 子进程数量，用于并行序列化 (torch.save)
        """
        # 后台事件循环线程
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

        # 序列化进程池
        self.executor = ProcessPoolExecutor(max_workers=max_workers)
        self.tasks: List[asyncio.Future] = []

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    @staticmethod
    def _serialize_checkpoint(checkpoint: Dict) -> bytes:
        """在子进程中运行，序列化 checkpoint"""
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        return buffer.getvalue()

    async def _async_save_bytes(self, data: bytes, path: str):
        """把序列化好的数据异步写入磁盘"""
        async with aiofiles.open(path, 'wb') as f:
            await f.write(data)
        print(f"[AsyncCheckpointSaver] Saved: {path}")

    async def _async_save_checkpoint(self, checkpoint: Dict, path: str):
        # 在子进程中序列化
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(self.executor, self._serialize_checkpoint, checkpoint)
        # 异步写盘
        await self._async_save_bytes(data, path)

    async def _async_save_multiple(self, checkpoints: Dict[str, Dict]):
        """并行保存多个文件，key=path, value=checkpoint"""
        await asyncio.gather(*[
            self._async_save_checkpoint(ckpt, path)
            for path, ckpt in checkpoints.items()
        ])

    def save(self, checkpoints: Union[Dict, Dict[str, Dict]], path: str = None):
        """
        提交保存任务到后台事件循环
        :param checkpoints: 单个 checkpoint (dict) 或多个 {path: checkpoint_dict}
        :param path: 如果是单个 checkpoint，需要提供保存路径
        """
        checkpoints = complex_to_device(copy.deepcopy(checkpoints), 'cpu')
        if isinstance(checkpoints, dict) and path is not None:
            # 单文件模式
            coro = self._async_save_checkpoint(checkpoints, path)
        elif isinstance(checkpoints, dict) and path is None:
            # 多文件模式
            coro = self._async_save_multiple(checkpoints)
        else:
            raise ValueError("Invalid arguments: provide either (checkpoint, path) or {path: checkpoint_dict}")

        task = asyncio.run_coroutine_threadsafe(coro, self.loop)
        self.tasks.append(task)

    def wait_all(self):
        """等待所有后台保存任务完成"""
        for task in self.tasks:
            task.result()  # 阻塞直到完成
        self.tasks.clear()

    def shutdown(self):
        """清理后台线程与进程池"""
        self.wait_all()
        self.executor.shutdown(wait=True)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


def fsdp_get_full_model_state_dict(model: FSDPModule):
    sharded_sd = model.state_dict()
    cpu_state_dict = {}
    for param_name, sharded_param in sharded_sd.items():
        if isinstance(sharded_param, DTensor):
            full_param = sharded_param.full_tensor()
        else:
            full_param = sharded_param
        if torch.distributed.get_rank() == 0:
            cpu_state_dict[param_name] = full_param.cpu()
        else:
            del full_param
    return cpu_state_dict


def fsdp_get_full_optimizer_state_dict(
    opt: torch.optim.Optimizer,
):

    is_rank_zero = torch.distributed.get_rank() == 0
    sharded_sd = opt.state_dict()
    sharded_state = sharded_sd["state"]
    full_state = {}
    for group_id, sharded_group in sharded_state.items():
        group_state = {}
        for attr, sharded_tensor in sharded_group.items():
            if isinstance(sharded_tensor, DTensor):
                # "exp_avg" in AdamW is `DTensor`
                full_tensor = sharded_tensor.full_tensor()
            else:
                # "step" in AdamW is plain tensor
                full_tensor = sharded_tensor
            if is_rank_zero:
                group_state[attr] = full_tensor.cpu()
            else:
                del full_tensor
        if is_rank_zero:
            full_state[group_id] = group_state
        else:
            del group_state
    if is_rank_zero:
        return {
            "param_groups": sharded_sd["param_groups"],
            "state": full_state,
        }
    else:
        return {}


def fsdp_load_model(model: FSDPModule, model_state_dict):
    meta_sharded_sd = model.state_dict()
    sharded_sd = {}
    for param_name, full_tensor in model_state_dict.items():
        sharded_meta_param = meta_sharded_sd.get(param_name)
        if isinstance(sharded_meta_param, DTensor):
            sharded_tensor = distribute_tensor(
                full_tensor,
                sharded_meta_param.device_mesh,
                sharded_meta_param.placements,
            )
            sharded_sd[param_name] = torch.nn.Parameter(sharded_tensor)
        else:
            sharded_sd[param_name] = sharded_meta_param
    # choose `assign=True` since we cannot call `copy_` on meta tensor
    model.load_state_dict(sharded_sd, strict=False)


def fsdp_load_optim(opt: torch.optim.Optimizer, optim_state_dict):
    PARAMS = "params"

    _init_optim_state(opt)
    param_groups = opt.state_dict()["param_groups"]
    state = opt.state_dict()["state"]

    full_param_groups = optim_state_dict["param_groups"]
    full_state = optim_state_dict["state"]

    for param_group, full_param_group in zip(param_groups, full_param_groups):
        for key, value in full_param_group.items():
            if key == PARAMS:
                continue
            param_group[key] = value
        for pid, full_pid in zip(param_group[PARAMS], full_param_group[PARAMS]):
            if pid not in state:
                continue
            param_state = state[pid]
            full_param_state = full_state[full_pid]
            for attr, full_tensor in full_param_state.items():
                sharded_tensor = param_state[attr]
                if isinstance(sharded_tensor, DTensor):
                    # exp_avg is DTensor
                    param_state[attr] = distribute_tensor(
                        full_tensor,
                        sharded_tensor.device_mesh,
                        sharded_tensor.placements,
                    )
                else:
                    # step is plain tensor
                    param_state[attr] = full_tensor
    opt.load_state_dict(
        {
            "param_groups": param_groups,
            "state": state,
        }
    )


def grad_checkpoint_check_fn(module):
    module_options = (
        eval("Qwen3DiTLayer")
    )
    return isinstance(module, module_options)


def fsdp_wrapper(original_model, fsdp_config):
    if fsdp_config.sharding_strategy == 'HYBRID_SHARD':
        device_mesh = init_device_mesh(
            "cuda", 
            mesh_shape=(max(int(os.environ.get('WORLD_SIZE',1))//fsdp_config.num_shard,1), fsdp_config.num_shard),
            mesh_dim_names=("replicate", "shard")
        )
    else:
        device_mesh = None
        
    fsdp_kwargs = {
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False
        ),
        "mesh": device_mesh,
        "offload_policy": None,
    }
        
    for layer in original_model.model.layers:
        fully_shard(layer, **fsdp_kwargs)
    fully_shard(original_model, **fsdp_kwargs, ignored_params=original_model.unwrap_parameters())    
    
    if fsdp_config.enable_checkpointing:
        apply_activation_checkpointing(
            original_model, 
            checkpoint_wrapper_fn=functools.partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ), 
            check_fn=lambda x: True
        )
    return original_model, device_mesh

