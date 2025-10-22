import os
import numpy as np
import random
import torch
from functools import wraps
import torch.utils._device
from ctypes import *
import loguru
from loguru import logger
import time



def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    

class EmptyInitOnDevice(torch.overrides.TorchFunctionMode):
    def __init__(self, device=None):
        self.device = device

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(func, '__module__', None) == 'torch.nn.init':
            if 'tensor' in kwargs:
                return kwargs['tensor']
            else:
                return args[0]
        if self.device is not None and func in torch.utils._device._device_constructors() and kwargs.get('device') is None:
            kwargs['device'] = self.device
        return func(*args, **kwargs)
    

def with_empty_init(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with EmptyInitOnDevice('cpu'):
            return func(*args, **kwargs)
    return wrapper


    
    
def culens2mask(
    cu_seqlens=None,
    cu_seqlens_kv=None,
    max_seqlen=None,
    max_seqlen_kv=None,
    is_causal=False
):
    assert len(cu_seqlens) == len(cu_seqlens_kv); "q k v should have same bsz..."
    bsz = len(cu_seqlens) - 1
    seqlens = cu_seqlens[1:]-cu_seqlens[:-1]
    seqlens_kv = cu_seqlens_kv[1:]-cu_seqlens_kv[:-1]
    
    attn_mask = torch.zeros(bsz, max_seqlen, max_seqlen_kv, dtype=torch.bool)
    for i, (seq_len, seq_len_kv) in enumerate(zip(seqlens, seqlens_kv)):
        if is_causal:
            attn_mask[i, :seq_len, :seq_len_kv] = torch.triu(torch.ones(seq_len, seq_len_kv), diagonal=1).bool()
        else:
            attn_mask[i, :seq_len, :seq_len_kv] = torch.ones([seq_len, seq_len_kv], dtype=torch.bool)

    return attn_mask
    
    
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_OFFLOAD_STREAM_POOL = {}
_SET_AFFINITY = False

def local_rank_to_gpu_id(local_rank):
    cuda_visible_devices = [
        int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    ]
    return cuda_visible_devices[local_rank]

def set_numa_affinity(rank, strict_bind=True):
    global _SET_AFFINITY
    if _SET_AFFINITY: return
    from ctypes.util import find_library
    class bitmask_t(Structure):
        _fields_ = [
                ('size', c_ulong),
                ('maskp', POINTER(c_ulong)),
                ]
    LIBNUMA = CDLL(find_library("numa"))
    LIBNUMA.numa_parse_nodestring.argtypes = [c_char_p]
    LIBNUMA.numa_parse_nodestring.restype = POINTER(bitmask_t)
    LIBNUMA.numa_run_on_node_mask.argtypes = [POINTER(bitmask_t)]
    LIBNUMA.numa_run_on_node_mask.restype = c_int
    if strict_bind:
        LIBNUMA.numa_set_membind.argtypes = [POINTER(bitmask_t)]
        LIBNUMA.numa_set_membind.restype = c_void_p
    else:
        LIBNUMA.numa_set_preferred.argtypes = [POINTER(bitmask_t)]
        LIBNUMA.numa_set_preferred.restype = c_void_p

    def numa_bind(nid: int):
        bitmask = LIBNUMA.numa_parse_nodestring(bytes(str(nid), "ascii"))
        LIBNUMA.numa_run_on_node_mask(bitmask)
        if strict_bind:
            LIBNUMA.numa_set_membind(bitmask)
        else:
            LIBNUMA.numa_set_preferred(bitmask)

    gpu_id = local_rank_to_gpu_id(rank)
    numa_nodes = LIBNUMA.numa_num_configured_nodes()
    logger.info(f'NUMA BIND INFO {rank}, {gpu_id}, {numa_nodes}, {gpu_id // (torch.cuda.device_count() // numa_nodes)}')
    numa_bind(gpu_id // (torch.cuda.device_count() // numa_nodes))

    _SET_AFFINITY = True
    


def complex_to_device(data, device, non_blocking=False):
    """
    Recursively move complex data structures (dict, list, tuple) to a specified device.
    """
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=non_blocking)
    elif isinstance(data, dict):
        return {k: complex_to_device(v, device, non_blocking=non_blocking) for k, v in data.items()}
    elif isinstance(data, list):
        return [complex_to_device(item, device, non_blocking=non_blocking) for item in data]
    elif isinstance(data, tuple):
        return tuple(complex_to_device(item, device, non_blocking=non_blocking) for item in data)
    else:
        return data  
    
def complex_to_device_and_dtype(complex, device, dtype=torch.bfloat16, non_blocking=False):
    if isinstance(complex, np.ndarray):
        return complex_to_device_and_dtype(torch.tensor(complex), device, dtype, non_blocking)
    elif isinstance(complex, torch.Tensor):
        return complex.to(device, dtype, non_blocking=non_blocking)
    elif isinstance(complex, dict):
        return {k: complex_to_device_and_dtype(v, device, dtype, non_blocking=non_blocking) for k, v in complex.items()}
    elif isinstance(complex, list) or isinstance(complex, tuple):
        return [complex_to_device_and_dtype(e, device, dtype, non_blocking=non_blocking) for e in complex]
    elif isinstance(complex, str) or isinstance(complex, bytes) or \
            isinstance(complex, int) or isinstance(complex, float):
        return complex
    elif complex is None:
        return complex
    else:
        print('Unsupported complex', type(complex))
        # raise ValueError('Unsupported complex', complex)



class Meter(object):
    def __init__(self):
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def update(self, val, n=1):
        if isinstance(val, torch.Tensor):
            val = val.item()
        if isinstance(val, (int, float)):
            self.val = val
            if self.sum:
                self.sum += val * n
            else:
                self.sum = val * n
            if self.count:
                self.count += n
            else:
                self.count = n
            self.avg = self.sum / self.count
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, torch.Tensor):
                    val[k] = v.item()
            if self.val:
                for k in val.keys():
                    self.val[k] = val[k]
            else:
                self.val = val
            if self.sum:
                for k in val.keys():
                    if k in self.sum:
                        self.sum[k] = self.sum[k] + val[k] * n
                    else:
                        self.sum[k] = val[k] * n
            else:
                self.sum = {k: val[k] * n for k in val.keys()}
            if self.count:
                for k in val.keys():
                    if k in self.count:
                        self.count[k] = self.count[k] + n
                    else:
                        self.count[k] = n
            else:
                self.count = {k: n for k in val.keys()}
            self.avg = {k: self.sum[k] / self.count[k]
                        for k in self.count.keys()}
        else:
            raise ValueError('Not supported type %s' % type(val))

    def __str__(self):
        if isinstance(self.avg, dict):
            outputs = {}
            for k, v in self.avg.items():
                if 'lr' in k:
                    outputs[k] = '%.3e' % v
                else:
                    outputs[k] = '%.4f' % v
            self.val = None
            self.avg = None
            self.sum = None
            self.count = None
            return str(outputs)
        else:
            return 'Nan'



class Timer:
    def __init__(self, task):
        self.task = task
    
    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end_time = time.time()
        self.elapsed_time = self.end_time - self.start_time
        logger.info(f"{self.task} 消耗的时间: {self.elapsed_time:.4f} s")
        

def cal_model_parameters(model):
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"""|model params|\n|{num_params/1024.0/1024.0/1024.0} B|""")
    return num_params



def setup_global_logger(level="INFO", only_rank0=True, log_file=None, overwrite=False):
    # 创建新 logger
    logger = loguru.logger
    logger.remove()

    try:
        import torch.distributed as dist
        rank = dist.get_rank() if dist.is_initialized() else 0
    except ImportError:
        rank = int(os.environ.get("LOCAL_RANK", 0))

    if only_rank0 and rank != 0:
        logger.remove()
    else:
        # logger.add(sys.stderr, level=level, enqueue=True)
        logger.add(
                    sink=lambda msg: print(msg, end=""),  # 输出到终端
                    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                        "<level>{level: <8}</level> | "
                        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
                        "<level>{message}</level>",
                    colorize=True,  # 启用颜色
                )

        if log_file:
            if os.path.isdir(log_file):
                log_file = os.path.join(log_file, f'log_rank{rank}.txt')
            logger.add(log_file, level=level, enqueue=True, mode="w" if overwrite else "a")

    # 把 loguru 的全局 logger 指向我们配置的实例
    loguru.logger = logger
    return logger

