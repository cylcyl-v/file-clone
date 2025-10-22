import torch
import os
from ..utils import setup_global_logger
from ..utils import fsdp_wrapper
from loguru import logger


def init_dist(config):
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK',0))
    world_size = int(os.environ.get('WORLD_SIZE',1))
    
    torch.distributed.init_process_group(backend='nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(local_rank)
    
    logger = setup_global_logger(level="INFO", only_rank0=True, log_file=config.log_dir, overwrite=False)
    logger.info(f"Initializing process group and logger system...")
    return rank, local_rank, world_size


    
class BaseExp:
    def __init__(self, config):
        self.config = config
        self.rank, self.local_rank, self.world_size = init_dist(self.config)
        self.config.rank, self.config.local_rank, self.config.world_size = self.rank, self.local_rank, self.world_size 
        self.device, self.dtype = f"cuda:{self.config.local_rank}", torch.bfloat16 if config.dtype == 'bf16' else torch.float16
        self.config.device = self.device

        self.model = None
        self.loss_func = None
        self.optimizer = None
        self.scheduler = None

    def train(self):
        self.trainer.train(self.dataloader)        

    def sync_model(self, model):
        for param in model.parameters():
            torch.distributed.broadcast(param.data, src=0)
            
    def wrap_model(self):
        if hasattr(self.model, 'module'):
            raise ValueError('You do not need to wrap a models with modules.')
        
        logger.info(f"local rank: {self.local_rank} begin distribution wrap...")
        
        if getattr(self.config, 'dist', False):
            fsdp_wrapper(self.model, self.config.dist)
            logger.info("model is wrapped as FSDP...")
        else:
            self.model.to(self.device)
            if self.dtype == torch.bfloat16:
                self.model.to(dtype=torch.bfloat16)
            elif self.dtype == torch.float16:
                self.model.to(dtype=torch.float)

            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=getattr(self.config, 'find_unused_parameters', False)
            )
            self.model._set_static_graph()
            logger.info(f"local rank: {self.local_rank} finished model distributed wrap...")
        