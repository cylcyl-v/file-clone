import os
# -*- coding:utf-8 -*-
import os
import sys
from tqdm import tqdm
import glob
from loguru import logger
from warnings import simplefilter
import datetime
import json
import torch
import torch.nn as nn
from .modules.ema import ModelEMA
from torch.utils.tensorboard.writer import SummaryWriter
from ..utils import complex_to_device, Meter, adaptively_load_state_dict, AsyncCheckpointSaver
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor


torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
# Disable transformers outputs weights.
simplefilter(action='ignore', category=FutureWarning)



class TrainerDistributed:
    def __init__(self, config, model, loss_fn, optimizer, scheduler=None):
        # Basic Params
        self.config = config
        self.max_grad_norm = getattr(config, 'max_grad_norm', None)
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.async_saver = AsyncCheckpointSaver(max_workers=getattr(config, 'max_workers', 2))
        
        self.rank = self.config.rank
        self.local_rank = self.config.local_rank
        self.global_step = 0
        self.accumu_gen_tokens = 0
        self.accumu_und_tokens = 0
        
        self.n_gpu = torch.cuda.device_count()
        self.device = f"cuda:{self.local_rank}"
        self.dtype = torch.bfloat16 if config.dtype == 'bf16' else torch.float16
        if config.dtype == 'fp16':
            self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        else:
            self.scaler = None

        self.log_dir = self.config.log_dir
        self.ckpt_dir = self.config.ckpt_dir
        
        self.enable_write = (self.rank == 0)
        self.enable_fsdp = getattr(self.config, 'dist', False)
        if self.enable_fsdp:
            self.num_shard = getattr(self.config.dist, 'num_shard', 1)
        else:
            self.num_shard = 1
        self.enable_save = self.rank < self.num_shard
        
        if self.enable_write:
            self.setting_dir = os.path.join(self.config.log_dir, "settings")
            os.makedirs(self.setting_dir, exist_ok=True)
            self.save_settings(setting_dir=self.setting_dir)
            
            if self.config.enable_tb:
                self.writer = SummaryWriter(log_dir=self.config.tb_dir)
            
            self.register_forward_activation_hooks(self.model)
            
        self.enable_ema = (self.rank == 0) and (self.config.enable_ema)
        if self.enable_ema:
            model.ema = ModelEMA(model)
        
        if self.rank == 0:
            logger.info(f"Trainer initialized with config: {self.config}")

    def register_forward_activation_hooks(self, model):
        def get_activation(name):
            def forward_hook(module, input, output):
                if isinstance(output, tuple):
                    out, _ = output
                else:
                    out = output
                max_activation = out.abs().max()
                if self.config.enable_tb and self.enable_write:
                    self.writer.add_scalar(f'activations/{name}', max_activation.float(), self.global_step)
                
            return forward_hook
        if hasattr(model, 'module'):
            model = model.module
        if hasattr(model, 'model'): # for qwendit blocks
            layers = model.model.layers
        else:
            layers = model.transformer_blocks
        for layer, block in enumerate(layers):
            block.register_forward_hook(get_activation(f'layer-{layer}'))

    def check_outputs(self, outputs):
        error_message = 'Model output must be a dict. The key must be "class_subclass" format.' \
                        ' "class" can only be loss, metric, or logits. "subclass" should be a string.' \
                        ' But got an unexpected key %s'
        loss_total_list = [
            e for e in outputs.keys() if e.startswith('loss_total')]
        if not loss_total_list:
            raise ValueError(
                'Model output must contain a key startswith "loss_total"!')

        for k, v in outputs.items():
            split_res = k.split('_')
            if len(split_res) < 2:
                raise ValueError(error_message % k)
            if k.split('_')[0] not in ['loss', 'metric', 'logits']:
                raise ValueError(error_message % k)

    def train(self, train_loader):
        # 准备训练参数
        total_steps = getattr(self.config, 'total_steps', 100000000)
        resume = getattr(self.config, 'resume', True)
        save_step = getattr(self.config, 'save_step', 2000)
        resume_ckpt = getattr(self.config, 'resume_ckpt', -1) # -1表示最后一个，其余表示对应checkpoint
        gradient_accumulate_steps = getattr(self.config, 'gradient_accumulate_steps', 1)

        if resume:
            self.load_checkpoint_for_resume(checkpoint_id=resume_ckpt)
        else:
            logger.warning('Dangerous! You set resume=False. Auto overriting under %s' % self.ckpt_dir)

        self.model.train()
        
        train_meter = Meter()
        if self.enable_write:
            pbar = tqdm(total = total_steps)
            pbar.update(self.global_step)

        self.optimizer.zero_grad()
        for step, inputs in enumerate(train_loader):
            if self.global_step >= total_steps:
                break

            inputs = complex_to_device(inputs, self.device, non_blocking=True)
            inputs['global_step'] = self.global_step
            
            with torch.autocast(device_type='cuda', dtype=self.dtype, enabled=True):
                outputs = self.model(**inputs)
                loss, extra_loss = self.loss_fn(inputs, outputs)
                loss = loss/gradient_accumulate_steps
                
                if self.dtype == torch.float16:
                    self.scaler.scale(loss).backward()
                    if (step + 1) % gradient_accumulate_steps == 0:
                        if self.max_grad_norm is not None and self.max_grad_norm > 0:
                            self.scaler.unscale_(self.optimizer)
                            max_grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.max_grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                else: 
                    loss.backward()
                    if (step + 1) % gradient_accumulate_steps == 0:
                        if self.max_grad_norm is not None and self.max_grad_norm > 0:
                            max_grad_norm = nn.utils.clip_grad_norm_(
                                self.model.model.parameters(), self.max_grad_norm)
                            max_grad_norm_head = nn.utils.clip_grad_norm_(
                                self.model.unwrap_parameters(), self.max_grad_norm)
                            # max_grad_norm = nn.utils.clip_grad_norm_(
                            #     self.model.parameters(), self.max_grad_norm)

                        if self.enable_fsdp:
                            self.model.sync_unwrap_grads()              
                        self.optimizer.step()
                
                if (step + 1) % gradient_accumulate_steps == 0:
                    metric_and_loss = {
                        'lr': self.optimizer.param_groups[0]['lr'],
                        'max_grad_norm': max_grad_norm.item(),
                        'max_grad_norm_head': max_grad_norm_head.item(),
                        'loss': loss.item(),
                    }
                    
                    self.optimizer.zero_grad()
                    self.global_step += 1
                
                    if self.enable_write and self.config.enable_tb:
                        if extra_loss:
                            metric_and_loss.update(extra_loss)
                            self.accumu_gen_tokens += metric_and_loss.get('gen_tokens', 0).cpu()
                            self.accumu_und_tokens += metric_and_loss.get('und_tokens', 0).cpu()
                            self.writer.add_scalar(f"token_level/fm_loss", extra_loss["fm_loss"].float(), self.accumu_gen_tokens)
                            self.writer.add_scalar(f"token_level/lm_loss", extra_loss["lm_loss"].float(), self.accumu_und_tokens)
                            
                        for k, v in metric_and_loss.items():
                            if isinstance(v, torch.Tensor):
                                self.writer.add_scalar(k, v.float(), self.global_step)
                            else:
                                self.writer.add_scalar(k, v, self.global_step)

                    train_meter.update(metric_and_loss)
                    if self.scheduler:
                        self.scheduler.step()
                
                    if self.enable_ema:
                        if hasattr(self.model, 'module'): ## DDP model
                            self.model.module.ema.update()
                        else:
                            self.model.ema.update()

                    if self.global_step % save_step == 0 and self.enable_save:
                        self.save_checkpoint(os.path.join(self.ckpt_dir, "{:010d}".format(self.global_step) + '.pth'))

                    if self.enable_write:
                        if self.global_step % getattr(self.config, 'log_interval', 10) == 0:
                            logger.info(f"Step: {self.global_step} Metering:" + str(train_meter))


    def load_checkpoint(self, checkpoint_filename):  
        if checkpoint_filename.endswith('pth'):
            checkpoint = torch.load(checkpoint_filename, map_location='cpu')
        else: 
            checkpoint = torch.load(os.path.join(checkpoint_filename, f'ckpt_{self.rank%self.num_shard}.pth'), map_location='cpu')
            
        if hasattr(self.config, 'dist'):
            device_mesh = init_device_mesh(
                "cuda", 
                mesh_shape=(max(int(os.environ.get('WORLD_SIZE',1))//self.config.dist.num_shard,1), self.config.dist.num_shard),
                mesh_dim_names=("replicate", "shard")
            )
            tmp_state_dict = checkpoint['models']
            state_dict = {}
            for k, v in tmp_state_dict.items():
                if isinstance(v, DTensor):
                    v._spec.mesh = device_mesh
                state_dict[k] = v
        else:
            state_dict = checkpoint['models']
                
        if hasattr(self.model, "module"):
            adaptively_load_state_dict(self.model.module, state_dict, ignore_prefixs = getattr(self.config, "resume_ignore_prefixs", None))
            adaptively_load_state_dict(self.optimizer, checkpoint['optimizer'])
        else:
            adaptively_load_state_dict(self.model, state_dict, ignore_prefixs = getattr(self.config, "resume_ignore_prefixs", None))
            adaptively_load_state_dict(self.optimizer, checkpoint['optimizer'])
        
        if self.scheduler and 'scheduler' in checkpoint:
            adaptively_load_state_dict(self.scheduler, checkpoint['scheduler'])

        self.global_step = checkpoint['global_step']
        self.accumu_gen_tokens = checkpoint['accumu_gen_tokens']
        self.accumu_und_tokens = checkpoint['accumu_und_tokens']

        # IMPORTANT! The models will be wrapped automatically.
        logger.warning('Loaded checkpoint %s of global_step %s' %
                       (checkpoint_filename, checkpoint['global_step']))

    def load_checkpoint_for_resume(self, checkpoint_id=-1):
        if checkpoint_id == -1: 
            #载入最后一个checkpoint
            glob_filenames = glob.glob(os.path.join(self.ckpt_dir, '*'))  #glob.glob(os.path.join(self.ckpt_dir, '*.pth')) + glob.glob(os.path.join(self.ckpt_dir)) 
            if len(glob_filenames) == 0:
                logger.warning(f'No checkpoint found in {self.ckpt_dir}, did not resume. This may happen during your first time train from scratch.')
            else:
                last_checkpoint_filename = sorted(glob_filenames,key=lambda x: x.split('/')[-1].split('.')[0].isnumeric()
                                            and int(x.split('/')[-1].split('.')[0]))[-1]
                self.load_checkpoint(last_checkpoint_filename)
                logger.warning(f'Resume from the last checkpoint {last_checkpoint_filename}.')
        else: 
            #载入特定的checkpoint
            specified_checkpoint_filename = checkpoint_id
            if not os.path.exists(specified_checkpoint_filename):
                raise ValueError(f"The specified checkpoint {specified_checkpoint_filename} does not exist.")
            else:
                self.load_checkpoint(specified_checkpoint_filename)
                logger.warning(f'Resume from the specified checkpoint {specified_checkpoint_filename}.')

    def save_checkpoint(self, checkpoint_filename):
        model_sd = self.model.module.state_dict() if hasattr(self.model, "module") else self.model.state_dict() 
        opt_sd = self.optimizer.state_dict()
    
        checkpoint = {
            'models': model_sd,
            'optimizer': opt_sd,
            'global_step': self.global_step,
            'accumu_gen_tokens': self.accumu_gen_tokens,
            'accumu_und_tokens': self.accumu_und_tokens
        }
    
        if self.scheduler:
            checkpoint['scheduler'] = self.scheduler.state_dict()
        
        if self.enable_fsdp:
            checkpoint_folder = checkpoint_filename.split('.pth')[0]
            os.makedirs(checkpoint_folder, exist_ok=True)
            torch.save(checkpoint, os.path.join(checkpoint_folder, f'ckpt_{self.rank}.pth'))
        else:
            torch.save(checkpoint, checkpoint_filename)
        
        # self.async_saver.save(checkpoint, checkpoint_filename)
        logger.warning('Saved global_step %s to %s.' %
                    (checkpoint['global_step'], checkpoint_filename))

    def save_settings(self, setting_dir):
        # setting_dir: 
        if self.enable_write:
            os.makedirs(setting_dir, exist_ok=True)
            setting_filename = os.path.join(setting_dir, f'settings_{datetime.datetime.now()}.json')
            # Save Model Setting
            type_output = [int, float, str, bool, tuple, dict, type(None), ]
            setting_dict = {item: getattr(self.config, item) for item in dir(self.config) if
                            type(getattr(self.config, item)) in type_output and not item.startswith('__')}
            setting_dict['entry_cmd'] = ' '.join(sys.argv)
            with open(setting_filename, 'w', encoding='utf-8') as f:
                json.dump(setting_dict, f, ensure_ascii=False, indent=4)
     