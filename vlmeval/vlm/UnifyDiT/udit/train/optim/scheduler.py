import torch
import math

        
class WarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, initial_lr, max_lr, 
                 decay_type="constant", decay_steps=None, min_lr=1e-7, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.initial_lr = initial_lr
        self.max_lr = max_lr
        self.decay_type = decay_type
        self.decay_steps = decay_steps or warmup_steps * 10  # 默认衰减步数
        self.min_lr = min_lr
        
        # 保存初始学习率到base_lrs
        if not hasattr(optimizer, '_lr'):
            for group in optimizer.param_groups:
                group.setdefault('initial_lr', group['lr'])
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """计算当前学习率"""
        step = self.last_epoch + 1  # last_epoch从-1开始，所以+1
        
        if step < self.warmup_steps:
            # Warmup阶段：线性增长
            lr = self.initial_lr + (self.max_lr - self.initial_lr) * (step / self.warmup_steps)
        else:
            # Warmup后的衰减阶段
            decay_step = step - self.warmup_steps
            
            if self.decay_type == "linear":
                # 线性衰减
                lr = max(
                    self.max_lr - (self.max_lr - self.min_lr) * (decay_step / self.decay_steps),
                    self.min_lr
                )
            elif self.decay_type == "cosine":
                # 余弦衰减
                if decay_step >= self.decay_steps:
                    lr = self.min_lr
                else:
                    lr = self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (
                        1 + math.cos(math.pi * decay_step / self.decay_steps)
                    )
            elif self.decay_type == "exponential":
                # 指数衰减
                decay_rate = 0.95
                lr = max(self.max_lr * (decay_rate ** (decay_step / 1000)), self.min_lr)
            elif self.decay_type == "constant":
                # 常数（不衰减）
                lr = self.max_lr
            else:
                raise ValueError(f"Unsupported decay_type: {self.decay_type}")
        
        return [lr for _ in self.base_lrs]  # 使用base_lrs而不是param_groups
    
    def state_dict(self):
        """保存调度器状态"""
        state = {
            'warmup_steps': self.warmup_steps,
            'initial_lr': self.initial_lr,
            'max_lr': self.max_lr,
            'decay_type': self.decay_type,
            'decay_steps': self.decay_steps,
            'min_lr': self.min_lr,
            'last_epoch': self.last_epoch,
        }
        return state
    
    def load_state_dict(self, state_dict):
        """恢复调度器状态"""
        self.warmup_steps = state_dict['warmup_steps']
        self.initial_lr = state_dict['initial_lr']
        self.max_lr = state_dict['max_lr']
        self.decay_type = state_dict['decay_type']
        self.decay_steps = state_dict['decay_steps']
        self.min_lr = state_dict['min_lr']
        self.last_epoch = state_dict['last_epoch']