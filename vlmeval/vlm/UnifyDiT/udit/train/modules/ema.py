import torch
from copy import deepcopy
from weakref import ref


class ModelEMA(torch.nn.Module):
    """
    Model Exponential Moving Average from https://github.com/rwightman/pytorch-image-models
    Keep a moving average of everything in the model state_dict (parameters and buffers).
    This is intended to allow functionality like
    https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
    A smoothed version of the weights is necessary for some training schemes to perform well.
    This class is sensitive where it is initialized in the sequence of model init,
    GPU assignment and distributed training wrappers.
    """

    def __init__(self, model):
        """
        Args:
            model (nn.Module): model to apply EMA.
        """
        super().__init__()
        # Create EMA
        self.ema = None
        self.model_ref = ref(model)
        self.loaded_flag = False
    
    def init_if_not(self):
        # delayed initialization, escape type-cast
        if self.ema is None:
            self.ema = deepcopy(self.model_ref()).eval().float()
            for p in self.ema.parameters():
                p.requires_grad_(False)

    def update(self, decay=0.9999):
        self.init_if_not()
        # Update EMA parameters
        with torch.no_grad():
            msd = self.model_ref().state_dict()
            for k, v in self.ema.state_dict().items():
                if k.startswith('ema.'):
                    continue
                if v.dtype.is_floating_point:
                    v *= decay
                    v += (1.0 - decay) * msd[k].detach()

    def load_state_dict(self, *args, **kwargs):
        self.init_if_not()
        missing, unexpected = super().load_state_dict(*args, **kwargs)
        self.loaded_flag = not missing and not unexpected
        return missing, unexpected
    
   