import torch
from diffusers import AutoencoderKL
import os 


class SDVAE:
    def __init__(self, 
                 device, 
                 dtype, 
                 local_file_only=False, 
                 z_dim=4,
                 vae_pth='/pfs/mgq/github/stabilityai/sd-vae-ft-ema',
                 **kwargs):
        self.vae = AutoencoderKL.from_pretrained(vae_pth, local_file_only=local_file_only).to(device).eval()
        self.device = device
        self.dtype = dtype

    @torch.no_grad
    def encode(self, x):
        if x.ndim==5:
            x = x.squeeze(1)
        latents = self.vae.encode(x.to(self.device))
        latents = latents.latent_dist.sample().mul_(0.18215).to(self.dtype)
        return latents.unsqueeze(1)
    
    @torch.no_grad
    def decode(self, latents):
        if latents.ndim==5:
            latents = latents.squeeze(1)
        latents = latents.to(next(self.vae.parameters()).dtype)
        x = self.vae.decode((latents/0.18215).to(self.device))
        return x['sample'].unsqueeze(1)
    
    def parameters(self, *args, **kwargs):
        return self.vae.parameters(*args, **kwargs)

