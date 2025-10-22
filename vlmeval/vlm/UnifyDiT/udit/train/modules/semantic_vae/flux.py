from dataclasses import dataclass
import torch
from einops import rearrange
from torch import Tensor, nn
import numpy as np
from functools import partial
from .....udit.utils import adaptively_load_state_dict

@dataclass
class AutoEncoderParams:
    resolution: int
    in_channels: int
    ch: int
    out_ch: int
    ch_mult: list[int]
    num_res_blocks: int
    z_channels: int
    latents_dim: int
    scale_factor: float
    shift_factor: float



def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

        self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def attention(self, h_: Tensor) -> Tensor:
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, h, w = q.shape
        q = rearrange(q, "b c h w -> b 1 (h w) c").contiguous()
        k = rearrange(k, "b c h w -> b 1 (h w) c").contiguous()
        v = rearrange(v, "b c h w -> b 1 (h w) c").contiguous()
        h_ = nn.functional.scaled_dot_product_attention(q, k, v)

        return rearrange(h_, "b 1 (h w) c -> b c h w", h=h, w=w, c=c, b=b)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj_out(self.attention(x))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = swish(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = swish(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)

        return x + h


class Downsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        # no asymmetric padding in torch conv, must do it ourselves
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: Tensor):
        pad = (0, 1, 0, 1)
        x = nn.functional.pad(x, pad, mode="constant", value=0)
        x = self.conv(x)
        return x


class Upsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor):
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        x = self.conv(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        z_channels: int,
    ):
        super().__init__()
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        # downsampling
        self.conv_in = nn.Conv2d(in_channels, self.ch, kernel_size=3, stride=1, padding=1)

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        block_in = self.ch
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        # end
        self.final_ch = block_in
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1])
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        # end
        h = self.norm_out(h)
        h = swish(h)
        h = self.conv_out(h)
        return h


class Decoder(nn.Module):
    def __init__(
        self,
        ch: int,
        out_ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        in_channels: int,
        resolution: int,
        z_channels: int,
    ):
        super().__init__()
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.ffactor = 2 ** (self.num_resolutions - 1)

        # compute in_ch_mult, block_in and curr_res at lowest res
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        self.z_shape = (1, z_channels, curr_res, curr_res)

        # z to block_in
        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, stride=1, padding=1)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        # get dtype for proper tracing
        upscale_dtype = next(self.up.parameters()).dtype

        # z to block_in
        h = self.conv_in(z)

        # middle
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        # cast to proper dtype
        h = h.to(upscale_dtype)
        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = swish(h)
        h = self.conv_out(h)
        return h


class DiagonalGaussian(nn.Module):
    def __init__(self, sample: bool = True, chunk_dim: int = 1):
        super().__init__()
        self.sample = sample
        self.chunk_dim = chunk_dim

    def forward(self, z: Tensor) -> Tensor:
        mean, logvar = torch.chunk(z, 2, dim=self.chunk_dim)
        if self.sample:
            std = torch.exp(0.5 * logvar)
            return mean + std * torch.randn_like(mean)
        else:
            return mean


class BasicAttention(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8):
        super().__init__()
        self.n_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.wqkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn = torch.nn.functional.scaled_dot_product_attention #flash_attn_func   #torch.nn.functional.scaled_dot_product_attention
        self.wo = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        # x: [B, N, embed_dim]
        xqkv = self.wqkv(x)
        xqkv = rearrange(xqkv, 'b s (h d) -> b h s d', h=self.n_heads)  # reshape to [B, N, num_heads, head_dim]
        xq, xk, xv = torch.split(xqkv, [self.head_dim]*3, dim=-1)  ## b, s, h, dim
        x = self.attn(xq, xk, xv)
        x = rearrange(x, 'b h s d -> b s (h d)')  # flatten heads
        x = self.wo(x)
        return x


class BasicTransformer(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = BasicAttention(embed_dim, num_heads)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim)
        )

    def forward(self, x, timestep=None):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    h_, w_ = grid_size
    grid_h = np.arange(h_, dtype=np.float32)
    grid_w = np.arange(w_, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = torch.from_numpy(grid.reshape([2, 1, h_, w_]))
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = torch.concat([torch.zeros([extra_tokens, embed_dim]), pos_embed], dim=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be divisible by 2")

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = torch.concat([emb_h, emb_w], dim=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos, flip_sin_to_cos=False):
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be divisible by 2")

    omega = torch.arange(embed_dim // 2, device=pos.device, dtype=torch.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = torch.outer(pos, omega)  # (M, D/2), outer product

    emb_sin = torch.sin(out)  # (M, D/2)
    emb_cos = torch.cos(out)  # (M, D/2)

    emb = torch.concat([emb_sin, emb_cos], dim=1)  # (M, D)

    # flip sine and cosine embeddings
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, embed_dim // 2 :], emb[:, : embed_dim // 2]], dim=1)

    return emb


class ViTEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_ch = config.in_ch
        num_heads = config.num_heads
        embed_dim = config.embed_dim
        num_layers = config.num_layers
        projector_dim = config.projector_dim
        self.drop_rate = config.drop_rate
        self.has_cls_token = config.cls_token
        self.cls_token_len = config.cls_token_len
        
        self.patch_embed = nn.Sequential(
            nn.LayerNorm(in_ch),
            nn.Linear(in_ch, embed_dim),
        )
        self.position_embed = partial(get_2d_sincos_pos_embed, embed_dim, cls_token=self.has_cls_token, extra_tokens=self.cls_token_len if self.has_cls_token else 0)
        # self.register_buffer("position_embed", position_embed.float().unsqueeze(0), persistent=False)
        if self.has_cls_token:
            self.cls_token = nn.Parameter(torch.randn((1, 1, embed_dim)) / torch.sqrt(torch.tensor(embed_dim)), requires_grad=True)

        self.encoder_layers = nn.ModuleList(
            [BasicTransformer(embed_dim, num_heads) for _ in range(num_layers)]
        )
        
        self.projector = nn.Linear(embed_dim, projector_dim)
        
        self.init_weights()
        
    def init_weights(self, ):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for layer in self.encoder_layers:
            layer.apply(_basic_init)

    def random_token_drop(self, x, drop_rate=0.2, keep_cls=True):
        """
        x: (batch_size, num_tokens, dim)
        drop_rate: fraction of tokens to drop
        keep_cls: always keep the [CLS] token (assume it's token 0)
        """
        B, N, D = x.shape
        if drop_rate <= 0 or drop_rate >= 1:
            return x
        
        # Generate a random mask
        num_keep = int(N * (1 - drop_rate))
        if keep_cls:
            cls_token, tokens = x[:, :1], x[:, 1:]
            N_tokens = tokens.shape[1]
            idx = torch.rand(B, N_tokens, device=x.device).argsort(dim=1)[:, :num_keep-1]
            batch_indices = torch.arange(B, device=x.device).unsqueeze(1)
            kept_tokens = tokens[batch_indices, idx]
            return torch.cat([cls_token, kept_tokens], dim=1)
        else:
            idx = torch.rand(B, N, device=x.device).argsort(dim=1)[:, :num_keep]
            batch_indices = torch.arange(B, device=x.device).unsqueeze(1)
            return x[batch_indices, idx]

    def forward(self, x):
        h, w = x.shape[-2], x.shape[-1]
        x = rearrange(x, "b c f h w -> (b f) (h w) c")  # [B, N, in_ch]
        x = self.patch_embed(x)  # [B, N, D]
        
        if self.has_cls_token:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)  # [B, 1, D]
            x = torch.cat((cls_tokens, x), dim=1)  # [B, N+1, D]
        
        x = x + self.position_embed((h,w)).to(x.device, x.dtype)  # [B, N+1, D]
        
        if self.drop_rate > 0 and self.training:
            x = self.random_token_drop(x, drop_rate=self.drop_rate, keep_cls=self.has_cls_token)  # [B, N+1', D]
        
        for depth, layer in enumerate(self.encoder_layers):
            x = layer(x)  # [B, N+1, D]
        
        return x
        
        # if self.has_cls_token:
        #     semantic_latents = self.projector(x[:, :self.cls_token_len]).squeeze(1)  # [B, D]
        #     vit_latents = x[:, self.cls_token_len:]
        # else:
        #     semantic_latents = self.projector(x.mean(dim=-2))
        #     vit_latents = x
        # return semantic_latents, vit_latents


class AutoEncoder(nn.Module):
    def __init__(self, params, sample_z: bool = True, temperature: float = 10.0, bias: float = -10.0):
        super().__init__()
        self.params = params
        self.encoder = Encoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        self.decoder = Decoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            out_ch=params.out_ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        
        self.reg = DiagonalGaussian(sample=sample_z)

    def encode(self, x: Tensor) -> Tensor:
        z = self.reg(self.encoder(x))
        return z

    def decode(self, z: Tensor) -> Tensor:
        z = self.decoder(z)
        return z


class SemanticVAE(nn.Module):
    def __init__(self,
                 z_dim=16,
                 vae_pth='/pfs/mgq/shared_ckpts/black-forest-labs/FLUX.1-dev/ae.safetensors',
                 ):
        super().__init__()
        self.model = AutoEncoder(
            AutoEncoderParams(
                    resolution=256,
                    in_channels=3,
                    ch=128,
                    out_ch=3,
                    ch_mult=[1, 2, 4, 4],
                    num_res_blocks=2,
                    z_channels=16,
                    latents_dim=4096,
                    scale_factor=0.3611,
                    shift_factor=0.1159,
                ), 
                sample_z=True
            ).eval()
        
        if vae_pth.endswith('pth'):
            state_dict = torch.load(vae_pth, map_location='cpu')
            if 'models' in state_dict:
                state_dict = state_dict['models']
            adaptively_load_state_dict(self.model, state_dict)
        else:
            raise Exception(f"flux vae not supported file end name...")
        self.model.to(f"cuda:{torch.cuda.current_device()}")
        
    def encode(self, x: Tensor) -> Tensor:
        return self.model.encode(x.squeeze(1)).unsqueeze(1)

    def decode(self, z: Tensor) -> Tensor:
        return self.model.decode(z.squeeze(1)).unsqueeze(1)