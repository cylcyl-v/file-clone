import numpy as np
from functools import partial
# from flash_attn import flash_attn_func
import torch.nn as nn
from einops import rearrange
import torch


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_3d(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = tuple(list(mrope_section) * 2)
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        inv_freq = self.get_inv_freq(self.config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = 1
        self.original_inv_freq = self.inv_freq

    def get_inv_freq(self, config):
        base = config.rope_theta
        dim = config.head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
        
        return inv_freq

    @torch.no_grad()
    def forward(self, position_ids, device, dtype):
        if position_ids.ndim==2:  ## for training, we use buckt batchsize, so position_ids is (3, positions)
            position_ids = position_ids.unsqueeze(1)  # shape (3, 1, positions)
        
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(device)
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        with torch.autocast(device_type='cuda', enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=dtype), sin.to(dtype=dtype)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def attn_fn(q, k, v, mode, f, h, w):
    dtype = q.dtype
    q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    attn_core = flash_attn_func #torch.nn.functional.scaled_dot_product_attention
    if mode == 'full':
        attn_output = attn_core(q, k, v)
    elif mode == 'spatial':
        q = rearrange(q, 'b (f h w) x d -> (b f) (h w) x d', f=f, h=h, w=w)
        k = rearrange(k, 'b (f h w) x d -> (b f) (h w) x d', f=f, h=h, w=w)
        v = rearrange(v, 'b (f h w) x d -> (b f) (h w) x d', f=f, h=h, w=w)
        attn_output = attn_core(q, k, v)
        attn_output = rearrange(attn_output, '(b f) (h w) x d -> b (f h w) x d', f=f, h=h, w=w)
    elif mode == 'temporal':
        q = rearrange(q, 'b (f h w) x d -> (b h w) f x d', f=f, h=h, w=w)
        k = rearrange(k, 'b (f h w) x d -> (b h w) f x d', f=f, h=h, w=w)
        v = rearrange(v, 'b (f h w) x d -> (b h w) f x d', f=f, h=h, w=w)
        attn_output = attn_core(q, k, v)
        attn_output = rearrange(attn_output, '(b h w) f x d -> b (f h w) x d', h=h, w=w)
    else:
        raise NotImplementedError
    return attn_output.to(dtype)

class BasicAttention(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8):
        super().__init__()
        self.n_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.wqkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn = attn_fn  
        self.wo = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, rope_position=None, ch_split=None, mode='full', f=None, h=None, w=None):
        # x: [B, N, embed_dim]
        xqkv = self.wqkv(x)
        xqkv = rearrange(xqkv, 'b s (h d) -> b s h d', h=self.n_heads)  # reshape to [B, N, num_heads, head_dim]
        xq, xk, xv = torch.split(xqkv, [self.head_dim]*3, dim=-1)  ## b, s, h, dim
        
        if rope_position is not None:
            cos, sin = rope_position
            xq, xk = apply_rotary_pos_emb_3d(xq, xk, cos, sin, ch_split, unsqueeze_dim=2)
            
        x = self.attn(xq, xk, xv, mode, f, h, w)  # [B, N, num_heads, head_dim]
        x = rearrange(x, 'b s h d -> b s (h d)')  # flatten heads
        x = self.wo(x)
        return x


class BasicTransformer(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = RMSNorm(embed_dim)
        self.attn = BasicAttention(embed_dim, num_heads)

        self.norm2 = RMSNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim)
        )

    def zero_init(self):
        nn.init.zeros_(self.norm1.weight)
        nn.init.zeros_(self.norm2.weight)
        nn.init.zeros_(self.attn.wo.weight)
        nn.init.zeros_(self.mlp[2].weight)
        if self.attn.wo.bias is not None:
            nn.init.zeros_(self.attn.wo.bias)
        if self.mlp[2].bias is not None:
            nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x, rope_position=None, ch_split=None, mode='full', f=None, h=None, w=None):
        x = x + self.attn(self.norm1(x), rope_position, ch_split, mode=mode, f=f, h=h, w=w)
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, use_linear, in_ch=3, embed_dim=768, patch_size=2):
        super().__init__()
        self.use_linear = use_linear
        self.patch_size = patch_size if not use_linear else 1
        if use_linear:
            self.norm = nn.LayerNorm(in_ch)
            self.proj = nn.Linear(in_ch, embed_dim)
        else:
            self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.norm = nn.LayerNorm(in_ch)

    def forward(self, x):
        b, c, f, h, w = x.shape
        if not self.use_linear:
            x = self.norm(rearrange(x, 'b c f h w -> b (f h w) c'))
            x = rearrange(x, 'b (f h w) c -> (b f) c h w', f=f, h=h, w=w)
            x = self.proj(x) 
            x = rearrange(x, '(b f) c h w -> b (f h w) c', f=f)  
        else:
            x = rearrange(x, 'b c f h w -> b (f h w) c')
            x = self.norm(x)
            x = self.proj(x)
        return x


class ViTEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_ch = config.in_ch
        num_heads = config.num_heads
        embed_dim = config.head_dim * num_heads
        num_layers = config.num_layers
        projector_dim = config.projector_dim
        self.drop_rate = config.drop_rate
        self.has_cls_token = config.cls_token
        self.cls_token_len = config.cls_token_len
        self.enable_rope = config.enable_rope
        self.enable_spatial_temporal = config.enable_spatial_temporal
        self.use_linear_patch_embed = config.use_linear_patch_embed

        self.patch_embed = PatchEmbed(self.use_linear_patch_embed, in_ch, embed_dim, config.patch_size)
        
        if self.enable_rope:
            self.rope_embdedding = MRotaryEmbedding(config)
            self.channel_split = config.channel_split
            self.mesh_cache = {}
        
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

    def get_mesh_3d(self, rope_positions, device):
        f, h, w = rope_positions[:3]
        
        if f"{f}-{h}-{w}" not in self.mesh_cache:
            x = torch.arange(f, device=device)
            y = torch.arange(h, device=device)
            z = torch.arange(w, device=device)
                        
            positions = torch.cartesian_prod(x, y, z).to(torch.long)
                                    
            self.mesh_cache[f"{f}-{h}-{w}"] = positions.view(f*h*w, 3).transpose(0,1)  # (3, N)
        return self.mesh_cache[f"{f}-{h}-{w}"]

    def forward(self, x):
        b, c, f, h, w = x.shape
        x = self.patch_embed(x)  # [B, N, D]
        h = h // self.patch_embed.patch_size
        w = w // self.patch_embed.patch_size
        
        if self.has_cls_token:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)  # [B, 1, D]
            x = torch.cat((cls_tokens, x), dim=1)  # [B, N+1, D]
        
        if self.enable_rope:
            rope_positions = [f, h, w]
            mesh_grid = self.get_mesh_3d(rope_positions, x.device)
            position_embedding = self.rope_embdedding(mesh_grid, device=x.device, dtype=x.dtype)  # (cos, sin), each [3, N, D]
        else:
            assert False, "Please enable RoPE for 3D ViT."
        
        if self.drop_rate > 0 and self.training:
            x = self.random_token_drop(x, drop_rate=self.drop_rate, keep_cls=self.has_cls_token)  # [B, N+1', D]
        
        for depth, layer in enumerate(self.encoder_layers):
            if depth % 2 == 0 and self.enable_spatial_temporal:
                mode = 'spatial'
            elif depth % 2 == 1 and self.enable_spatial_temporal:
                mode = 'temporal'
            else:   
                mode = 'full'
            x = layer(x, position_embedding, self.channel_split, mode=mode, f=f, h=h, w=w)  # [B, N+1, D]

        return x


class PureViT(ViTEncoder):
    def __init__(self, params, temperature: float = 10.0, bias: float = -10.0):
        super().__init__(params.vit)
        self.params = params
        self.vit_encoder = ViTEncoder(config=params.vit)
        self.logit_scale = nn.Parameter(torch.tensor(temperature))
        self.logit_bias = nn.Parameter(torch.tensor(bias))
            
        kernel_size = [params.spatial_patch_size, params.spatial_patch_size]
        self.patch_embed = nn.Conv2d(3, params.vit.head_dim * params.vit.num_heads, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, mp4, **kwargs):
        f = mp4.shape[-3]
        x = self.patch_embed(rearrange(mp4, 'b c f h w -> (b f) c h w'))
        b, c, h, w = x.shape
        x = rearrange(x, '(b f) c h w -> b (f h w) c', f=f)
        
        if self.has_cls_token:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)  # [B, 1, D]
            x = torch.cat((cls_tokens, x), dim=1)  # [B, N+1, D]
        
        if self.enable_rope:
            rope_positions = [f, h, w]
            mesh_grid = self.get_mesh_3d(rope_positions, x.device)
            position_embedding = self.rope_embdedding(mesh_grid, device=x.device, dtype=x.dtype)  # (cos, sin), each [3, N, D]
        else:
            assert False, "Please enable RoPE for 3D ViT."
        
        if self.drop_rate > 0 and self.training:
            x = self.random_token_drop(x, drop_rate=self.drop_rate, keep_cls=self.has_cls_token)  # [B, N+1', D]
        
        for depth, layer in enumerate(self.encoder_layers):
            if depth % 2 == 0 and self.enable_spatial_temporal:
                mode = 'spatial'
            elif depth % 2 == 1 and self.enable_spatial_temporal:
                mode = 'temporal'
            else:   
                mode = 'full'
            x = layer(x, position_embedding, self.channel_split, mode=mode, f=f, h=h, w=w)  # [B, N+1, D]

        if self.has_cls_token:
            semantic_latents = self.projector(x[:, :self.cls_token_len]).squeeze(1)  # [B, D]
            vit_latents = x[:, self.cls_token_len:]
        else:
            semantic_latents = self.projector(x.mean(dim=-2))
            vit_latents = x

        return {
            "semantic_latents": semantic_latents,
            "vit_latents": vit_latents,
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias
        }