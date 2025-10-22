# Copyright 2025 StepFun Inc. All Rights Reserved.
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# ==============================================================================
import torch
import torch.nn as nn
from typing import Optional
from einops import rearrange, repeat
from .rope import RoPE3D
from .attentions import Attention
from .normalization import RMSNorm


class SelfAttention(Attention):
    def __init__(self, head_dim, q_head, kv_head, bias=False, with_rope=True, rope_ch_split=(32,32,32,32), with_qk_norm=True, attn_type='block'):
        super().__init__()
        self.head_dim = head_dim
        self.q_head = q_head
        self.kv_head = kv_head
        self.hidden_dim = head_dim * q_head
        self.kv_hidden_dim = head_dim * kv_head
        
        self.wq = nn.Linear(self.hidden_dim, self.hidden_dim, bias=bias)
        self.wkv = nn.Linear(self.hidden_dim, self.kv_hidden_dim*2, bias=bias)
        self.wo = nn.Linear(self.hidden_dim, self.hidden_dim, bias=bias)
        
        self.with_rope = with_rope
        self.with_qk_norm = with_qk_norm
        if self.with_qk_norm:
            self.q_norm = RMSNorm(head_dim, elementwise_affine=True)
            self.k_norm = RMSNorm(head_dim, elementwise_affine=True)
        
        if self.with_rope:
            self.rope_3d = RoPE3D(freq=1e4, F0=1.0, scaling_factor=1.0)
            self.rope_ch_split = rope_ch_split
        
        self.core_attention = self.attn_processor(attn_type=attn_type)
        self.parallel = 'parallel' in attn_type
        
    def apply_rope3d(self, x, fhw_positions, rope_ch_split, parallel=False):
        x = self.rope_3d(x, fhw_positions, rope_ch_split, parallel)
        return x
        
    def forward(
        self, 
        x,
        cu_seqlens=None,
        max_seqlen=None,
        rope_positions=None,
        attn_mask=None
    ):
        xq = self.wq(x) 
        xkv = self.wkv(x)
        xq = rearrange(xq, 'b s (h d) -> b s h d', h=self.q_head, d=self.head_dim)
        xkv = rearrange(xkv, 'b s (h d) -> b s h d', h=self.kv_head*2, d=self.head_dim)
        xk, xv = xkv.split(self.kv_head, dim=-2)  ## b, s, h, dim

        if self.with_qk_norm:
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)
    
        if self.with_rope:
            xq = self.apply_rope3d(xq, rope_positions, self.rope_ch_split, parallel=self.parallel)
            xk = self.apply_rope3d(xk, rope_positions, self.rope_ch_split, parallel=self.parallel)

        
        output = self.core_attention(
                    xq,
                    xk,
                    xv,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attn_mask=attn_mask
                )
        output = rearrange(output, 'b s h d -> b s (h d)')
        output = self.wo(output)
        
        return output
    
    
class MotAttention(SelfAttention):
    def __init__(self, head_dim, q_head, kv_head, bias=False, with_rope=True, rope_ch_split=(32, 32, 32, 32), with_qk_norm=True, attn_type='block', with_zero_initial=False):
        super().__init__(head_dim, q_head, kv_head, bias, with_rope, rope_ch_split, with_qk_norm, attn_type)
        self.text_kv = nn.Linear(self.hidden_dim, self.kv_hidden_dim*2, bias=bias)
        
        self.with_zero_initial = with_zero_initial
        if self.with_zero_initial:
            self.w_absorb_k = nn.Linear(self.kv_hidden_dim, self.kv_hidden_dim, bias=bias)
            self.w_absorb_v = nn.Linear(self.kv_hidden_dim, self.kv_hidden_dim, bias=bias)
            self.w_absorb_v.weight.data.zero_()
            if self.w_absorb_v.bias is not None:
                self.w_absorb_v.bias.data.zero_()
        
    def forward(
        self, 
        x,
        txt,
        cu_seqlens=None,
        max_seqlen=None,
        rope_positions=None,
        attn_mask=None
    ):
        xq = self.wq(x) 
        xkv = self.wkv(x)
        xq = rearrange(xq, 'b s (h d) -> b s h d', h=self.q_head, d=self.head_dim)
        xkv = rearrange(xkv, 'b s (h d) -> b s h d', h=self.kv_head*2, d=self.head_dim)
        xk, xv = xkv.split(self.kv_head, dim=-2)  ## b, s, h, dim

        txt_kv = self.text_kv(txt)
        txt_kv = rearrange(txt_kv, 'b s (h d) -> b s h d', h=self.kv_head*2, d=self.head_dim)
        txt_k, txt_v = txt_kv.split(self.kv_head, dim=-2)  ## b, s, h, dim

        if self.with_qk_norm:
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)
            txt_k = self.k_norm(txt_k)

        frame, height, width = rope_positions
        if self.with_rope:
            xq = self.apply_rope3d(xq, rope_positions, self.rope_ch_split, parallel=self.parallel)
            xk = self.apply_rope3d(xk, rope_positions, self.rope_ch_split, parallel=self.parallel)

        xk = torch.cat((xk, txt_k), dim=1)
        xv = torch.cat((xv, txt_v), dim=1)

        ## for video: doing spatial attention
        # xq, xk, xv = map(lambda x: rearrange(x, 'b (f s) h d -> (b f) s h d', f=frame), (xq, xk, xv))
        # txt_k = repeat(txt_k, 'b n h d -> (b f) n h d', f=frame)
        # txt_v = repeat(txt_v, 'b n h d -> (b f) n h d', f=frame)
        
        # attn_mask = repeat(attn_mask, 'b s n -> (b f) s n', f=frame) if attn_mask is not None else None
        absorb = self.core_attention(
                    xq[:, :height*width], # xq
                    xk,
                    xv,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attn_mask=attn_mask
                )
        if self.with_zero_initial:
            if frame > 1:
                absorb = rearrange(absorb, 'b s h d -> b s (h d)')
                abs_k = self.w_absorb_k(absorb)
                abs_v = self.w_absorb_v(absorb)
                abs_k, abs_v = map(lambda x: rearrange(x, 'b s (h d) -> b s h d', h=self.n_heads), (abs_k, abs_v))
                output = self.core_attention(
                        xq, # xq
                        self.apply_rope3d(abs_k, (1, height, width), self.rope_ch_split, parallel=self.parallel),
                        abs_v,
                    )
            else:
                output = absorb
        else:
            if frame > 1:
                desorb = self.core_attention(
                        xq[:, height*width:frame*height*width], # xq
                        xk[:, :height*width], #self.apply_rope3d(absorb, (1, height, width), self.rope_ch_split, parallel=self.parallel),
                        absorb,
                    )
                output = torch.cat([absorb, desorb], dim=1)  # concat the context tokens
            else:
                output = absorb
            
        output = rearrange(output, 'b s h d -> b s (h d)')
        output = self.wo(output)
        
        # output = rearrange(output, '(b f) s d -> b (f s) d', f=frame)
        return output
        
        
class TemporalAttention(Attention):
    def __init__(
        self,
        hidden_dim: int,
        head_dim: int,
        attn_bias: bool = False,
        with_rope: bool = True,
        with_qk_norm: bool = True,
        attention_type: str = 'block',
    ):
        super().__init__()
        self.head_dim = head_dim
        self.n_heads = hidden_dim // head_dim
        
        self.wqkv = nn.Linear(hidden_dim, hidden_dim*3, bias=attn_bias)
        self.wo = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)
        
        self.with_qk_norm = with_qk_norm
        if self.with_qk_norm:
            self.q_norm = RMSNorm(head_dim, elementwise_affine=True)
            self.k_norm = RMSNorm(head_dim, elementwise_affine=True)
        
        self.core_attention = self.attn_processor(attn_type=attention_type)
        
        self.zero_initialization()
        
    def zero_initialization(self):
        """Initialize the queries to zero."""
        self.wo.weight.data.zero_()
        if self.wo.bias is not None:
            self.wo.bias.data.zero_()
        
        
    def forward(
        self,
        q: torch.Tensor,
        F: int, # frame num
        S: int, # spatial num
    ) -> torch.Tensor:
        B, _, D = q.shape

        xqkv = self.wqkv(q)
        xqkv = xqkv.view(*xqkv.shape[:-1], self.n_heads, 3*self.head_dim)

        xq, xk, xv = torch.split(xqkv, [self.head_dim]*3, dim=-1)  
    
        output = self.core_attention(
                    rearrange(xq, 'b (f s) h d -> (b s) f h d', f=F, s=S),
                    rearrange(xk, 'b (f s) h d -> (b s) f h d', f=F, s=S),
                    rearrange(xv, 'b (f s) h d -> (b s) f h d', f=F, s=S),
                )

        output = rearrange(output, '(b s) f h d -> b (f s) (h d)', s=S)
        output = self.wo(output)
        return output
    
    
        
class Qwen3MoeMLP(nn.Module):
    def __init__(self, config, intermediate_dim=None):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.intermediate_dim = intermediate_dim if intermediate_dim is not None else config.intermediate_dim
        self.gate_proj = nn.Linear(self.hidden_dim, self.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(self.hidden_dim, self.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(self.intermediate_dim, self.hidden_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj
        
        
class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        # gating
        self.gate = nn.Linear(config.hidden_dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [Qwen3MoeMLP(config, intermediate_dim=config.moe_intermediate_dim) for _ in range(self.num_experts)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """ """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (batch * sequence_length, n_experts)
        router_logits = self.gate(hidden_states)

        routing_weights = torch.nn.functional.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:  # only diff with mixtral sparse moe block!
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        # Loop over all available experts in the model and perform the computation on each expert
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits
    

class GELU(nn.Module):
    r"""
    GELU activation function with tanh approximation support with `approximate="tanh"`.

    Parameters:
        dim_in (`int`): The number of channels in the input.
        dim_out (`int`): The number of channels in the output.
        approximate (`str`, *optional*, defaults to `"none"`): If `"tanh"`, use tanh approximation.
        bias (`bool`, defaults to True): Whether to use a bias in the linear layer.
    """

    def __init__(self, dim_in: int, dim_out: int, approximate: str = "none", bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=bias)
        self.approximate = approximate

    def gelu(self, gate: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(gate, approximate=self.approximate)

    def forward(self, hidden_states):
        hidden_states = self.proj(hidden_states)
        hidden_states = self.gelu(hidden_states)
        return hidden_states
    
    
class PatchEmbed(nn.Module):
    """2D Image to Patch Embedding"""

    def __init__(
        self,
        patch_size=64,
        in_channels=3,
        embed_dim=768,
        layer_norm=False,
        flatten=True,
        bias=True,
    ):
        super().__init__()

        self.flatten = flatten
        self.layer_norm = layer_norm

        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=(patch_size, patch_size), stride=patch_size, bias=bias
        )

    def forward(self, latent):
        latent = self.proj(latent).to(latent.dtype)   
        if self.flatten:
            latent = latent.flatten(2).transpose(1, 2)  # BFCHW -> BFNC
        if self.layer_norm:
            latent = self.norm(latent)

        return latent
    

class FeedForward(nn.Module):
    def __init__(
        self, 
        dim: int,
        inner_dim: Optional[int] = None,
        dim_out: Optional[int] = None,
        mult: int = 4,
        bias: bool = False,
    ):
        super().__init__()
        inner_dim = dim*mult if inner_dim is None else inner_dim
        dim_out = dim if dim_out is None else dim_out
        self.net = nn.ModuleList([
            GELU(dim, inner_dim, approximate="tanh", bias=bias),
            nn.Identity(),
            nn.Linear(inner_dim, dim_out, bias=bias)
        ])
        
        
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states
    

def modulate(x, scale, shift):
    x = x * (1 + scale) + shift
    return x

def gate(x, gate):
    x = gate * x
    return x

 
    
class RotationBlock(nn.Module): 
    def __init__(self,):
        super().__init__()
        
    def modulate(self, q, t, f_context=0):
        if t is None:
            return q
        
        if f_context == 0:  ## for image
            scale_shift_q = self.rotate_complex_vector(q, t)
        else:
            q_, q_context = q[:,:-f_context], q[:, -f_context:]
            scale_shift_q = torch.cat([self.modulate(q_, t), q_context], dim=1)

        return scale_shift_q

    @staticmethod
    def expand_t_like_x(t, x):
        """Function to reshape time t to broadcastable dimension of x
        Args:
        t: [batch_dim,], time vector
        x: [batch_dim,...], data point
        """
        dims = [1] * (len(x.size()) - 1)
        t = t.view(t.size(0), *dims)
        return t
    
    def rotate_complex_vector(self, x, t, circle=torch.pi/2):
        """
        对输入的复数向量进行旋转变换。
        Args:
            x (Tensor): 形状为(..., 2)的张量，最后一维为实部和虚部分量。
            t (Tensor): [0, 1]
        Returns:
            Tensor: 旋转后的复数向量，形状与x相同。
        """
        cos_theta = torch.cos((1-t)*circle)
        sin_theta = torch.sin((1-t)*circle)
        # 分解实部和虚部
        x = torch.chunk(x, 2, dim=-1)
        real = x[0]
        imag = x[1]
        # 应用旋转矩阵
        cos_theta = self.expand_t_like_x(cos_theta, real)
        sin_theta = self.expand_t_like_x(sin_theta, real)

        new_real = real * cos_theta - imag * sin_theta
        new_imag = real * sin_theta + imag * cos_theta
        return torch.cat([new_real, new_imag], dim=-1)


class CrossDitBlock(RotationBlock):
    r"""
        A DiT block with text embedding by cross attention.
    """

    def __init__(
        self,
        dim: int,
        attention_head_dim: int,
        norm_eps: float = 1e-6,
        ff_inner_dim: Optional[int] = None,
        attn_bias: bool = False,
        ff_bias: bool = False,
        rope_ch_split=(32,32,32,32),
        attention_type: str = 'block',
        abosorb_token_num: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.attention_head_dim = attention_head_dim
        self.abosorb_token_num = abosorb_token_num
        
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.attn1 = SelfAttention(dim, attention_head_dim, bias=attn_bias, with_rope=True, rope_ch_split=rope_ch_split, with_qk_norm=True, attn_type='flash')
        self.attn2 = CrossAttention(dim, attention_head_dim, bias=attn_bias, with_qk_norm=True, attn_type='flash')
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ff = FeedForward(dim=dim, inner_dim=ff_inner_dim, dim_out=dim, bias=ff_bias)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor = None,
        attn_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] =  None,
        rope_positions: list = None, 
    ) -> torch.Tensor:
        
        frame, height, width = rope_positions

        q = q + self.attn1(self.modulate(self.norm1(q), timestep, 0), rope_positions=rope_positions)
        q = q + self.attn2(q, kv)
        q = q + self.ff(self.modulate(self.norm2(q), timestep, 0))

        return q


class MotDitBlock(RotationBlock):
    r"""
        A DiT block with text embedding by cross attention.
    """

    def __init__(
        self,
        head_dim: int,
        q_head: int,
        kv_head: int,
        norm_eps: float = 1e-6,
        ff_inner_dim: Optional[int] = None,
        attn_bias: bool = False,
        ff_bias: bool = False,
        rope_ch_split=(32,32,32,32),
        attention_type: str = 'block',
        with_zero_initial: bool = False,
    ):
        super().__init__()
        hidden_dim = head_dim * q_head
        self.head_dim = head_dim
        
        self.norm1 = RMSNorm(hidden_dim, eps=norm_eps, elementwise_affine=True)
        self.attn1 = MotAttention(head_dim, q_head=q_head, kv_head=kv_head, bias=attn_bias, with_rope=True, rope_ch_split=rope_ch_split, with_qk_norm=True, attn_type=attention_type, with_zero_initial=with_zero_initial)

        self.norm2 = RMSNorm(hidden_dim, eps=norm_eps, elementwise_affine=True)
        self.ff = FeedForward(dim=hidden_dim, inner_dim=ff_inner_dim, dim_out=hidden_dim, bias=ff_bias)

    def repeat_frame(self, x, frame):
        """Repeat the input tensor along the batch dimension for each frame."""
        repeat_dim = [frame, *([1] * (len(x.shape) - 1))]
        return x.repeat(*repeat_dim)
    
    
    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor = None,
        attn_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] =  None,
        rope_positions: list = None, 
    ) -> torch.Tensor:
        
        q = q + self.attn1(self.modulate(self.norm1(q), timestep, 0), kv, attn_mask=attn_mask, rope_positions=rope_positions)
        
        q = q + self.ff(self.modulate(self.norm2(q), timestep, 0))

        return q


class MoeMotBlock(RotationBlock):
    def __init__(
        self,
        config
    ):
        super().__init__()
        hidden_dim = config.head_dim * config.q_head
        config.hidden_dim = hidden_dim
        
        self.norm1 = RMSNorm(config.hidden_dim, eps=config.norm_eps, elementwise_affine=config.norm_elementwise_affine)
        self.attn1 = MotAttention(config.head_dim, q_head=config.q_head, kv_head=config.kv_head, bias=config.attn_bias, with_rope=True, rope_ch_split=config.rope_ch_split, with_qk_norm=True, attn_type=config.attention_type, with_zero_initial=False)

        self.norm2 = RMSNorm(config.hidden_dim, eps=config.norm_eps, elementwise_affine=config.norm_elementwise_affine)
        self.ff = Qwen3MoeSparseMoeBlock(config)
    
    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor = None,
        attn_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] =  None,
        rope_positions: list = None, 
    ) -> torch.Tensor:
        
        q = q + self.attn1(self.modulate(self.norm1(q), timestep, 0), kv, attn_mask=attn_mask, rope_positions=rope_positions)
        
        hidden_states, router_logits = self.ff(self.modulate(self.norm2(q), timestep, 0))
        q = q + hidden_states

        return q