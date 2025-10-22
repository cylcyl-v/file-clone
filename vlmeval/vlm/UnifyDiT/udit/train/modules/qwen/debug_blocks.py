import torch
import torch.nn as nn
from typing import Callable, Optional, Union
from .cache_utils import Cache
from ..dit.attentions import Attention
from .....udit.train.modules.qwen.configuration_qwen3 import Qwen3Config


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb_3d(q, k, cos, sin, mrope_section, unsqueeze_dim=2):
    
    if cos.ndim == 4:
        mrope_section = tuple(list(mrope_section) * 2)
        cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
            unsqueeze_dim
        )
        sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
            unsqueeze_dim
        )
    else:
        cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class MRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Qwen3Config):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.rope_channel_split = [dim*2 for dim in config.rope_channel_split]

        self.config = config
        mm_rope_theta = getattr(config, "rope_mm_theta", config.rope_theta)
        inv_freq, mm_inv_freq = self.get_inv_freq(config.rope_theta, mm_rope_theta, self.config.head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("mm_inv_freq", mm_inv_freq, persistent=False)
        self.attention_scaling = 1
        self.original_inv_freq = self.inv_freq
        

    def get_inv_freq(self, base, mm_base, dim):
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
        mm_inv_freq = torch.cat([1.0 / (mm_base ** (torch.arange(0, sub_dim, 2, dtype=torch.int64).to(dtype=torch.float) / sub_dim)) for sub_dim in self.rope_channel_split])
        return inv_freq, mm_inv_freq

    @torch.no_grad()
    # @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, position_ids, device, dtype, data_proto=None):
        txt_inv_freq = self.inv_freq[None, :, None].float().expand(3, -1, 1).to(device) # (3, dim, 1)
        mm_inv_freq = self.mm_inv_freq[None, :, None].float().expand(3, -1, 1).to(device) # (3, dim, 1)

        if len(data_proto.txt_token_idx) > 0:
            txt_position_ids = position_ids[:,data_proto.txt_token_idx].float().unsqueeze(1)  # (3, 1, positions)
            
        if len(data_proto.vae_token_idx)>0:
            vae_position_ids = position_ids[:,data_proto.vae_token_idx].float().unsqueeze(1)  # (3, 1, positions)
        
        if len(data_proto.vit_token_idx)>0:
            vit_position_ids = position_ids[:,data_proto.vit_token_idx].float().unsqueeze(1)  # (3, 1, positions)
                
        
        new_freqs = txt_inv_freq.new_zeros((*position_ids.shape, self.config.head_dim//2))
        device_type = device.type
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            if len(data_proto.txt_token_idx) > 0:
                new_freqs[:, data_proto.txt_token_idx] = (txt_inv_freq @ txt_position_ids).transpose(-2, -1)
            if len(data_proto.vae_token_idx)>0:
                new_freqs[:, data_proto.vae_token_idx] = (mm_inv_freq @ vae_position_ids).transpose(-2, -1)
            if len(data_proto.vit_token_idx)>0:
                new_freqs[:, data_proto.vit_token_idx] = (mm_inv_freq @ vit_position_ids).transpose(-2, -1)
            emb = torch.cat((new_freqs, new_freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos, sin
    
    
class RotaryInterleaveEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Qwen3Config):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", "default")
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        inv_freq = self.get_inv_freq(self.config.rope_theta, self.config.head_dim)
        self.attention_scaling = 1
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def get_inv_freq(self, base, dim):
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
        return inv_freq

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THTHWHTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(self, position_ids, device, dtype, data_proto=None):
        txt_inv_freq = self.inv_freq[None, :, None].float().expand(3, -1, 1).to(device) # (3, dim, 1)

        if len(data_proto.txt_token_idx) > 0:
            txt_position_ids = position_ids[:,data_proto.txt_token_idx].float().unsqueeze(1)  # (3, 1, positions)
            
        if len(data_proto.vae_token_idx)>0:
            vae_position_ids = position_ids[:,data_proto.vae_token_idx].float().unsqueeze(1)  # (3, 1, positions)
        
        if len(data_proto.vit_token_idx)>0:
            vit_position_ids = position_ids[:,data_proto.vit_token_idx].float().unsqueeze(1)  # (3, 1, positions)
                
        
        new_freqs = txt_inv_freq.new_zeros((*position_ids.shape, self.config.head_dim//2))
        device_type = device.type
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            if len(data_proto.txt_token_idx) > 0:
                new_freqs[:, data_proto.txt_token_idx] = (txt_inv_freq @ txt_position_ids).transpose(-2, -1)
            if len(data_proto.vae_token_idx)>0:
                new_freqs[:, data_proto.vae_token_idx] = (txt_inv_freq @ vae_position_ids).transpose(-2, -1)
            if len(data_proto.vit_token_idx)>0:
                new_freqs[:, data_proto.vit_token_idx] = (txt_inv_freq @ vit_position_ids).transpose(-2, -1)
            new_freqs = self.apply_interleaved_mrope(new_freqs, self.config.rope_channel_split)
            emb = torch.cat((new_freqs, new_freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos, sin
    

class RoPE3D(nn.Module):
    def __init__(self, freq=1e4, F0=1.0, scaling_factor=1.0):
        self.base = freq
        self.F0 = F0
        self.scaling_factor = scaling_factor
        self.cache = {}
        super().__init__()
        
    def get_cos_sin(self, D, seq_len, device, dtype):
        inv_freq = 1.0 / (self.base ** (torch.arange(0, D, 2).float().to(device) / D))
        t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, inv_freq).to(dtype)
        freqs = torch.cat((freqs, freqs), dim=-1)
        cos = freqs.cos()  # (Seq, Dim)
        sin = freqs.sin()
        return cos, sin
    
    @staticmethod
    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    
    def apply_rope1d(self, tokens, pos1d, cos, sin):
        assert pos1d.ndim == 2
        cos = torch.nn.functional.embedding(pos1d, cos)[:, :, None, :]
        sin = torch.nn.functional.embedding(pos1d, sin)[:, :, None, :]
        return (tokens * cos) + (self.rotate_half(tokens) * sin)

    def __call__(self, tokens, rope_positions, ch_split):
        if sum(ch_split) < tokens.size(-1):
            ch_split.append(tokens.size(-1)-sum(ch_split))

        out = []
        for i, (D, x) in enumerate(zip(ch_split, torch.split(tokens, tuple(ch_split), dim=-1))):
            cos, sin = self.get_cos_sin(D, rope_positions[i].max()+1, tokens.device, tokens.dtype)

            x = self.apply_rope1d(x, rope_positions[i], cos, sin)
            out.append(x)
            
        tokens = torch.cat(out, dim=-1)
        return tokens
    

    


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, element_affine=True):
        """
        Qwen3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        if element_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size))
        else:
            self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class Qwen3Attention(Attention):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx: int, enable_gen=True):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.num_q_head = config.num_attention_heads
        self.num_kv_head = config.num_key_value_heads
        self.enable_gen = enable_gen

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape

        if self.enable_gen:
            self.q_gen_proj = nn.Linear(
                config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
            )
            self.k_gen_proj = nn.Linear(
                config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
            )  
            self.v_gen_proj = nn.Linear(
                config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
            )
            self.q_gen_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
            self.k_gen_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape

            self.o_gen_proj = nn.Linear(
                config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
            )

        self.attention_interface = self.attn_processor(attn_type=config.attention_type)
        
        self.freeze_gen = config.freeze_gen if hasattr(config, "freeze_gen") else False
        self.freeze_llm = config.freeze_llm if hasattr(config, "freeze_llm") else False
        self.freeze_vit = config.freeze_vit if hasattr(config, "freeze_vit") else False
        
        self.with_gate_attn = getattr(config, 'with_gate_attn', False)
        if self.with_gate_attn:
            self.gate_q = nn.Linear(
                    config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
                )
            self.gate_q.weight.data.zero_()
        
    def linear_qkv(self, hidden_states, q_proj, k_proj, v_proj, q_norm, k_norm, dtype):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = q_norm(q_proj(hidden_states).view(hidden_shape))
        key_states = k_norm(k_proj(hidden_states).view(hidden_shape))
        value_states = v_proj(hidden_states).view(hidden_shape)
        return query_states.to(dtype), key_states.to(dtype), value_states.to(dtype)

    def gate_fn(self, inputs, hidden_states, gate_proj):
        outputs = inputs * (torch.nn.functional.sigmoid(gate_proj(hidden_states))* 2)
        return outputs

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        data_proto=None,
        past_key_value: Optional[Cache] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:        
        bsz = hidden_states.shape[0]
        packed_query_states = hidden_states.new_zeros(size=(*hidden_states.shape[:-1], self.num_q_head, self.head_dim))
        packed_key_states = hidden_states.new_zeros(size=(*hidden_states.shape[:-1], self.num_kv_head, self.head_dim))
        packed_value_states = hidden_states.new_zeros(size=(*hidden_states.shape[:-1], self.num_kv_head, self.head_dim))

        if data_proto.txt_token_idx is not None and len(data_proto.txt_token_idx) > 0:
            packed_query_states[data_proto.txt_token_idx], packed_key_states[data_proto.txt_token_idx], packed_value_states[data_proto.txt_token_idx] = self.linear_qkv(
                hidden_states[data_proto.txt_token_idx], self.q_proj, self.k_proj, self.v_proj, self.q_norm, self.k_norm, dtype=hidden_states.dtype
            )
        
        if data_proto.vit_token_idx is not None and len(data_proto.vit_token_idx) > 0:
            packed_query_states[data_proto.vit_token_idx], packed_key_states[data_proto.vit_token_idx], packed_value_states[data_proto.vit_token_idx] = self.linear_qkv(
                hidden_states[data_proto.vit_token_idx], self.q_gen_proj, self.k_gen_proj, self.v_gen_proj, self.q_gen_norm, self.k_gen_norm, dtype=hidden_states.dtype
            )
            
        if data_proto.vae_token_idx is not None and len(data_proto.vae_token_idx) > 0 and self.enable_gen:
            packed_query_states[data_proto.vae_token_idx], packed_key_states[data_proto.vae_token_idx], packed_value_states[data_proto.vae_token_idx] = self.linear_qkv(
                hidden_states[data_proto.vae_token_idx], self.q_gen_proj, self.k_gen_proj, self.v_gen_proj, self.q_gen_norm, self.k_gen_norm, dtype=hidden_states.dtype
            )
            
        cos, sin = position_embeddings
        packed_query_states, packed_key_states = apply_rotary_pos_emb_3d(packed_query_states, packed_key_states, cos, sin, self.config.rope_channel_split, unsqueeze_dim=2)
        
        if self.freeze_gen and len(data_proto.vae_token_idx) > 0:
            packed_query_states[data_proto.vae_token_idx] = packed_query_states[data_proto.vae_token_idx].detach()
            packed_key_states[data_proto.vae_token_idx] = packed_key_states[data_proto.vae_token_idx].detach()
            packed_value_states[data_proto.vae_token_idx] = packed_value_states[data_proto.vae_token_idx].detach()
            
        if self.freeze_llm and len(data_proto.txt_token_idx) > 0:
            packed_query_states[data_proto.txt_token_idx] = packed_query_states[data_proto.txt_token_idx].detach()
            packed_key_states[data_proto.txt_token_idx] = packed_key_states[data_proto.txt_token_idx].detach()
            packed_value_states[data_proto.txt_token_idx] = packed_value_states[data_proto.txt_token_idx].detach()
        
        if self.freeze_vit and len(data_proto.vit_token_idx) > 0:
            packed_query_states[data_proto.vit_token_idx] = packed_query_states[data_proto.vit_token_idx].detach()
            packed_key_states[data_proto.vit_token_idx] = packed_key_states[data_proto.vit_token_idx].detach()
            packed_value_states[data_proto.vit_token_idx] = packed_value_states[data_proto.vit_token_idx].detach()
        
        packed_query_states, packed_key_states, packed_value_states = map(lambda x: x.transpose(1,2), (packed_query_states, packed_key_states, packed_value_states))  # (b, s, h, d) -> (b, h, s, d)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            packed_key_states, packed_value_states = past_key_value.update(packed_key_states, packed_value_states, data_proto, self.layer_idx)

        attn_output = self.attention_interface(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
            causal=False, #prefill stage, we use attention_mask to make attn causal.
            dropout=0.0 if not self.training else self.attention_dropout,
        )
        
        attn_output = attn_output.transpose(1, 2)  
        attn_output = attn_output.reshape(*hidden_states.shape[:-1], -1).contiguous()
        
        if self.with_gate_attn:
            attn_output = self.gate_fn(attn_output, hidden_states, self.gate_q)
        
        output = attn_output.new_zeros(size=hidden_states.size())
        if data_proto.txt_token_idx is not None and len(data_proto.txt_token_idx) > 0:
            output[data_proto.txt_token_idx] = self.o_proj(attn_output[data_proto.txt_token_idx]).to(attn_output.dtype)

        if data_proto.vit_token_idx is not None and len(data_proto.vit_token_idx) > 0:
            output[data_proto.vit_token_idx] = self.o_gen_proj(attn_output[data_proto.vit_token_idx]).to(attn_output.dtype)

        if data_proto.vae_token_idx is not None and len(data_proto.vae_token_idx) > 0 and self.enable_gen:
            output[data_proto.vae_token_idx] = self.o_gen_proj(attn_output[data_proto.vae_token_idx]).to(attn_output.dtype)

        return output


class RotationBlock(nn.Module): 
    def __init__(self,):
        super().__init__()
        
    def modulate(self, q, t):
        if t is None:
            return q
        
        scale_shift_q = self.rotate_complex_vector(q, t)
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
    

class FeedForward(nn.Module):
    def __init__(
        self, 
        config,
    ):
        super().__init__()
        dim = config.hidden_size
        inner_dim = config.intermediate_size
        self.net = nn.ModuleList([
            GELU(dim, inner_dim, approximate="tanh", bias=False),
            nn.Identity(),
            nn.Linear(inner_dim, dim, bias=False)
        ])
        
        
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states
    


class Qwen3DiTLayer(RotationBlock):
    def __init__(self, config, layer_idx, enable_gen=True):
        super().__init__()
        self.with_t_inject = getattr(config, "with_t_inject", False)
        self.hidden_size = config.hidden_size

        self.enable_gen = enable_gen
        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx, enable_gen=enable_gen)

        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

        self.gen_mlp = Qwen3MLP(config) 
        self.gen_input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps, element_affine=getattr(config, 'element_affine', True))
        self.gen_post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps, element_affine=getattr(config, 'element_affine', True))
        
        self.freeze_gen = config.freeze_gen if hasattr(config, "freeze_gen") else False
        self.freeze_llm = config.freeze_llm if hasattr(config, "freeze_llm") else False
        self.freeze_vit = config.freeze_vit if hasattr(config, "freeze_vit") else False


    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        attention_mask: Optional[torch.Tensor] = None,
        data_proto=None,
        past_key_value: Optional[Cache] = None,
        **kwargs
    ) -> tuple[torch.FloatTensor, Optional[tuple[torch.FloatTensor, torch.FloatTensor]]]:
        bsz, seq_len, dim = hidden_states.size()
        residual = hidden_states
        packed_hidden_states = hidden_states.new_zeros(hidden_states.shape)
        
        txt_idx, vit_idx, vae_idx = data_proto.txt_token_idx, data_proto.vit_token_idx, data_proto.vae_token_idx
        
        if txt_idx is not None and len(txt_idx) > 0:
            packed_hidden_states[txt_idx] = self.input_layernorm(hidden_states[txt_idx])
        
        if vit_idx is not None and len(vit_idx) > 0:
            packed_hidden_states[vit_idx] = self.gen_input_layernorm(hidden_states[vit_idx])
            
        if vae_idx is not None and len(vae_idx) > 0 and self.enable_gen:
            if self.with_t_inject:
                packed_hidden_states[vae_idx] = self.modulate(self.gen_input_layernorm(hidden_states[vae_idx].view(bsz, -1, dim)), data_proto.timestep).view(-1, dim).to(packed_hidden_states.dtype)
            else:
                packed_hidden_states[vae_idx] = self.gen_input_layernorm(hidden_states[vae_idx])
        
        # Self Attention
        packed_hidden_states = self.self_attn(
            hidden_states=packed_hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            data_proto=data_proto,
            past_key_value=past_key_value,
        )
        
        hidden_states = residual + packed_hidden_states

        # Fully Connected
        residual = hidden_states
        
        packed_hidden_states = hidden_states.new_zeros(hidden_states.shape)
        
        if txt_idx is not None and len(txt_idx) > 0:
            packed_hidden_states[txt_idx] = self.mlp(self.post_attention_layernorm(hidden_states[txt_idx])).to(hidden_states.dtype)
        
        if vit_idx is not None and len(vit_idx) > 0:
            packed_hidden_states[vit_idx] = self.gen_mlp(self.gen_post_attention_layernorm(hidden_states[vit_idx])).to(hidden_states.dtype)
        
        if vae_idx is not None and len(vae_idx) > 0:
            if self.enable_gen:
                if self.with_t_inject:
                    packed_hidden_states[vae_idx] = self.gen_mlp(self.modulate(self.gen_post_attention_layernorm(hidden_states[vae_idx].view(bsz, -1, dim)), data_proto.timestep).view(-1, dim)).to(hidden_states.dtype)
                else:
                    packed_hidden_states[vae_idx] = self.gen_mlp(self.gen_post_attention_layernorm(hidden_states[vae_idx])).to(hidden_states.dtype)

        hidden_states = residual + packed_hidden_states

        return hidden_states