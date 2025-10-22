from .modeling_qwen3 import Qwen3PreTrainedModel, Qwen3Config, Qwen3RMSNorm, Qwen3RotaryEmbedding
from typing import Optional, Any
from .cache_utils import Cache
import torch.nn as nn
import torch
from .debug_blocks import Qwen3DiTLayer, MRotaryEmbedding, RotaryInterleaveEmbedding
from .configuration_qwen3 import Qwen3Config
from .generation import QwenMoTGenerationMixin
from dataclasses import dataclass
from einops import rearrange
from .vit_deprecated import Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLPatchMerger
from ..semantic_vae.flux import ViTEncoder
import math
from .....udit.utils import with_empty_init


@dataclass
class BaseModelOutputWithPast(dict):
    past_key_values: Optional[Any] = None
    hidden_states: Optional[Any] = None
    attentions: Optional[Any] = None
    
    def __iter__(self):
        for field in self.__dataclass_fields__:  # 遍历所有字段
            yield getattr(self, field)
    
    def __post_init__(self):
        """在初始化后，将所有字段添加到字典中"""
        for field_name in self.__dataclass_fields__:
            self[field_name] = getattr(self, field_name)
    
    def __setattr__(self, name, value):
        """重载属性赋值，同时更新字典"""
        super().__setattr__(name, value)
        if hasattr(self, '__dataclass_fields__') and name in self.__dataclass_fields__:
            self[name] = value
    
    
@dataclass
class CausalModelOutputWithPast(dict):
    past_key_values: Optional[Any] = None
    hidden_states: Optional[Any] = None
    attentions: Optional[Any] = None
    logits: Optional[Any] = None
    vt: Optional[Any] = None
    
    def __iter__(self):
        for field in self.__dataclass_fields__:  # 遍历所有字段
            yield getattr(self, field)


    def __post_init__(self):
        """在初始化后，将所有字段添加到字典中"""
        for field_name in self.__dataclass_fields__:
            self[field_name] = getattr(self, field_name)
    
    def __setattr__(self, name, value):
        """重载属性赋值，同时更新字典"""
        super().__setattr__(name, value)
        if hasattr(self, '__dataclass_fields__') and name in self.__dataclass_fields__:
            self[name] = value


# --------------------------------------------------------
# TimestepEmbedder
# Reference:
# DiT: https://github.com/facebookresearch/DiT/blob/main/models.py
# --------------------------------------------------------
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t*1000, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


@with_empty_init
class Qwen3MoTModel(Qwen3PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.vae_embed_tokens = nn.Linear(config.in_channels*config.patch_size**2, config.hidden_size, bias=True)
        
        if getattr(config, "timeembed", False):
            self.timestep_embed = TimestepEmbedder(config.hidden_size)
        else:
            self.timestep_embed = None
        
        self.layers = nn.ModuleList()
        for layer_idx in range(config.num_hidden_layers):
            if layer_idx in getattr(config, 'selective_layers', []):
                self.layers.append(Qwen3DiTLayer(config, layer_idx, enable_gen=False))
            else:
                self.layers.append(Qwen3DiTLayer(config, layer_idx, enable_gen=True))
        
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        self.gen_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        if getattr(config, 'with_rope_interleave', False):
            self.rotary_emb = RotaryInterleaveEmbedding(config=config)
        else:
            self.rotary_emb = MRotaryEmbedding(config=config)
    
    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        data_proto = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs
    ):
        txt_embeds = self.embed_tokens(input_ids)
        
        hidden_states = txt_embeds.new_zeros(
            size=(len(data_proto.sample_lens), max(data_proto.sample_lens), self.hidden_size)
        )
        
        if len(data_proto.txt_token_idx) > 0:
            hidden_states[data_proto.txt_token_idx] = txt_embeds

        if len(data_proto.vit_token_idx) > 0:
            vit_embeds = self.vae_embed_tokens(rearrange(data_proto.vit_curr_states, 'b c t (h ph) (w pw) -> b (t h w) (ph pw c)', ph=self.patch_size, pw=self.patch_size))
            hidden_states[data_proto.vit_token_idx] = vit_embeds.reshape(-1, vit_embeds.shape[-1]).to(hidden_states.dtype)

        if len(data_proto.vae_token_idx) > 0:
            vae_embeds = self.vae_embed_tokens(rearrange(data_proto.gen_curr_states, 'b c t (h ph) (w pw) -> b (t h w) (ph pw c)', ph=self.patch_size, pw=self.patch_size))
            if self.timestep_embed is not None:
                vae_embeds = vae_embeds + self.timestep_embed(data_proto.timestep).unsqueeze(1)
            hidden_states[data_proto.vae_token_idx] = vae_embeds.reshape(-1, vae_embeds.shape[-1]).to(hidden_states.dtype)

        position_ids = data_proto.position_ids
        position_embeddings = self.rotary_emb(position_ids, device=txt_embeds.device, dtype=txt_embeds.dtype, data_proto=data_proto)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                data_proto=data_proto,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                position_embeddings=position_embeddings,
            )

        if len(data_proto.txt_token_idx) > 0:
            hidden_states[data_proto.txt_token_idx] = self.norm(hidden_states[data_proto.txt_token_idx]).to(hidden_states.dtype)
        
        if data_proto.gen_curr_states is not None:
            hidden_states[data_proto.vae_token_idx] = self.gen_norm(hidden_states[data_proto.vae_token_idx]).to(hidden_states.dtype)

        if return_dict:
            return BaseModelOutputWithPast(
                past_key_values=past_key_values,
                hidden_states=hidden_states,
                attentions=None
            )
        else:
            return hidden_states


@with_empty_init
class UnifyQwenModel(Qwen3PreTrainedModel, QwenMoTGenerationMixin):
    def __init__(self, config):
        config = Qwen3Config(**config)
        super().__init__(config)
        self.model = Qwen3MoTModel(config)
        
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.vae_head = nn.Linear(config.hidden_size, config.out_channels*config.patch_size*config.patch_size, bias=False)
    
    def post_init(self, ):
        for idx, layer in enumerate(self.model.layers):
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    module.weight.data.normal_(mean=0.0, std=self.config.initializer_range/(idx+1))
                    # module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
                    # torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        module.bias.data.zero_()
                elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d, nn.BatchNorm3d, Qwen3RMSNorm)):
                    module.weight.data.fill_(1.0)
                    if hasattr(module, 'bias') and module.bias is not None:
                        module.bias.data.zero_()
                        
        self.model.vae_embed_tokens.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        if hasattr(self.model.vae_embed_tokens, 'bias') and self.model.vae_embed_tokens.bias is not None:
            self.model.vae_embed_tokens.bias.data.zero_()
        
        self.vae_head.weight.data.zero_()
        if hasattr(self.vae_head, 'bias') and self.vae_head.bias is not None:
            self.vae_head.bias.data.zero_()
           
    def post_process(self, hidden_states, frame, height, width):
        patch_size = self.config.patch_size
        noise_states = self.vae_head(hidden_states) 
        output = rearrange(noise_states, 'b (f h w) (ph pw c) -> b c f (h ph) (w pw)', f=frame, h=height, w=width, ph=patch_size, pw=patch_size)
        return output
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        data_proto = None,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs
    ):
        if data_proto.gen_curr_states is not None:
            b, c, t, h, w = data_proto.gen_curr_states.shape
            h, w = h//self.config.patch_size, w//self.config.patch_size
            
        outputs = self.model(
            input_ids=input_ids,
            data_proto=data_proto,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            return_dict=return_dict,
            **kwargs
        )
        
        if len(data_proto.txt_token_idx) > 0:
            lm_states = outputs.hidden_states[data_proto.txt_token_idx]
            logits = self.lm_head(lm_states)
        else:
            logits = None

        if len(data_proto.vae_token_idx) > 0:
            vae_states = outputs.hidden_states[data_proto.vae_token_idx].view(b, (t*h*w), -1)
            vt = self.post_process(vae_states, t, h, w) if vae_states.numel() > 0 else None
            
        else:
            vt = None
        
        if return_dict:
            return CausalModelOutputWithPast(
                vt=vt,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
        else:
            return (logits, vt)
     
    def unwrap_parameters(self):
        return set(list(self.vae_head.parameters()) + list(self.lm_head.parameters()))
        # return set(p for name, p in self.named_parameters() if 'model.layers' not in name)

    def sync_unwrap_grads(self):
        for p in set(list(self.vae_head.parameters()) + list(self.lm_head.parameters())):
            # count = torch.zeros(1, device=p.device) if p.grad is None else torch.ones(1, device=p.device)
            # torch.distributed.all_reduce(count, torch.distributed.ReduceOp.SUM)
            
            if p.grad is None:
                p.grad = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
            torch.distributed.all_reduce(p.grad, torch.distributed.ReduceOp.AVG)
            # p.grad.div_(max(count[0], 1))