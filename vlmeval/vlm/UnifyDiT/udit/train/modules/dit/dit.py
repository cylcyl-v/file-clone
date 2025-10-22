from typing import Any, Dict, Optional, Union
from dataclasses import dataclass
import torch
from torch import nn
from einops import rearrange, repeat
from .blocks import (
        MotDitBlock,
        MoeMotBlock,
        PatchEmbed
    )

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.nn.attention.flex_attention import and_masks, or_masks



@dataclass
class UDitConfig:
    q_head: int = 16
    kv_head: int = 8
    head_dim: int = 128
    in_channels: int = 16
    out_channels: Optional[int] = 16
    num_layers: int = 16
    patch_size: int = 2
    text_dim: int = 4096
    norm_elementwise_affine: bool = False
    norm_eps: float = 1e-6
    use_additional_conditions: Optional[bool] = False
    attn_bias: bool = False
    ff_bias: bool = False
    rope_ch_split: tuple=(32,32,32,32)
    attention_type: Optional[str] = "block"
    mask_strategy: str = 'O_F2'


class UDitModel(ModelMixin, ConfigMixin):
    _no_split_modules = ["UDitBlock", "UDitTemporalBlock", "PatchEmbed"]

    @register_to_config
    def __init__(
        self,
        config: UDitConfig,
    ):
        super().__init__()
        self.patch_size = config.patch_size
        
        # Set some common variables used across the board.
        self.inner_dim = config.q_head * config.head_dim
        self.out_channels = config.in_channels if config.out_channels is None else config.out_channels

        self.use_additional_conditions = config.use_additional_conditions

        self.pos_embed = PatchEmbed(
            patch_size=config.patch_size,
            in_channels=config.in_channels,
            embed_dim=self.inner_dim,
        )
        self.llm_captioner = nn.Sequential(
            # nn.LayerNorm(config.text_dim, elementwise_affine=config.norm_elementwise_affine, eps=config.norm_eps), 
            nn.Linear(config.text_dim, self.inner_dim, bias=getattr(config, 'llm_captioner_bias', True)), 
            nn.GELU(approximate='tanh'),
            nn.Linear(self.inner_dim, self.inner_dim, bias=getattr(config, 'llm_captioner_bias', True))
        )
        self.norm_out = nn.LayerNorm(self.inner_dim, eps=config.norm_eps, elementwise_affine=config.norm_elementwise_affine)
        self.proj_out = nn.Linear(self.inner_dim, config.patch_size * config.patch_size * self.out_channels, bias=getattr(config, 'proj_out_bias', True))

        self.parallel = 'parallel' in config.attention_type
        self.text_update = config.text_update
        self.attention_type = config.attention_type

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                # nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.pos_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.pos_embed.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.llm_captioner[0].weight, std=0.02)
        nn.init.normal_(self.llm_captioner[-1].weight, std=0.02)

        # Initialize timestep embedding MLP:
        # nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        # nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in SiT blocks:
        # for block in self.blocks:
        #     nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
        #     nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        # nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        # nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        if self.proj_out.bias is not None:
            nn.init.constant_(self.proj_out.bias, 0)

    def patchfy(self, hidden_states):
        hidden_states = rearrange(hidden_states, 'b f c h w -> (b f) c h w')
        hidden_states = self.pos_embed(hidden_states)
        return hidden_states

    def build_block_mask(self, F, H, W, txt, max_txt_len, text_update=False, **kwargs):
        if txt is not None:
            seqlen = F*H*W + max_txt_len
        
        def prefix_mask_mode(b, h, q_idx, kv_idx):  ## text input
            return (kv_idx >= F*H*W) & (kv_idx < F*H*W + txt[b])  # 假设每个batch的txt长度不同

        def block_mask_mode(b, h, q_idx, kv_idx):
            block_q = q_idx // (H * W)
            block_kv = kv_idx // (H * W)
            return ((q_idx<F*H*W) & (block_q == block_kv)) 

        def text_block_mode(b, h, q_idx, kv_idx):
            return q_idx<F*H*W
            

        if text_update:
            prefix_block_mode = or_masks(prefix_mask_mode, block_mask_mode)
        else:
            prefix_block_mode = or_masks(and_masks(prefix_mask_mode, text_block_mode), block_mask_mode)

        prefix_block_mask = create_block_mask(prefix_block_mode, B=txt.shape[0], H=None, Q_LEN=seqlen, KV_LEN=seqlen)
        return prefix_block_mask


    def pre_process(self, hidden_states, condition_states=None, condition_states_mask=None, concate_text=True):
        assert hidden_states.ndim==5, "hidden_states's shape should be (bsz, f, ch, h ,w)"
        
        bsz, frame, _, height, width = hidden_states.shape
        height, width = height // self.patch_size, width // self.patch_size
        txt_len = 0
            
        hidden_states = self.patchfy(hidden_states)         
        hidden_states = rearrange(hidden_states, '(b f) l d -> b (f l) d', b=bsz, f=frame).contiguous()
        
        if condition_states is not None and len(condition_states) > 0:
            condition_states = self.llm_captioner(condition_states)
            if concate_text:
                hidden_states = torch.cat([hidden_states, condition_states], dim=-2)
            txt_len = condition_states_mask
            max_txt_len = condition_states.shape[1]

        attn_mask = self.build_block_mask(frame, height, width, txt=txt_len, max_txt_len=max_txt_len, text_update=self.text_update).to(hidden_states.device)
        
        return hidden_states, condition_states, attn_mask, frame, height, width, txt_len

    def post_process(self, hidden_states, frame, height, width):
        hidden_states = rearrange(hidden_states, 'b (f l) d -> (b f) l d', f=frame)
        
        noise_states = self.proj_out(hidden_states)  # in fp32
        
        # unpatchify
        noise_states = noise_states.reshape(
            shape=(-1, height, width, self.patch_size, self.patch_size, self.out_channels)
        )
        
        noise_states = rearrange(noise_states, 'n h w p q c -> n c h p w q')
        output = noise_states.reshape(
            shape=(-1, self.out_channels, height * self.patch_size, width * self.patch_size)
        )

        output = rearrange(output, '(b f) c h w -> b f c h w', f=frame)

        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition_states: torch.Tensor = None,
        condition_states_mask: Optional[torch.Tensor] = None,  ## mask tensor to indicate the valid length of condition_states or the length of text input
        timestep: Optional[torch.LongTensor] = None,
        return_dict: bool = True,
        **kwargs
    ):
        assert hidden_states.ndim==5; "hidden_states's shape should be (bsz, f, ch, h ,w)"

        hidden_states, condition_states, attn_mask, frame, height, width, txt_len = self.pre_process(hidden_states, condition_states, condition_states_mask)
        
        for i, block in enumerate(self.transformer_blocks):
            hidden_states = block(
                hidden_states,
                attn_mask=attn_mask,
                timestep=timestep,
                rope_positions=[frame, height, width, condition_states.shape[1]]
            )

        hidden_states = hidden_states[:, :frame*height*width, :]
        hidden_states = self.norm_out(hidden_states)
        
        output = self.post_process(hidden_states, frame, height, width)

        if return_dict:
            return {'vt': output, 'hidden_states': hidden_states}
        return output
    
    
class MotDitModel(UDitModel):
    def __init__(self, config: UDitConfig):
        super().__init__(config)
        self.with_time_inject = getattr(config, 'with_time_inject', True)
        self.temporal_attention_type = getattr(config, 'temporal_attention_type', 'absorb')
    
        self.transformer_blocks = nn.ModuleList(
            [
                MotDitBlock(
                    head_dim=config.head_dim,
                    q_head=config.q_head,
                    kv_head=config.kv_head,
                    attn_bias=config.attn_bias,
                    ff_bias=config.ff_bias,
                    rope_ch_split=config.rope_ch_split,
                    attention_type=config.attention_type,
                    with_zero_initial=getattr(config, "with_zero_initial", False)
                )
                for _ in range(config.num_layers)
            ]
        )

    def pre_process(self, hidden_states, condition_states=None, condition_states_mask=None, concate_text=True):
        assert hidden_states.ndim==5, "hidden_states's shape should be (bsz, f, ch, h ,w)"
        
        bsz, frame, _, height, width = hidden_states.shape
        height, width = height // self.patch_size, width // self.patch_size
        txt_len = 0
            
        hidden_states = self.patchfy(hidden_states)         
        hidden_states = rearrange(hidden_states, '(b f) l d -> b (f l) d', b=bsz, f=frame).contiguous()
        
        if condition_states is not None and len(condition_states) > 0:
            condition_states = self.llm_captioner(condition_states)
            if concate_text:
                hidden_states = torch.cat([hidden_states, condition_states], dim=-2)
            txt_len = condition_states_mask
        
        return hidden_states, condition_states, frame, height, width, txt_len


    def create_temp_cross_attn_mask(self, txt_len, max_q_seq_len, max_kv_seq_len, device, dtype=torch.bool):
        batch_size = len(txt_len)
        
        # 直接创建mask矩阵
        attn_mask = torch.zeros(batch_size, max_q_seq_len, max_q_seq_len+max_kv_seq_len,
                            device=device, dtype=dtype)
        
        for i, length in enumerate(txt_len):
            attn_mask[i, :max_q_seq_len, :max_q_seq_len+length] = True
        
        return attn_mask

    def create_absorb_cross_attn_mask(self, txt_len, max_q_seq_len, max_kv_seq_len, prefix_len, device, dtype=torch.bool):
        batch_size = len(txt_len)
        
        # 直接创建mask矩阵
        attn_mask = torch.zeros(batch_size, max_q_seq_len, max_kv_seq_len,
                            device=device, dtype=dtype)
        
        for i, length in enumerate(txt_len):
            attn_mask[i, :max_q_seq_len, :prefix_len+length] = True
        
        return attn_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition_states: torch.Tensor = None,
        condition_states_mask: Optional[torch.Tensor] = None,  ## mask tensor to indicate the valid length of condition_states or the length of text input
        timestep: Optional[torch.LongTensor] = None,
        return_dict: bool = True,
        **kwargs
    ):
        assert hidden_states.ndim==5; "hidden_states's shape should be (bsz, f, ch, h ,w)"

        frame = hidden_states.shape[1]

        if not self.with_time_inject:
            timestep = None

        hidden_states, condition_states, frame, height, width, txt_len = self.pre_process(hidden_states, condition_states, condition_states_mask, concate_text=False)
        if self.temporal_attention_type == 'temporal':
            cross_attn_mask = self.create_temp_cross_attn_mask(txt_len, hidden_states.shape[1]//frame, condition_states.shape[1], self.device)
        else:
            cross_attn_mask = self.create_absorb_cross_attn_mask(txt_len, hidden_states.shape[1]//frame, hidden_states.shape[1]+condition_states.shape[1], hidden_states.shape[1], self.device)

        for i, block in enumerate(self.transformer_blocks):
            hidden_states = block(
                hidden_states,
                condition_states,
                attn_mask=cross_attn_mask,
                timestep=timestep,
                rope_positions=[frame, height, width]
            )

        hidden_states = hidden_states[:, :frame*height*width, :]
        hidden_states = self.norm_out(hidden_states)
        
        output = self.post_process(hidden_states, frame, height, width)

        if return_dict:
            return {'vt': output, 'hidden_states': hidden_states}
        return output
    

class MoeMotDitModel(UDitModel):
    def __init__(self, config: UDitConfig):
        super().__init__(config)
        self.with_time_inject = getattr(config, 'with_time_inject', True)
        self.transformer_blocks = nn.ModuleList(
            [
                MoeMotBlock(
                    config
                )
                for _ in range(config.num_layers)
            ]
        )
        # self.initialize_weights()
        
    def pre_process(self, hidden_states, condition_states=None, condition_states_mask=None, concate_text=True):
        assert hidden_states.ndim==5, "hidden_states's shape should be (bsz, f, ch, h ,w)"
        
        bsz, frame, _, height, width = hidden_states.shape
        height, width = height // self.patch_size, width // self.patch_size
        txt_len = 0
            
        hidden_states = self.patchfy(hidden_states)         
        hidden_states = rearrange(hidden_states, '(b f) l d -> b (f l) d', b=bsz, f=frame).contiguous()
        
        if condition_states is not None and len(condition_states) > 0:
            condition_states = self.llm_captioner(condition_states)
            if concate_text:
                hidden_states = torch.cat([hidden_states, condition_states], dim=-2)
            txt_len = condition_states_mask
        
        return hidden_states, condition_states, frame, height, width, txt_len


    def create_absorb_cross_attn_mask(self, txt_len, max_q_seq_len, max_kv_seq_len, prefix_len, device, dtype=torch.bool):
        batch_size = len(txt_len)
        
        # 直接创建mask矩阵
        attn_mask = torch.zeros(batch_size, max_q_seq_len, max_kv_seq_len,
                            device=device, dtype=dtype)
        
        for i, length in enumerate(txt_len):
            attn_mask[i, :max_q_seq_len, :prefix_len+length] = True
        
        return attn_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition_states: torch.Tensor = None,
        condition_states_mask: Optional[torch.Tensor] = None,  ## mask tensor to indicate the valid length of condition_states or the length of text input
        timestep: Optional[torch.LongTensor] = None,
        return_dict: bool = True,
        **kwargs
    ):
        assert hidden_states.ndim==5; "hidden_states's shape should be (bsz, f, ch, h ,w)"

        frame = hidden_states.shape[1]

        if not self.with_time_inject:
            timestep = None

        hidden_states, condition_states, frame, height, width, txt_len = self.pre_process(hidden_states, condition_states, condition_states_mask, concate_text=False)
        
        cross_attn_mask = self.create_absorb_cross_attn_mask(txt_len, hidden_states.shape[1]//frame, hidden_states.shape[1]+condition_states.shape[1], hidden_states.shape[1], self.device)

        for i, block in enumerate(self.transformer_blocks):
            hidden_states = block(
                hidden_states,
                condition_states,
                attn_mask=cross_attn_mask,
                timestep=timestep,
                rope_positions=[frame, height, width]
            )

        hidden_states = hidden_states[:, :frame*height*width, :]
        hidden_states = self.norm_out(hidden_states)
        
        output = self.post_process(hidden_states, frame, height, width)

        if return_dict:
            return {'vt': output, 'hidden_states': hidden_states}
        return output
    
