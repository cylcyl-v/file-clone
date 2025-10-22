import torch
import torch.nn as nn
import math
    
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
    
    def attn_processor(self, attn_type):
        if 'torch' in attn_type:
            attn_func = self.torch_attn_function
        # elif 'flash' in attn_type:
        #     attn_func = self.flash_attn_function
        # elif 'block' in attn_type:
        #     attn_func = self.block_attention_function
        elif 'raw' in attn_type:
            attn_func = self.raw_sdpa
        else:
            raise Exception('Not supported attention type...')

        # if 'ds_seq_parallel' in attn_type and DistributedAttention is not None:
        #     attn_func = partial(DistributedAttention(attn_func, mpu.get_sequence_parallel_group(),  scatter_idx=2, gather_idx=0), batch_dim_idx=0)

        return attn_func
    
    def torch_attn_function(
        self,
        q,
        k,
        v,
        attn_mask=None,
        causal=False,
        drop_rate=0.0,
        enable_gqa=True,
        scale=None,
        **kwargs
    ):
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(q.dtype)
            
        if attn_mask is not None and attn_mask.ndim == 3:   ## no head
            attn_mask = attn_mask.unsqueeze(1)
        
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=scale, dropout_p=drop_rate, is_causal=causal, enable_gqa=enable_gqa
        )
        return x        

    def raw_sdpa(self, query, key, value, attn_mask=None, dropout=0.0,
            causal=False, scale=None, enable_gqa=True) -> torch.Tensor:
        L, S = query.size(-2), key.size(-2)
        scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
        attn_bias = torch.zeros(query.shape[0], L, S, dtype=query.dtype, device=query.device)
        if causal:
            assert attn_mask is None
            temp_mask = torch.ones(query.shape[0], L, S, dtype=torch.bool).tril(diagonal=0)
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
            attn_bias.to(query.dtype)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
            else:
                attn_bias = attn_mask + attn_bias
            row_all_inf = (attn_bias == float('-inf')).all(dim=-1)
            if row_all_inf.any():
                attn_bias[row_all_inf] = 0.0

        if enable_gqa:
            key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
            value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)

        attn_weight = query @ key.transpose(-2, -1) * scale_factor
        attn_weight += attn_bias.unsqueeze(1)
        attn_weight = torch.softmax(attn_weight, dim=-1)
        
        import czoo, os
        if os.environ.get('RANK', '0') == '0':
            global I
            I += 1
            
            os.makedirs('/pfs/mgq/github/CodeZoo/tmp/results', exist_ok=True)
            # czoo.visualize_weights(attn_weight.mean(dim=[0,1]).detach().cpu(), mode="heatmap", cmap="YlGnBu", show_values=False, save_path=f'/pfs/mgq/github/CodeZoo/tmp/results/weight_mean_{I}.jpg', value_fmt=".2f")
            czoo.visualize_weights(attn_weight.mean(dim=[0,1]).detach().cpu()[:12, :12], mode="heatmap", cmap="YlGnBu", show_values=False, save_path=f'/pfs/mgq/github/CodeZoo/tmp/results/weight_mean_text_{I}.jpg', value_fmt=".2f")
            czoo.visualize_weights(attn_weight.mean(dim=[0,1]).detach().cpu()[12:, 12:], mode="heatmap", cmap="YlGnBu", show_values=False, save_path=f'/pfs/mgq/github/CodeZoo/tmp/results/weight_mean_vis_{I}.jpg', value_fmt=".2f")
            czoo.visualize_weights(attn_weight.mean(dim=[0,1]).detach().cpu()[12:, :12], mode="heatmap", cmap="YlGnBu", show_values=False, save_path=f'/pfs/mgq/github/CodeZoo/tmp/results/weight_mean_vistext_{I}.jpg', value_fmt=".2f")
        return attn_weight @ value

    # def block_attention_function(
    #     self, 
    #     q,
    #     k,
    #     v,
    #     attn_mask=None,
    #     enable_gqa=True,
    #     **kwargs
    # ):
    #     ## q.shape: b s h d
    #     # q, k, v = map(lambda x: rearrange(x, 'b s h d -> b h s d'), (q, k, v))
    #     x = flex_attention(
    #         q,
    #         k,
    #         v,
    #         block_mask=attn_mask,
    #         enable_gqa=enable_gqa
    #     )
    #     # x = rearrange(x, 'b h s d -> b s h d')
    #     return x
    
    # def flash_attn_function(
    #     self,
    #     q, 
    #     k, 
    #     v,
    #     attn_mask=None,
    #     causal=False,
    #     dropout_p=0.0,
    #     **kwargs
    # ):
    #     # ## q.shape: b s h d
    #     # if attn_mask is None:
    #     #     return flash_attn_func(q, k, v, causal=causal)
    #     # else:
    #     #     return FlashAttentionWithMask.apply(q, k, v, txt_len=attn_mask, causal=causal)

    #     if attn_mask is None:
    #         return flash_attn_func(q, k, v, dropout_p=dropout_p, causal=causal)

    #     else:
    #         q_cu_seqlens, q_max_seqlen, kv_cu_seqlens, kv_max_seqlen = attn_mask
    #         if q.ndim == 4:
    #             q_ = q.squeeze(0)
    #             k_ = k.squeeze(0)
    #             v_ = v.squeeze(0)
    #         else:
    #             q_ = q
    #             k_ = k
    #             v_ = v
    #         output = flash_attn_varlen_func(
    #                     q_, k_, v_,
    #                     q_cu_seqlens, kv_cu_seqlens,  # query和key的cumulative lengths
    #                     q_max_seqlen, kv_max_seqlen,
    #                     dropout_p=dropout_p,
    #                     causal=causal
    #                 )
    #         return output.unsqueeze(0)