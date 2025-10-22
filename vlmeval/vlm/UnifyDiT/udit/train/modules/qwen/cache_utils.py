import torch
from typing import Any, Optional
from collections import defaultdict

class LayerCache:
    def __init__(self):
        self.keys = None
        self.values = None
    
    def lazy_initialization(self, key_states: torch.Tensor):
        self.dtype, self.device = key_states.dtype, key_states.device
        self.keys = torch.tensor([], dtype=self.dtype, device=self.device)
        self.values = torch.tensor([], dtype=self.dtype, device=self.device)
        
    def update(
            self, 
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            update_kv=True # if update_kv=False, we only return the concate kv cache, but do not update the historical kv cache
        ):
        if self.keys is None:
            self.lazy_initialization(key_states)

        keys = torch.cat([self.keys, key_states], dim=-2)
        values = torch.cat([self.values, value_states], dim=-2)
        
        if update_kv: #  for llm or vit use
            self.keys, self.values = keys, values
        # else: # for generation use
        #     noise_keys = torch.cat([torch.empty_like(self.keys).fill_(-torch.inf), key_states], dim=-2)
        #     noise_values = torch.cat([torch.empty_like(self.values).fill_(-torch.inf), value_states], dim=-2)

        #     keys, values = torch.cat([keys, noise_keys], dim=0), torch.cat([values, noise_values], dim=0)
        
        return keys, values

class Cache:
    def __init__(self, layers = None):
        self.layers = layers if layers is not None else defaultdict(LayerCache)
    
    def update(
            self, 
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            data_proto,
            layer_idx: int,
        ):
        if data_proto.gen_initialized and not data_proto.gen_finished:
            update_kv = False
        else:
            update_kv = True
        return self.layers[layer_idx].update(key_states, value_states, update_kv=update_kv)