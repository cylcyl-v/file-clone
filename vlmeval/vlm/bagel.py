import os
from copy import deepcopy
from typing import (
    Any,
    AsyncIterable,
    Callable,
    Dict,
    Generator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)
import requests
from io import BytesIO

from PIL import Image
import torch
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

from .BAGEL.data.transforms import ImageTransform
from .BAGEL.data.data_utils import pil_img2rgb, add_special_tokens
from .BAGEL.modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from .BAGEL.modeling.qwen2 import Qwen2Tokenizer
from .BAGEL.modeling.bagel.qwen2_navit import NaiveCache
from .BAGEL.modeling.autoencoder import load_ae
from .base import BaseModel

class Bagel_eval(BaseModel):

    INTERLEAVE = False

    def __init__(self, model_path='', **kwargs):

        # LLM config preparing
        llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"

        # ViT config preparing
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

        # VAE loading
        vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

        # Bagel config preparing
        config = BagelConfig(
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config, 
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=70,
            connector_act='gelu_pytorch_tanh',
            latent_patch_size=2,
            max_latent_size=64,
        )

        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model      = SiglipVisionModel(vit_config)
            model          = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

        # Tokenizer Preparing
        tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
        # tokenizer, new_token_ids, num_new_tokens = add_special_tokens_jjc(tokenizer)
        tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
        
        if num_new_tokens > 0:
            print("num_new_tokens", num_new_tokens)
            model.language_model.resize_token_embeddings(len(tokenizer))
            model.config.llm_config.vocab_size = len(tokenizer)
            model.language_model.config.vocab_size = len(tokenizer)
        # Image Transform Preparing
        vae_transform = ImageTransform(1024, 512, 16)
        vit_transform = ImageTransform(980, 384, 14)
        max_mem_per_gpu = "80GiB"  # Modify it according to your GPU setting. On an A100, 80 GiB is sufficient to load on a single GPU.

        device_map = infer_auto_device_map(
            model,
            max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
            no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
            # no_split_module_classes=["Qwen2MoTDecoderLayer"],
            
        )
        print(device_map)

        same_device_modules = [
            'language_model.model.embed_tokens',
            'time_embedder',
            'latent_pos_embed',
            'vae2llm',
            'llm2vae',
            'connector',
            'vit_pos_embed'
        ]

        if torch.cuda.device_count() == 1:
            first_device = device_map.get(same_device_modules[0], "cuda:0")
            for k in same_device_modules:
                if k in device_map:
                    device_map[k] = first_device
                else:
                    device_map[k] = "cuda:0"
        else:
            first_device = device_map.get(same_device_modules[0])
            for k in same_device_modules:
                if k in device_map:
                    device_map[k] = first_device

        # Thanks @onion-liu: https://github.com/ByteDance-Seed/Bagel/pull/8
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=os.path.join(model_path, "ema.safetensors"),
            device_map=device_map,
            offload_buffers=True,
            dtype=torch.bfloat16,
            force_hooks=True,
            offload_folder="/tmp/offload"
        )

        model = model.eval()
        print('Model loaded')
        from .BAGEL.inferencer import InterleaveInferencer

        self.inferencer = InterleaveInferencer(
            model=model, 
            vae_model=vae_model, 
            tokenizer=tokenizer, 
            vae_transform=vae_transform, 
            vit_transform=vit_transform, 
            new_token_ids=new_token_ids
        )
        
        import random
        import numpy as np

        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
        
    def generate_inner(self, message, dataset=None):
        # prompt, image_path = self.message_to_promptimg(message, dataset=dataset)
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            image = None
            prompt = ''
            for s in message:
                if s['type'] == 'image':
                    image = s['value']
                    image = Image.open(image).convert('RGB')
                elif s['type'] == 'text':
                    prompt += s['value']

            und_context = self.inferencer.init_gen_context()
            und_context = self.inferencer.update_context_image(image, und_context, vae=False)
            und_context = self.inferencer.update_context_text(prompt, und_context)
            text = self.inferencer.gen_text(und_context, do_sample=False, temperature=0.3, max_length=1000)
        return text
        