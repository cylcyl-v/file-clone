import torch
import random
from typing import Optional, Any
from torch.nn.attention.flex_attention import and_masks, or_masks
from torch.nn.attention.flex_attention import create_block_mask
from dataclasses import dataclass
from einops import rearrange
import torch
from PIL import Image
import torchvision.transforms as transforms

# create_block_mask = torch.compile(create_block_mask)



def pad_tensors_to_max_shape(tensor_list, padding_value=0, max_shape=None):
    """
    将任意维度的 tensor 列表 padding 到最大 shape
    
    Args:
        tensor_list: List[torch.Tensor] - tensor 列表
        padding_value: float - padding 值
        
    Returns:
        torch.Tensor - padding 后的张量
    """
    if not tensor_list:
        return torch.empty(0)
    
    # # for interleave dataset, tensor_list may contain list of tensors
    # for i, incer_tensor_list in enumerate(tensor_list):
    #     if not isinstance(incer_tensor_list, torch.Tensor):
    #         tensor_list[i] = pad_tensors_to_max_shape(incer_tensor_list, padding_value=padding_value, max_shape=max_shape)
    
    ndims = len(tensor_list[0].shape)
    for tensor in tensor_list:
        if len(tensor.shape) != ndims:
            raise ValueError(f"所有 tensor 必须具有相同的维度数，但发现 {len(tensor.shape)} != {ndims}")
    
    if max_shape is None:
        max_shape = [0] * ndims
        for tensor in tensor_list:
            for dim in range(ndims):
                max_shape[dim] = max(max_shape[dim], tensor.shape[dim])
        
    batch_size = len(tensor_list)
    result_shape = [batch_size] + max_shape
    result = torch.full(result_shape, padding_value, dtype=tensor_list[0].dtype, device=tensor_list[0].device)
    
    for i, tensor in enumerate(tensor_list):
        slices = [i] + [slice(0, size) for size in tensor.shape]
        result[tuple(slices)] = tensor
    
    return result


def finish_with_reset(func):
    def wrapper(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        self.reset()
        return result
    return wrapper

def begin_with_reset(func):
    def wrapper(self, *args, **kwargs):
        self.reset()
        return func(self, *args, **kwargs)
    return wrapper


def autopadding(func):
    def wrapper(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        position_ids = pad_tensors_to_max_shape(self.position_ids)
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0)
            
        self.position_ids = rearrange(position_ids, 'b s d -> d b s') # [b, seq, 3]  ->  [3, b, seq]
        self.txt_token_idx = pad_tensors_to_max_shape(self.txt_token_idx, max_shape=[self.position_ids.shape[-1]]) if len(self.txt_token_idx) > 0 else []
        self.vae_token_idx = pad_tensors_to_max_shape(self.vae_token_idx, max_shape=[self.position_ids.shape[-1]]) if len(self.vae_token_idx) > 0 else []
        self.vit_token_idx = pad_tensors_to_max_shape(self.vit_token_idx, max_shape=[self.position_ids.shape[-1]]) if len(self.vit_token_idx) > 0 else []
        return result
    return wrapper

@dataclass
class DataProtocol:
    """
        设计逻辑： dataprotocol负责输入的预处理，后处理和中间处理阶段
        我们希望hidden states 是一个长序列，包含文本token，VAE图像token，ViT图像token。
        分为batch和非batch的情况，对于t2i,t2v和vlm 等单轮任务，我们采用batch+mask+autopadding的形式，
        hidden_states shape: [b,s,h,d], xx_token_idx则是一个bool tensor, shape: [b, s],
        我们采用right padding的方式，保证每个batch的hidden_states， position_ids, token_idx等具有相同的shape。
        通过attn_mask来控制注意力的计算。
        
        1. sample_lens: 每个sample的长度
        2. split_lens: 每个sample中各个部分的长度
        3. attn_modes: 每个sample中各个部分的attention模式，可选值为 'txt' (文本), 'noise' (VAE图像), 'full' (ViT图像, clean VAE图像)
        4. txt_token_idx: 文本token在hidden states中的索引
        5. vae_token_idx: VAE图像token在hidden states中的索引
        6. vit_token_idx: ViT图像token在hidden states中的索引
        7. position_ids: 每个token的位置编码    
        8. curr_token_idx: 当前token的索引位置
        9. curr_pos_idx: 当前帧或者文本token的position索引位置
        10. create_sparse_mask: 根据attn_modes创建稀疏注意力
        11. seq_dim: 序列维度，默认为0，如果构建一个长序列，seq_dim=0
        包括数据的索引和hidden_states中token的位置索引，都通过dataprotocol传递
    """
    
    seq_dim: Optional[Any]
    tokenizer: Optional[Any]
    vae_tokenizer: Optional[Any]
    vit_tokenzier: Optional[Any]

    def __init__(self, device, dtype=torch.bfloat16, seq_dim=0, tokenizer=None, vae_tokenizer=None, vit_tokenzier=None):
        """
            seq_dim: The dimension of the sequence, default is 0 if construct a long sequence with varying lengths, else seq_dim=1
        """
        self.device = device
        self.dtype = dtype
        self.seq_dim = seq_dim
        self.tokenizer = tokenizer
        self.vae_tokenizer = vae_tokenizer
        self.vit_tokenzier = vit_tokenzier
        self.vae_tokens = None
        self.vit_tokens = None
        self.reset()

    def reset(self):
        self.curr_token_idx = 0
        self.curr_pos_idx = 0
        self.sample_lens = []
        self.split_lens = []
        self.attn_modes = []
        self.txt_token_idx = []
        self.vae_token_idx = []
        self.vit_token_idx = []
        self.position_ids = []

    def pad_mask_or(self, mask1, mask2):
        mask1, mask2 = pad_tensors_to_max_shape([mask1, mask2]).chunk(2, dim=0)
        return mask1.squeeze(0) | mask2.squeeze(0)

    """
        For data pre-procesing 
    """

    def _su_rope_shift(self, volume, x):
        return (volume-x)//2

    def sample_pos_ids_3d(self, length, height=None, width=None):
        """
            3d rope follow su jianlin's blog: https://spaces.ac.cn/archives/10352
        """
        if height is None and width is None:
            position_ids = torch.arange(self.curr_pos_idx, self.curr_pos_idx+length, device=self.device, dtype=torch.long)
            position_ids = position_ids.unsqueeze(1).expand(-1, 3).view(-1, 3)      
        else:
            position_ids = torch.arange(self.curr_pos_idx, self.curr_pos_idx+length, device=self.device, dtype=torch.long)
            height = torch.arange(height, device=self.device, dtype=torch.long)
            width = torch.arange(width, device=self.device, dtype=torch.long)
            position_ids = torch.cartesian_prod(position_ids, height, width).view(-1, 3)   
            
            # L = self.curr_pos_idx
            # volume = length*height*width
            # shift_f = L+self._su_rope_shift(volume, length)+1
            # shift_h = L+self._su_rope_shift(volume, height)+1
            # shift_w = L+self._su_rope_shift(volume, width)+1
            # position_ids = torch.arange(shift_f, shift_f+length, device=self.device, dtype=torch.long)
            # height = torch.arange(shift_h, shift_h+height, device=self.device, dtype=torch.long)
            # width = torch.arange(shift_w, shift_w+width, device=self.device, dtype=torch.long)
            # position_ids = torch.cartesian_prod(position_ids, height, width).view(-1, 3)   
        
        return position_ids

    def sample_append_text(self, txt):
        split_len = txt.shape[self.seq_dim]
        attn_mode = 'txt'
        txt_token_idx = torch.zeros(self.curr_token_idx + txt.shape[self.seq_dim], dtype=bool, device=self.device)
        txt_token_idx[self.curr_token_idx:self.curr_token_idx + txt.shape[self.seq_dim]] = True
        self.curr_token_idx += txt.shape[self.seq_dim]
        position_ids = self.sample_pos_ids_3d(txt.shape[self.seq_dim])
        self.curr_pos_idx += txt.shape[self.seq_dim]
        return split_len, attn_mode, txt_token_idx, position_ids
        
    def sample_append_vid(self, vid, mode, frame=None, height=None, width=None, spatial_patch_size=2, temporal_patch_size=1):
        if frame is None and height is None and width is None: # if height and width are not provided, use the shape of img: c, f, h, w
            frame, height, width = vid.shape[-3:]
            vid = rearrange(vid, 'c f h w -> (f h w) c')
            
        split_len = vid.shape[self.seq_dim] // (spatial_patch_size**2*temporal_patch_size)
        attn_mode = mode
        vid_token_idx = torch.zeros(self.curr_token_idx + split_len, dtype=bool, device=self.device)
        vid_token_idx[self.curr_token_idx:self.curr_token_idx + split_len] = True
        
        self.curr_token_idx += split_len
        position_ids = self.sample_pos_ids_3d(max(frame//temporal_patch_size, 1), height//spatial_patch_size, width//spatial_patch_size)    
        self.curr_pos_idx += max(frame//temporal_patch_size, 1)#(max(frame//temporal_patch_size, 1)+1) * (height//spatial_patch_size+1) * (width//spatial_patch_size+1)
        return split_len, attn_mode, vid_token_idx, position_ids


    @begin_with_reset  
    @autopadding
    def construct_t2i_proto(self, img_list, txt_list, spatial_patch_size=2, gen_append_ids=[151653]):
        """
        Construct a data protocol for T2I task.
        :param img_list: Iterable of image tensors of shape [seq, dim].
        :param txt_list: Iterable of text tensors of shape [seq, dim].
        :param gen_append_ids: usually the end_of_image token ids, to indicate the end of generation.
        """
        b,c,f,h,w = img_list.shape
        self.gen_curr_states = img_list
        # self.rope_positions = [f, h//spatial_patch_size, w//spatial_patch_size]
        for img, txt in zip(img_list, txt_list):
            txt_split_len, _, txt_token_idx, txt_position_ids = self.sample_append_text(txt)
            vae_split_len, _, vae_token_idx, vae_position_ids = self.sample_append_vid(img, mode='noise', spatial_patch_size=spatial_patch_size)
            eot_split_len, _, eot_token_idx, eot_position_ids = self.sample_append_text(torch.tensor(gen_append_ids, device=self.device))

            self.split_lens.append([txt_split_len, vae_split_len, eot_split_len])
            self.attn_modes.append(['txt', 'noise', 'txt'])
            
            # assert len(txt_token_idx) > 0; "At least vision_start_token should be added when use cfg!!"
            self.txt_token_idx.append(self.pad_mask_or(txt_token_idx, eot_token_idx))

            self.position_ids.append(torch.cat([txt_position_ids, vae_position_ids, eot_position_ids], dim=0)) # position_ids shape: [1, seq, 3]
            
            self.vae_token_idx.append(vae_token_idx)
            
            self.curr_token_idx = 0
            self.curr_pos_idx = 0
            self.sample_lens.append(txt_split_len+vae_split_len+eot_split_len)


    @begin_with_reset  
    @autopadding
    def construct_vqa_proto(self, img_list, txt_list, spatial_patch_size=14, und_append_ids=None):
        """
        Construct a data protocol for VQA task.
        :param img_list: Iterable of image tensors of shape [seq, dim].
        :param txt_list: Iterable of text tensors of shape [seq, dim].
        :param und_append_ids: usually the end_of_image token ids, to indicate the end of image token inputs.
        """
        self.vit_curr_states = img_list
        _vit_token_idx = []
        vision_start_id = 151652
        for img, txt in zip(img_list, txt_list):  ## for efficiency, we only support txt first
            txt_token_idx, attn_modes, split_lens, position_ids = [], [], [], []
            indices = (txt == vision_start_id).nonzero(as_tuple=True)[0].tolist()

            assert len(indices) <= 1, "Currently we only support one image per sample"
            prev = 0
            for idx in indices: # TODO(mgq): Currently we only support one image per sample
                _txt_split_len, _, _txt_token_idx, _txt_position_ids = self.sample_append_text(txt[prev:idx+1])
                _vit_split_len, _, _vit_token_idx, _vit_position_ids = self.sample_append_vid(img, mode='full', spatial_patch_size=spatial_patch_size)
                _eot_split_len, _, _eot_token_idx, _eot_position_ids = self.sample_append_text(txt[idx+1:])

                attn_modes += ['txt', 'full', 'txt']
                split_lens += [_txt_split_len, _vit_split_len, _eot_split_len]
                txt_token_idx = self.pad_mask_or(_txt_token_idx, _eot_token_idx)
                position_ids = torch.cat([_txt_position_ids, _vit_position_ids, _eot_position_ids], dim=0)
                
    
            self.vit_token_idx.append(_vit_token_idx)
            self.txt_token_idx.append(txt_token_idx)
            self.attn_modes.append(attn_modes)
            self.split_lens.append(split_lens)
            self.position_ids.append(position_ids)
            self.sample_lens.append(sum(split_lens))
            self.curr_token_idx = 0
            self.curr_pos_idx = 0
        
    @begin_with_reset  
    @autopadding
    def construct_txt_proto(self, txt_list):
        """
        Construct a data protocol for pure TXT task.
        :param txt_list: Iterable of text tensors of shape [seq, dim].
        """
        for txt in txt_list:
            txt_split_len, _, txt_token_idx, txt_position_ids = self.sample_append_text(txt)

            self.split_lens.append([txt_split_len])
            self.attn_modes.append(['txt'])
            
            self.txt_token_idx.append(txt_token_idx)

            self.position_ids.append(txt_position_ids) # position_ids shape: [1, seq, 3]
                        
            self.curr_token_idx = 0
            self.curr_pos_idx = 0
            self.sample_lens.append(txt_split_len)


    def create_sparse_mask(self):
        """
            create a sparse mask for scaled dot product attention
        """
        masks = []
        for split_lens, attn_modes in zip(self.split_lens, self.attn_modes):    
            mask = self.create_sample_sparse_mask(split_lens, attn_modes, max_sample_len=max(self.sample_lens), device=self.device)
            masks.append(mask)
        return torch.stack(masks)

    def create_sample_sparse_mask(self, split_lens, attn_modes, max_sample_len, device="cpu"):
        """
        nested_split_lens: A list of N lists of ints. Each int indicates the length of a split within 
            a sample, where each sample contains multiple splits with different attn modes.
        nested_attn_modes: whether to use full attn in each split.
        """
        attention_mask = torch.zeros((max_sample_len, max_sample_len), dtype=torch.bool, device=device)

        csum = 0
        for s, attn_mode in zip(split_lens, attn_modes):
            assert attn_mode in ['txt', 'full', 'noise']
            if attn_mode == "txt":
                attention_mask[csum:csum + s, csum:csum + s] = torch.ones((s, s), device=device).tril()
                attention_mask[csum:csum + s, :csum] = 1
            else:
                attention_mask[csum:csum + s, csum:csum + s] = torch.ones((s, s))
                attention_mask[csum:csum + s, :csum] = 1
            csum += s

        csum = 0
        for s, attn_mode in zip(split_lens, attn_modes):
            if attn_mode == "noise":
                attention_mask[:, csum : csum + s] = torch.zeros((max_sample_len, s))
                attention_mask[csum : csum + s, csum : csum + s] = torch.ones((s, s))
            csum += s

        return attention_mask
    
    def preprocess(self, image_path, size=256):
        if isinstance(image_path, torch.Tensor):
            img_tensor = image_path.to(self.device)
            if img_tensor.ndim == 3:
                img_tensor = img_tensor.unsqueeze(1)
            return img_tensor
        else:
            img = Image.open(image_path).convert('RGB')
            transform = transforms.Compose([
                transforms.Resize(size),
                transforms.CenterCrop(size),
                transforms.ToTensor()
            ])
            img_tensor = transform(img).to(self.device)
            
            if self.vae_tokenizer is not None:
                img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
                img_tensor = self.vae_tokenizer.encode(img_tensor).transpose(1,2).squeeze(0)  # [c, f, h, w]
            if img_tensor.ndim == 3:
                img_tensor = img_tensor.unsqueeze(1) # Add temporal dimension if missing
            
            return img_tensor
    
    @begin_with_reset  
    @autopadding
    def __call__(self, message, image_paths=None, tokenized=True, spatial_patch_size=2):
        """"
            sample is format of  
            message = [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
                                    },
                                    {"type": "text", "text": "Describe this image."},
                                ],
                            }
                        ]
            message = '<|im_start|>user\n<|vision_start|> <|vision_end|>Describe this image.<|im_end|>\n<|im_start|>assistant\n\n</im_end|>\n
        """
        vision_start_id = 151652
        if tokenized:
            if image_paths is not None:
                txt_token_idx, attn_modes, split_lens, position_ids = [], [], [], []
                indices = (message == vision_start_id).nonzero(as_tuple=True)[0].tolist()

                assert len(indices) <= 1, "Currently we only support one image per sample"
                prev = 0
                vit_curr_states = None
                for num_img, idx in enumerate(indices): # TODO(mgq): Currently we only support one image per sample
                    _txt_split_len, _, _txt_token_idx, _txt_position_ids = self.sample_append_text(message[prev:idx+1])
                    vit_curr_states = self.preprocess(image_paths[num_img])
                    _vit_split_len, _, _vit_token_idx, _vit_position_ids = self.sample_append_vid(vit_curr_states, mode='full', spatial_patch_size=spatial_patch_size)
                    _eot_split_len, _, _eot_token_idx, _eot_position_ids = self.sample_append_text(message[idx+1:])

                    attn_modes += ['txt', 'full', 'txt']
                    split_lens += [_txt_split_len, _vit_split_len, _eot_split_len]
                    txt_token_idx = self.pad_mask_or(_txt_token_idx, _eot_token_idx)
                    position_ids = torch.cat([_txt_position_ids, _vit_position_ids, _eot_position_ids], dim=0)
                    
                self.vit_token_idx.append(_vit_token_idx)
                self.split_lens.append(split_lens)
                self.attn_modes.append(attn_modes)
                self.txt_token_idx.append(txt_token_idx)
                self.position_ids.append(position_ids)
                self.sample_lens.append(sum(split_lens))
                self.vit_curr_states = vit_curr_states.unsqueeze(0)
            else:
                split_len, attn_mode, txt_token_idx, position_ids = self.sample_append_text(message)
                
                self.split_lens.append([split_len])
                self.attn_modes.append([attn_mode])
                self.txt_token_idx.append(txt_token_idx)
                self.position_ids.append(position_ids)
                self.sample_lens.append(split_len)
            
        self.curr_token_idx = 0
        self.curr_pos_idx = 0
            
        return self
    
    """
        for generation inference functions
    """
    @property
    def gen_curr_states(self):
        if hasattr(self, "_gen_curr_states"):
            return self._gen_curr_states
        else:
            return None
        
    @gen_curr_states.setter
    def gen_curr_states(self, value):
        self._gen_curr_states = value
    
    def _gen_time_shift(self, t, time_shift):
        return (time_shift * t) / (1 + (time_shift - 1) * t)
    
    def _gen_initial_sigmas(self, time_shift, denoise_step, reverse=False):
        sigmas = torch.linspace(1, 0, denoise_step + 1, device=self.device, dtype=torch.float)
        sigmas = self._gen_time_shift(sigmas, time_shift)
        if not reverse:
            sigmas = 1-sigmas
        return sigmas

    @property
    def gen_delta_t(self):
        delta_t = self._gen_sigmas[self._gen_curr_step+1] - self._gen_sigmas[self._gen_curr_step]
        return delta_t

    @property
    def gen_curr_step(self):
        return self._gen_curr_step
    
    @property
    def timestep(self):
        if self.gen_initialized and not self.gen_finished:
            return self._gen_sigmas[self._gen_curr_step].unsqueeze(0)
        else:
            if hasattr(self, "_timestep"):
                return self._timestep
            else:   
                return None

    @timestep.setter
    def timestep(self, value):
        if hasattr(self, '_gen_sigmas'):
            self._gen_sigmas[self._gen_curr_step] = value
        else:
            self._timestep = value
        
    @property
    def gen_finished(self):
        if hasattr(self, "denoise_step"):
            return self.gen_curr_step >= self.denoise_step
        else:
            return True

    @property
    def gen_initialized(self):
        return self.gen_curr_states is not None

    def gen_accumulate_velocity(self, vt, cfg=5.0, noise_vt=None):
        with torch.autocast(device_type='cuda', enabled=False):
            if self.gen_initialized and not self.gen_finished:
                if cfg>1 and noise_vt is not None:
                    vt = noise_vt + cfg * (vt - noise_vt)
                self._gen_curr_states += vt * self.gen_delta_t
                self._gen_curr_step += 1
                
            if self.gen_finished:
                self.reset()

            return self._gen_curr_states
    
    @begin_with_reset  
    @autopadding
    def gen_initial_states(self, f, h, w, curr_pos_idx=0, bsz=1, chanel=48, time_shift=3.0, denoise_step=50, gen_start_ids=[], spatial_patch_size=2):
        assert bsz == 1; "Currently only support bsz=1 for generation!!"
        # torch.manual_seed(0)
        self._gen_curr_states = torch.randn((bsz, chanel, f, h, w), device=self.device, dtype=torch.float) #*0.999
        self.denoise_step = denoise_step
        self._gen_sigmas = self._gen_initial_sigmas(time_shift, denoise_step)
        self._gen_curr_step = 0
        
        for vae_states in self._gen_curr_states:
            self.curr_pos_idx = curr_pos_idx
            vae_states = vae_states.to(self.dtype)
            if len(gen_start_ids) > 0:
                vob_split_len, _, vob_token_idx, vob_position_ids = self.sample_append_text(torch.tensor(gen_start_ids, device=self.device))
                vae_split_len, _, vae_token_idx, vae_position_ids = self.sample_append_vid(vae_states, mode='noise', spatial_patch_size=spatial_patch_size, temporal_patch_size=1)
                    
                self.split_lens.append([vob_split_len, vae_split_len])
                self.attn_modes.append(['txt', 'noise'])
                self.txt_token_idx.append(vob_token_idx)
                self.vae_token_idx.append(vae_token_idx)
                self.position_ids.append(torch.cat([vob_position_ids, vae_position_ids], dim=0))
                self.sample_lens.append(vob_split_len + vae_split_len)
            else:
                vae_split_len, _, vae_token_idx, vae_position_ids = self.sample_append_vid(vae_states, mode='noise', spatial_patch_size=spatial_patch_size, temporal_patch_size=1)
                self.split_lens.append([vae_split_len])
                self.attn_modes.append(['noise'])
                self.vae_token_idx.append(vae_token_idx)
                self.position_ids.append(vae_position_ids)
                self.sample_lens.append(vae_split_len)
    
    @begin_with_reset  
    @autopadding
    def txt_initial_states(self, input_ids, curr_pos_idx=0):
        """
            input_ids: [bsz, seq_len]
        """
        for txt_id in input_ids:
            self.curr_pos_idx = curr_pos_idx
            split_len, attn_mode, txt_token_idx, position_ids = self.sample_append_text(txt_id)
                
            self.split_lens.append([split_len])
            self.attn_modes.append([attn_mode])
            self.txt_token_idx.append(txt_token_idx)
            self.position_ids.append(position_ids)
            self.sample_lens.append(split_len)
    
    """
        Wrapped index selection functions
    """
    def _index_select(self, x, index):
        return  x[:, index] if len(index) > 0 else None
    
    def index_select(self, hidden_states, token_type=None, token_idx=None):
        """
            token_idx: list of indices to select
            token_type: 'txt', 'noise', 'vit'
        """
        if token_idx is not None:
            return self._index_select(hidden_states, token_idx)
        
        if token_type == 'txt':
            return self._index_select(hidden_states, self.txt_token_idx)
        elif token_type == 'noise':
            return self._index_select(hidden_states, self.vae_token_idx)
        elif token_type == 'vit':
            return self._index_select(hidden_states, self.vit_token_idx)

