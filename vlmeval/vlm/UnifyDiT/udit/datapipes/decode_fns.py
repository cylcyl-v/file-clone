import torch
import numpy as np
from loguru import logger
import random
import json 
import re
from PIL import Image
import io
from einops import rearrange
import av
from torchvision import transforms
from collections.abc import Iterable



def resize_to_desired_aspect_ratio(video, aspect_ratio, aspect_size, random_shift=False):
    """
        video: tensor
        aspect_size: a tuple or list of desired aspect_sizes, processing like SDXL
        aspect_ratio: a tuple or list of desired aspect_ratios, preprocessed by aspect_size
        random_shift: whether random crop_coords_top_left
        
        crop the image to desired aspect ratio and resize to the specific (width, height)
        modified by WYM's strategy
    """
    ## video is in shape [f, c, h, w]
    height, width = video.shape[-2:]
        
    # # resize
    aspect_ratio_fact = width / height
    if isinstance(aspect_ratio, Iterable):
        bucket_idx = int(np.argmin(np.abs(aspect_ratio_fact - np.array(aspect_ratio))))
        aspect_ratio = aspect_ratio[bucket_idx]
        target_size_height, target_size_width = aspect_size[bucket_idx]
    else:
        bucket_idx = 0
        target_size_height, target_size_width = aspect_size
    
    if aspect_ratio_fact < aspect_ratio:
        scale = target_size_width / width
    else:
        scale = target_size_height / height

    width_scale = int(round(width * scale))
    height_scale = int(round(height * scale))


    # # crop
    delta_h = height_scale - target_size_height
    delta_w = width_scale - target_size_width
    assert delta_w>=0
    assert delta_h>=0
    assert not all(
        [delta_h, delta_w]
    )  

    if random_shift:
        top = np.random.randint(0, delta_h + 1)
        left = np.random.randint(0, delta_w + 1)
    else:
        top = delta_h//2
        left = delta_w//2

    ## resize image and crop
    resize_crop_transform = transforms.Compose([
        transforms.Resize((height_scale, width_scale)),
        lambda x: transforms.functional.crop(x, top, left, target_size_height, target_size_width),
    ])

    video = torch.stack([resize_crop_transform(frame.contiguous()) for frame in video], dim=0)
    return video, bucket_idx






mossic_human_labels = [
    '人', '男', '女', '孩', '幼儿', '医生', '律师' , "和尚", "教师",'儿童',
    "学生", "工人", "农民", "科学家", "程序员",
    "司机", "厨师", "服务员", "运动员", "艺术家",
    "音乐家", "演员", "作家", "记者", "律师",
    "警察", "军人", "政治家", "企业家", "志愿者",
    "老师", "学者", "宇航员", "运动员", "工程师", 
    "建筑师", "设计师", "摄影师", "导演", "战士",
    "主持人", "主播", "公务员", "消防员", "救援人员",
    "护工", "保姆", "园丁", "清洁工", "保安", "魔法师", "军师",
    "销售员", "快递员", "外卖员", "修理工", "技工",
    "渔民", "牧民", "猎人", "冒险家", "旅行家", "球员",
    "士兵", "警卫", "特工", "刺客", "间谍", "侦探",'舞者','视频','播放']


def filter_by_condition(gt_value, threshold, filter_low=True, condition: str='hw_threshold'):
    if (filter_low and gt_value < threshold) or (not filter_low and gt_value > threshold):
        raise Exception(f"FILTER by {condition}: gt_value: {gt_value}, threshold: {threshold}")
    

def split_string(input_string):
    if re.search(r'[\u4e00-\u9fff]', input_string):
        return list(input_string)
    else:
        return input_string.split()
    
    
def remove_caption_redundency(text):
    pattern = r'照片中，|照片展示了|这张照片展示了|这张照片展示|此图片展示了|此图像展示了|视频中，|视频展示了|视频描述了'
    
    # 使用sub方法将匹配的短语替换为空字符串
    filtered_text = re.sub(pattern, '', text)
    
     # filtering
    if filtered_text.lower().startswith('sorry') or filtered_text.lower().startswith('对不起'):
        filtered_text = ''
    if filtered_text.lower().startswith("['") and filtered_text.lower().endswith("']"):
        filtered_text = filtered_text[2:-2]
    if filtered_text.lower().startswith('["') and filtered_text.lower().endswith('"]'):
        filtered_text = filtered_text[2:-2]
    
    if len(filtered_text) > 0:
        splited_text = split_string(filtered_text)
        if len(splited_text)/len(set(splited_text)) > 4 or (len(set(splited_text)) < 5 and len(splited_text)>4):
            raise Exception(f"Detected repeated tokens in text, drop the caption and its video {text}...")
        if len(splited_text) > 500:
            filtered_text = ""

    return filtered_text
    

def local_text_decode(key, sample, drop_label_ratio=0.1):
    try:
        assert key in sample; f'{key} must in sample...'
        text = ""
        if random.random()>drop_label_ratio:
            text = sample[key].decode('utf-8')
           
        match = re.search(r"'(.*?)'", sample['__url__'])
        if match:
            url = match.group(1)
        else:
            url = sample['__url__']
        return {
            '__key__': sample['__key__'],
            '__url__': url,
            'txt': text,
        }
    
    except Exception as error:
        raise Exception(f"Caption decode error: {error}")


try_caption = lambda meta, key: str(meta[key]) if key in meta else ''
try_key = lambda meta, key: meta[key] if key in meta else None
def try_keys_in_meta(meta, keys, d_type=float, d_value=0.0):
    if isinstance(keys, str):
        try:
            return d_type(try_key(meta, keys))
        except Exception as err:
            logger.info(f"try to get {keys} error: {err}")
    elif isinstance(keys, list) or isinstance(keys, tuple):
        for key in keys:
            value = try_key(meta, key)
            if value:
                try:
                    return d_type(value)
                except Exception as err:
                    logger.info(f"try to get {key} error: {err}")
                    continue
            
    return d_value


def construct_vqa_to_conversations(question, answer):
    return [{"from": "human", "value": question}, {"from": "gpt", "value": answer}]
    

def local_json_decode(key, sample, drop_label_ratio=0.1, dp_name=None):
    try:
        assert key in sample; f'{key} must in sample...'
        meta = json.loads(sample[key])
        text = ""
        
        # if 'similarity' in meta:
        #     filter_by_condition(meta['similarity'], 0.2, filter_low=True, condition='clip_similarity_threshold')
        
        if random.random()>=drop_label_ratio:
            ## for generation task, the name is called caption
            if dp_name in ['img', 'vid']:
                if 'caption' in meta:
                    if isinstance(meta['caption'], dict):
                        select_p = random.random()
                        if select_p < 0.5:
                            text = meta['caption']['mimo']['caption_zh']
                        elif select_p < 0.9:
                            text = meta['caption']['mimo_sft']['caption_en']    
                        else:
                            if "metadata" in meta:
                                if "caption" in meta["metadata"]:
                                    text = meta["metadata"]["caption"]
                                else:
                                    text = meta['caption']['mimo_sft']['caption_en']
                    else:
                        text = try_caption(meta, 'caption')

                    remove_caption_redundency(text)
                else:
                    raise Exception("No caption in meta for generation task !!!")
            
            ## for llm task or vqa task, the name is called conversations or questions
            elif dp_name in ['txt', 'img_vqa', 'vid_vqa']:
                select_p = random.random()
                if select_p < 0.5:
                    if 'conversations' in meta:
                        text = meta['conversations']
                else:
                    if 'conversations_zh' in meta:
                        text = meta['conversations_zh']
                        text[0]['value'] = text[0]['value'].replace('/no_think', '')
                    else:
                        text = meta['conversations']
                if isinstance(text, str) or len(text) < 2:
                    raise Exception("Not a conversation!!!")
                else:
                    if len(text[1]['value'])< 1:
                        raise Exception("Not a valid conversation!!!")
                    
                
        match = re.search(r"'(.*?)'", sample['__url__'])
        if match:
            url = match.group(1)
        else:
            url = sample['__url__']
            
        return {
                    '__key__': sample['__key__'],
                    '__url__': url,
                    'txt': text,
                }
    
    except Exception as error:
        raise Exception(f"Caption decode error: {error}")


def local_image_decode(key, sample, aspect_ratio=None, aspect_size=None):
    try:
        assert key in sample; f'{key} must in sample...'
        with io.BytesIO(sample[key]) as img_stream:
            with Image.open(img_stream) as target_raw:
                if target_raw.info.get("transparency") is not None and target_raw.mode != "RGBA":
                    target_raw=target_raw.convert("RGBA")

                if target_raw.mode == 'RGBA':
                    target_raw.load()  # needed for split()
                    background = Image.new('RGB', target_raw.size, (255, 255, 255))
                    background.paste(target_raw, mask=target_raw.split()[3])  # 3 is the alpha channel
                    target_raw = background

                if not target_raw.mode == "RGB":
                    target_raw = target_raw.convert("RGB")

                single_frame = np.asarray(target_raw)
                vframes = torch.as_tensor(single_frame).unsqueeze(0)

                vframes = rearrange(vframes, 't h w c -> c t h w')                

                origin_h, origin_w = vframes.shape[-2:]
                if origin_h*origin_w <= 128*128:
                    raise Exception(f"Image too small: {origin_h}x{origin_w}, drop this image...")
                
                if aspect_ratio and aspect_size:
                    vframes, bucket_idx = resize_to_desired_aspect_ratio(vframes, aspect_ratio, aspect_size)
                vframes = vframes/127.5 - 1.0
                resized_h, resized_w = vframes.shape[-2:]

                return {
                    'frame': vframes.shape[1],
                    'original_height': origin_h,
                    'original_width': origin_w,
                    'resized_height': resized_h,
                    'resized_width': resized_w,
                    'mp4': vframes,
                    'bucket_type': f"len_{vframes.shape[1]}",
                    'asp_bucket_type': f"len_{vframes.shape[1]}_h_{vframes.shape[2]}_w_{vframes.shape[3]}"
                }
    
    except Exception as error:
        raise Exception(f"Image decode error: {error}")
    finally:
        del img_stream
        del target_raw


def get_frame_count(container):
    try:
        video_stream = next(s for s in container.streams if s.type == 'video')
    except StopIteration:
        raise ValueError("No video stream found in the container")

    duration = video_stream.duration
    time_base = video_stream.time_base
    average_rate = video_stream.average_rate

    if duration is not None and time_base is not None and average_rate is not None:
        # Calculate the total duration in seconds
        total_duration_seconds = duration * time_base
        # Calculate frame count based on duration and average rate
        frame_count = int(total_duration_seconds * float(average_rate))
    else:
        # Fallback to calculating frame count manually by iterating frames
        frame_count = sum(1 for packet in container.demux(video_stream) if packet.dts is not None)
        
    return frame_count


def local_video_decode(key, sample, accepted_num_frames=[17], aspect_ratio=None, aspect_size=None, fps_sample_freq:int=1):
    assert key in sample; f'{key} must in sample...'
    
    try:
        with io.BytesIO(sample[key]) as vid_stream:
            with av.open(vid_stream, mode='r') as container:
                
                frame_count = get_frame_count(container)
                
                if frame_count//fps_sample_freq < min(accepted_num_frames):
                    raise Exception(f"video is too short {frame_count}//{fps_sample_freq} < {min(accepted_num_frames)}")
                
                accepted_num_frame = random.choice([num for num in accepted_num_frames if num < frame_count//fps_sample_freq])
                
                frames = []
                for stream in container.streams:
                    if stream.type == 'video':
                        for i, frame in enumerate(container.decode(stream)):
                            if i % fps_sample_freq == 0:
                                frames.append(frame)
                            if len(frames) > accepted_num_frame*2:  ## don't decode very long videos
                                break 
                    
                rand_start_idx = random.randint(0, len(frames)-accepted_num_frame-1)
                chunked_frames = frames[rand_start_idx:rand_start_idx+accepted_num_frame]
                
                vframes_list = [frame.to_rgb().to_ndarray() for frame in chunked_frames]
                if vframes_list:
                    vframe_array = np.stack(vframes_list)
                    vframe_array.setflags(write=True)
                    vframes = torch.as_tensor(vframe_array)
                else:
                    raise Exception("empty video")

                vframes = rearrange(vframes, 't h w c -> t c h w')

                origin_h, origin_w = vframes.shape[-2:]
                if aspect_ratio and aspect_size:
                    vframes, bucket_idx = resize_to_desired_aspect_ratio(vframes, aspect_ratio, aspect_size)
                
                vframes = vframes/127.5 - 1.0
                
                resized_h, resized_w = vframes.shape[-2:]
                
                return {
                    'frame': vframes.shape[0],
                    'original_height': origin_h,
                    'original_width': origin_w,
                    'resized_height': resized_h,
                    'resized_width': resized_w,
                    'mp4': vframes,
                    'bucket_type': f"len_{vframes.shape[0]}",
                    'asp_bucket_type': f"len_{vframes.shape[0]}_h_{vframes.shape[2]}_w_{vframes.shape[3]}"
                }
        
    except Exception as error:
        # logger.error(f"video decode error: {error}")
        raise Exception(f"video decode error: {error}")

    finally:
        del vid_stream
        del container


def construct_default_decode_fns(config):
    if hasattr(config, 'decode_fns'):
        return config.decode_fns
    
    else:
        decode_fns = {
            # "local_text_decode": {
            #                     "key": 'txt', 
            #                     "drop_label_ratio": config.drop_label_ratio,
            #                 },
            "local_json_decode": {
                                "key": 'json', 
                                "drop_label_ratio": config.drop_label_ratio,
                                "dp_name": None
                            },
            "local_image_decode": {
                                "key": ['jpg', 'webp'], 
                                "aspect_ratio": [w/h for h, w in config.img_aspect_size], 
                                "aspect_size": config.img_aspect_size
                            },
        }
        if hasattr(config, 'vid_aspect_size'):
                decode_fns.update({"local_video_decode": {
                                "key": 'mp4', 
                                "accepted_num_frames": config.accepted_num_frames, 
                                "aspect_ratio": [w/h for h, w in config.vid_aspect_size], 
                                "aspect_size": config.vid_aspect_size,
                                "fps_sample_freq": config.fps_sample_freq
                            },
                })

    return decode_fns