import lmdb
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import io
import os
from typing import Optional, Tuple, Any, Callable
import torchvision.transforms as transforms
import random
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import IterableDataset, Dataset
import six
from torchvision.transforms.functional import InterpolationMode
import torchvision.transforms.functional as F
import torch.nn as nn



class ImageNetLMDBDataset(Dataset):
    """
    用于读取LMDB格式ImageNet数据的PyTorch数据集类
    """
    
    def __init__(
        self, 
        lmdb_path: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None
    ):
        """
        初始化ImageNet LMDB数据集
        
        Args:
            lmdb_path: LMDB数据库路径
            transform: 图像变换函数
            target_transform: 标签变换函数
        """
        self.lmdb_path = lmdb_path
        self.transform = transform
        self.target_transform = target_transform
        
        # 检查LMDB路径是否存在
        if not os.path.exists(lmdb_path):
            raise FileNotFoundError(f"LMDB路径不存在: {lmdb_path}")
        
        # 打开LMDB环境
        self.env = lmdb.open(
            lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False
        )
        
        # 获取数据集长度
        with self.env.begin(write=False) as txn:
            self.length = self._get_dataset_length(txn)
        
        print(f"成功加载LMDB数据集: {lmdb_path}")
        print(f"数据集大小: {self.length}")
    
    def _get_dataset_length(self, txn) -> int:
        """获取数据集长度"""
        try:
            # 尝试获取预存储的长度
            length_data = txn.get(b'__len__')
            if length_data:
                return int.from_bytes(length_data, byteorder='little')
            
            # 如果没有预存储长度，遍历计算
            count = 0
            cursor = txn.cursor()
            for key, _ in cursor:
                if not key.startswith(b'__'):
                    count += 1
            return count
        except Exception as e:
            print(f"获取数据集长度失败: {e}")
            return 0
    
    def __len__(self) -> int:
        return 500000
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        获取指定索引的样本
        
        Args:
            index: 样本索引
            
        Returns:
            (image_tensor, label) 元组
        """
        if index < 0 or index >= self.length:
            raise IndexError(f"索引 {index} 超出范围 [0, {self.length})")
        
        with self.env.begin(write=False) as txn:
            # 尝试不同的键格式
            # possible_keys = [
            #     f'{index:08d}'.encode(),     # 8位数字格式: 00000001
            #     f'{index:06d}'.encode(),     # 6位数字格式: 000001
            #     f'{index}'.encode(),         # 直接数字格式: 1
            #     f'image_{index}'.encode(),   # image_前缀: image_1
            #     f'data_{index}'.encode(),    # data_前缀: data_1
            # ]
            
            # sample_data = None
            # for key in possible_keys:
            #     sample_data = txn.get(key)
            #     if sample_data is not None:
            #         break
            
            key = f'{index:08d}'.encode()
            sample_data = txn.get(key)
            
            if sample_data is None:
                raise KeyError(f"无法找到索引 {index} 对应的数据")
            
            # 解析样本数据
            image, label = self._parse_sample(sample_data)
            
            # 应用变换
            if self.transform is not None:
                image = self.transform(image)
            
            if self.target_transform is not None:
                label = self.target_transform(label)
            
            return {
                'mp4': image.unsqueeze(0),  # 添加一个维度以匹配模型输入
                'txt': f"a photo of {label}" if random.random() < 0.9 else ""
            }
    
    def _parse_sample(self, data: bytes) -> Tuple[Image.Image, int]:
        sample = pickle.loads(data)
        image_data, label = sample['image'], sample['label']
        
        # 如果图像数据是字节，转换为PIL图像
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data)).convert('RGB')
        elif isinstance(image_data, Image.Image):
            image = image_data.convert('RGB')
        elif isinstance(image_data, np.ndarray):
            image = Image.fromarray(image_data).convert('RGB')
        else:
            raise ValueError(f"不支持的图像数据类型: {type(image_data)}")
        
        return image, label
                

def get_imagenet_transforms(is_training: bool = True, image_size: int = 224):
    """
    获取ImageNet数据预处理变换
    
    Args:
        is_training: 是否为训练模式
        image_size: 图像尺寸
        
    Returns:
        torchvision.transforms.Compose对象
    """
    if is_training:
        # 训练时的数据增强
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],  # ImageNet均值
                std=[0.5, 0.5, 0.5]    # ImageNet标准差
            )
        ])
    else:
        # 验证/测试时的预处理
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=0.5,
                std=0.5
            )
        ])
    
    return transform


def create_imagenet_dataloader(
    lmdb_path: str = "/pfs/tmp/imagenet/imagenet_train.lmdb",
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    is_training: bool = True,
    image_size: int = 224,
    pin_memory: bool = True, 
    seed: int = 42,
) -> DataLoader:
    """
    创建ImageNet LMDB数据加载器
    
    Args:
        lmdb_path: LMDB数据库路径
        batch_size: 批次大小
        num_workers: 工作进程数
        shuffle: 是否打乱数据
        is_training: 是否为训练模式
        image_size: 图像尺寸
        pin_memory: 是否固定内存
        
    Returns:
        PyTorch DataLoader对象
    """
    # 获取数据变换
    
    # 创建数据集
    dataset = ImageNetDataset(
        lmdb_path=lmdb_path,
        image_size=image_size
    )
    
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),  # 总进程数
        rank=dist.get_rank(),                # 当前进程rank
        shuffle=shuffle,
        drop_last=True,
        seed=seed if seed is not None else 0
    )
    
    # 创建DataLoader
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        shuffle=False,  # 重要：使用sampler时必须为False
    )
    
    print(f"创建DataLoader成功:")
    print(f"  - 数据集大小: {len(dataset)}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 工作进程数: {num_workers}")
    print(f"  - 批次数量: {len(dataloader)}")
    
    return dataloader, sampler


class ResizeCenterCrop(nn.Module):
    def __init__(self, size, interpolation=InterpolationMode.BILINEAR):
        super().__init__()
        
        self.size = size
        self.interpolation = interpolation

    def resize_to_desired_aspect_ratio(self, video, aspect_size, random_shift=False):
        """
            video: tensor
            aspect_size: a tuple or list of desired aspect_sizes, processing like SDXL
            random_shift: whether random crop_coords_top_left
            
            crop the image to desired aspect ratio and resize to the specific (width, height)
        """
        ## video is in shape [f, c, h, w]
        height, width = video.shape[-2:]
            
        # # resize
        aspect_ratio_fact = width / height

        target_size_height, target_size_width = aspect_size
        
        if aspect_ratio_fact < target_size_width/target_size_height:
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

        return (height_scale, width_scale), top, left, target_size_height, target_size_width

    def forward(self, video):
        """
        Args:
            img (Image or video Tensor): Image to be scaled.

        Returns:
            Image or video Tensor: Rescaled image.
        """
        size, top, left, target_size_height, target_size_width = self.resize_to_desired_aspect_ratio(video[0], self.size, random_shift=False)
        
        if video.ndim == 3:
            video = F.resize(video.contiguous(), size, self.interpolation)
            video = F.crop(video.contiguous(), top, left, target_size_height, target_size_width)
        else:
            video = torch.stack([F.resize(img.contiguous(), size, self.interpolation) for img in video])
            video = torch.stack([F.crop(img.contiguous(), top, left, target_size_height, target_size_width) for img in video])
        return video



class ImageNetDataset(Dataset):
    """Lmdb ImageNet dataset."""

    def __init__(self, lmdb_path="/pfs/tmp/imagenet/imagenet_train.lmdb", image_size=256):
        super(ImageNetDataset, self).__init__()        
        self.height = image_size
        self.width = image_size

        
        self.transform = transforms.Compose([
                                transforms.ToTensor(),
                                ResizeCenterCrop((self.height, self.width)),
                                transforms.Normalize(
                                    mean=[0.5, 0.5, 0.5],
                                    std=[0.5, 0.5, 0.5]),
                            ])
        import lmdb
        self.env = lmdb.open(lmdb_path, max_readers=1024, readonly=True, lock=False,
                             readahead=False, meminit=False)
        
        with self.env.begin(write=False) as txn:
            self.length = txn.stat()['entries']
            # if self.split == 'training':
            #     assert self.length == 1281169; "imagenet dataset is not full"

    def __getitem__(self, index):
        with self.env.begin(write=False) as txn:
            key = f'{index:08d}'.encode()
            serialized_str = txn.get(key)

        unpacked = pickle.loads(serialized_str)
        # load img
        imgbuf = unpacked['image']
        buf = six.BytesIO()
        buf.write(imgbuf)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')

        # load label
        target = unpacked['label']

        if self.transform is not None:
            img = self.transform(img)

        return {'mp4': img, 'label': target, 'index': index}

    def __len__(self):
        return 500000


class InfiniteDataloader(IterableDataset):
    """
        Wrap torch Map-style dataloader into Iterable-style dataloader
    """
    def __init__(self, batch_size, num_workers, image_size, shuffle=True, seed=42):
        super().__init__()
        self.dataloader, self.sampler = create_imagenet_dataloader(
            lmdb_path="/pfs/tmp/imagenet/imagenet_train.lmdb",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            is_training=True,
            image_size=image_size,
            pin_memory=False,
            seed=seed
        )
        self.generator = self.get_generator()
        self.epoch = 0

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.generator)

    def get_generator(self):
        while True:
            self.sampler.set_epoch(self.epoch)
        
            for batch_idx, batch in enumerate(self.dataloader):
                yield batch
            
            print(f"finished training epoch: {self.epoch}")
            self.epoch += 1
          
          
def test_dataloader(dataloader: DataLoader, num_batches: int = 3):
    """
    测试数据加载器
    
    Args:
        dataloader: 数据加载器
        num_batches: 测试的批次数量
    """
    print(f"\n开始测试DataLoader (测试{num_batches}个批次)...")
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx >= num_batches:
            break
            
        print(f"批次 {batch_idx + 1}:")
        print(f"  - 图像张量形状: {images.shape}")
        print(f"  - 图像数据类型: {images.dtype}")
        print(f"  - 图像值范围: [{images.min().item():.3f}, {images.max().item():.3f}]")
        print(f"  - 标签形状: {labels.shape}")
        print(f"  - 标签示例: {labels[:min(10, len(labels))].tolist()}")
        print()


if __name__ == "__main__":
    # 示例用法
    lmdb_path = "/pfs/tmp/imagenet/imagenet_train.lmdb"
    
    try:
        print("=== 创建训练DataLoader ===")
        train_dataloader = create_imagenet_dataloader(
            lmdb_path=lmdb_path,
            batch_size=32,
            num_workers=4,
            shuffle=True,
            is_training=True,
            image_size=224
        )
        
        # 测试数据加载器
        test_dataloader(train_dataloader, num_batches=2)
        
        print("\n=== 创建验证DataLoader ===")
        val_dataloader = create_imagenet_dataloader(
            lmdb_path=lmdb_path,
            batch_size=64,
            num_workers=2,
            shuffle=False,
            is_training=False,
            image_size=224
        )
        
        # 测试验证数据加载器
        test_dataloader(val_dataloader, num_batches=1)
        
        print("\n=== 数据加载器创建成功! ===")
        
    except Exception as e:
        print(f"创建数据加载器失败: {e}")
        print("请确保:")
        print("1. LMDB路径存在且可访问")
        print("2. 已安装必要的依赖包: torch, torchvision, lmdb, pillow, numpy")
        print("3. LMDB数据格式正确")