# VLMEvalKit

VLMEvalKit 是一个功能强大的评估框架，支持多种视觉语言模型和数据集的评测。本项目基于 [open-compass/VLMEvalKit](https://github.com/open-compass/VLMEvalKit) 开发。

## 支持的模型和数据集

- **支持的数据集**：[查看完整列表](https://aicarrier.feishu.cn/wiki/Qp7wwSzQ9iK1Y6kNUJVcr6zTnPe?table=tblsdEpLieDoCxtb&view=vewa8sGZrY)
- **支持的模型**：[查看完整列表](https://aicarrier.feishu.cn/wiki/Qp7wwSzQ9iK1Y6kNUJVcr6zTnPe?table=tblJo6rH8ihmuLmB&view=vewIUbWice)

## 快速开始
                     
### 使用现有的conda环境

请将经conda-pack的压缩包`/pfs/shared_eval/envs/eval.tar.gz`解压到自己的目录后使用。

Approch 1: 直接解压到conda环境中
```bash
CONDA_ENV_DIR=/path/to/your/conda/env/dir # e.g.:/pfs/jianhuiliu/miniconda3/envs
tar xzvf /pfs/shared_eval/envs/eval.tar.gz -C $CONDA_ENV_DIR
source ~/.bashrc
conda info --envs # 查看是否有环境
conda activate eval
```

Approch 2: 解压到任意路径，直接使用
```bash
WORK_DIR=/path/to/your/work/dir
cd $WORK_DIR
mkdir eval
tar xzvf /pfs/shared_eval/envs/eval.tar.gz -C eval/
source eval/bin/activate
conda-unpack

# 退出环境
source eval/bin/deactivate
```
### 使用现有模型和数据集

如果你想使用已经集成的模型和数据集，请参考 [eval.md](https://xingyun-devops.jdcloud.com/codingRoot/multi-modal/VLMEval/blob/master/eval.md) 获取详细的评估指南。

## 集成自定义模型

### 1. 实现模型推理接口

在 `vlmeval/vlm` 目录下创建你的模型文件（例如 `my_model.py`），并实现继承自 `BaseModel` 的类：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
from .base import BaseModel
from ..smp import isimg, listinstr
from ..dataset import DATASET_TYPE

class MyCustomModel(BaseModel):
    
    INSTALL_REQ = False
    INTERLEAVE = True

    def __init__(self, model_path='path/to/your/model', **kwargs):
        assert model_path is not None
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            device_map='cuda', 
            trust_remote_code=True
        ).eval()
        torch.cuda.empty_cache()
        self.kwargs = kwargs
        if self.kwargs:
            warnings.warn(f'Following kwargs received: {self.kwargs}, will use as generation config.')

    def build_history(self, message):
        """构建对话历史"""
        def concat_tilist(tilist):
            image_cnt = 1
            prompt = ''
            for item in tilist:
                if item['type'] == 'text':
                    prompt += item['value']
                elif item['type'] == 'image':
                    prompt += f"Picture {image_cnt}: <img>{item['value']}</img>\n"
                    image_cnt += 1
            return prompt

        assert len(message) % 2 == 0
        hist = []
        for i in range(len(message) // 2):
            m1, m2 = message[2 * i], message[2 * i + 1]
            assert m1['role'] == 'user' and m2['role'] == 'assistant'
            hist.append((concat_tilist(m1['content']), concat_tilist(m2['content'])))
        return hist

    def generate_inner(self, message, dataset=None):
        """核心推理方法 - 必须实现"""
        # 将消息格式转换为模型需要的格式
        vl_list = [
            {'image': s['value']} if s['type'] == 'image' else {'text': s['value']} 
            for s in message
        ]
        
        # 使用你的模型进行推理
        query = self.tokenizer.from_list_format(vl_list)
        response, _ = self.model.chat(
            self.tokenizer, 
            query=query, 
            history=None, 
            **self.kwargs
        )
        return response

    def chat_inner(self, message, dataset=None):
        """支持多轮对话的推理方法"""
        assert len(message) % 2 == 1 and message[-1]['role'] == 'user'
        history = self.build_history(message[:-1])
        
        vl_list = [
            {'image': s['value']} if s['type'] == 'image' else {'text': s['value']}
            for s in message[-1]['content']
        ]
        
        query = self.tokenizer.from_list_format(vl_list)
        response, _ = self.model.chat(
            self.tokenizer, 
            query=query, 
            history=history, 
            **self.kwargs
        )
        return response
```

### 2. 消息格式

输入的 `message` 参数格式如下：

```python
[
    dict(type='image', value='path/to/image.jpg'),
    dict(type='text', value='What is in this image?')
]
```

### 3. 注册模型

在 `vlmeval/vlm/__init__.py` 中导入你的模型：

```python
from .my_model import MyCustomModel
```

### 4. 配置模型

在配置文件中添加你的模型：

```python
custom_series = {
    'my-model-7B': partial(
        MyCustomModel,
        model_path='path/to/your/model',  # 可以是本地路径或 HuggingFace 模型名
        # 其他模型特定参数
    ),
}
```

然后在`vlmeval/vlm/__init__.py`  `model_groups` 中添加 `custom_series`，就可以使用 `--model my-model-7B` 来调用你的模型。

## 配置系统

### 基础用法

使用命令行参数直接指定模型和数据集：

```bash
python run.py --model your-model --data your-dataset
```

### 高级配置

为了更灵活的配置，你可以使用 JSON 配置文件：

```json
{
    "model": {
        "GPT4o_High_Temp": {
            "class": "GPT4V",
            "model": "gpt-4o-2024-08-06",
            "temperature": 0,
            "img_detail": "high"
        },
        "GPT4o_Low_Temp": {
            "class": "GPT4V",
            "model": "gpt-4o-2024-08-06",
            "temperature": 1.0,
            "img_detail": "low"
        },
        "GPT4o_Default": {}  // 使用预定义配置
    },
    "data": {
        "MME-RealWorld-Lite": {
            "class": "MMERealWorld",
            "dataset": "MME-RealWorld-Lite"
        },
        "MMBench_Custom": {
            "class": "ImageMCQDataset",
            "dataset": "MMBench_DEV_EN_V11"
        },
        "Video-MME_Custom": {
            "class": "VideoMME",
            "dataset": "Video-MME",
            "nframe": 16,
            "use_subtitle": true
        }
    }
}
```

使用配置文件运行评估：

```bash
python run.py --config config.json
```

### 配置说明

#### 模型配置（model）

- `class`: 模型类名，应该是在 `vlmeval/vlm/__init__.py` 或 `vlmeval/api/__init__.py` 中定义的类
- 其他参数: 模型特定的参数，请参考对应模型类的定义
- 快捷方式: 可以使用 `vlmeval/config.py` 中预定义的模型名作为快捷方式

#### 数据集配置（data）

- `class`: 数据集类名，应该在 `vlmeval/dataset/__init__.py` 中定义
- `dataset`: 数据集名称（通常为必需参数）
- 其他参数: 数据集特定参数，如视频数据集的 `nframe` 或 `fps`
- 快捷方式: 可以使用预定义的数据集配置作为快捷方式

### 输出文件

评估结果将保存在工作目录下，格式为：
```
$WORK_DIR/{MODEL_NAME}/{MODEL_NAME}_{DATASET_NAME}_*
```

例如：
- `$WORK_DIR/GPT4o_High_Temp/GPT4o_High_Temp_MME-RealWorld-Lite_*`
- `$WORK_DIR/GPT4o_Low_Temp/GPT4o_Low_Temp_MMBench_Custom_*`

## 开发指南

### 关键接口

- `generate_inner()`: 核心推理方法，必须实现
- `chat_inner()`: 多轮对话推理方法，可选实现
- `build_history()`: 构建对话历史的辅助方法
