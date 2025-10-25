# 进入 dpg 环境
conda activate dpg

# 1) 工具链与编译扩展的常见坑规避
python -m pip install -U "pip<24.1" "setuptools<70" "wheel<0.44" "cython<3" ninja

# 2)（可选）对齐 torchaudio 版本到 2.5.1（与 torch 2.5.1 匹配）
# 若已安装且匹配，可跳过
python -m pip install -U "torchaudio==2.5.1"

# 3) 基础科学栈（numpy 锁到 1.26.4：兼容性最好，且满足 librosa 0.10.x）
python -m pip install -U "numpy==1.26.4" pandas pillow tqdm accelerate

# 4) 视觉/视频栈
python -m pip install -U opencv-python "decord>=0.6.0" timm
# torchvision 你已有 0.20.1（与 torch 2.5.1 对齐）；若没有就装：
# python -m pip install -U "torchvision==0.20.1"

# 5) 文本/分词与小工具
python -m pip install -U "ftfy>=6.0.3" tokenizers tiktoken rapidfuzz unicodedata2 zhconv

# 6) 音频（librosa 固定到 0.10.1；soundfile 为语音 I/O）
python -m pip install -U "librosa==0.10.1" soundfile

# 7) ModelScope 放在前面，减少与 transformers 的拉扯
python -m pip install -U modelscope cloudpickle

# 8) HuggingFace 生态
# 为了最大兼容 ModelScope，这里将 transformers 固定到 4.36.2（实践中对 ModelScope/Diffusers兼容好）
python -m pip install -U "transformers==4.36.2" transformers_stream_generator diffusers safetensors

# 9) 评测相关固定
python -m pip install -U "rouge_score<=0.0.4"

# 10) taming-transformers（rom1504 维护版）
python -m pip install -U taming-transformers-rom1504

# 11) 安装 fairseq（用 GitHub 源码，避免 PyPI 源码缺文件/ninja 报错）
python -m pip uninstall -y fairseq || true
python -m pip install --no-build-isolation --no-cache-dir \
  "git+https://github.com/facebookresearch/fairseq@v0.12.2"

# 12) 快速自检（能 import 即基本 OK）
python - <<'PY'
import torch, torchvision, torchaudio
import numpy as np, pandas as pd, PIL, tqdm
import cv2, decord, timm
import ftfy, tokenizers, tiktoken, rapidfuzz, unicodedata2, zhconv
import librosa, soundfile
import transformers, diffusers, modelscope
import fairseq
import transformers_stream_generator
import rouge_score
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("torchaudio:", torchaudio.__version__)
print("numpy:", np.__version__)
print("transformers:", transformers.__version__)
print("diffusers:", diffusers.__version__)
print("modelscope:", modelscope.__version__)
print("fairseq:", fairseq.__version__)
print("ALL IMPORT OK")
PY
