# Baidu Unlimited-OCR 本地部署

基于 MLX / PyTorch MPS 在 Apple Silicon 上本地运行百度 Unlimited-OCR 模型。

## 模型信息

- **架构**: DeepSeek V2 MoE (12层, 64专家/6激活) + CLIP-L + SAM ViT-B 双视觉编码器
- **大小**: ~6.67GB (bfloat16)
- **许可**: MIT
- **能力**: 文档解析、OCR、多页 PDF 解析

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

对于 PyTorch MPS 模式（推荐先用这个验证）:

```bash
pip install torch torchvision transformers Pillow pymupdf addict easydict einops psutil
```

### 2. 下载模型

```bash
python scripts/download_model.py --output-dir ./model_hf
```

默认使用 hf-mirror.com 镜像站。

### 3. 运行推理

#### 方式 A: PyTorch MPS（推荐，开箱即用）

```bash
# 单图 OCR (gundam 模式 - 高精度)
python run_mps.py --model-dir ./model_hf --image your_image.jpg

# 单图 OCR (base 模式)
python run_mps.py --model-dir ./model_hf --image your_image.jpg --image-size 1024 --no-crop

# PDF 解析
python run_mps.py --model-dir ./model_hf --pdf your_doc.pdf

# 自定义输出目录
python run_mps.py --model-dir ./model_hf --image test.png --output ./results
```

#### 方式 B: MLX（性能更优，需要转换权重）

```bash
# 转换权重
python scripts/convert_weights.py --input-dir ./model_hf --output-dir ./model_mlx

# 单图 OCR（默认 gundam / crop 高精度模式：base_size=1024, image_size=640）
python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image your_image.jpg --output ./output_mlx

# base / no-crop 模式
python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image your_image.jpg --output ./output_mlx_base --no-crop --image-size 1024
```


## Makefile 工作流

```bash
# 安装依赖
make install

# 拉取 HF 模型并转换为 MLX 权重
make pull-model

# 证明当前 MLX runtime/device
make mlx-info

# 编译和单测
make verify

# MLX 高精度 gundam/crop smoke
make smoke

# 跑自己的图片
make ocr IMAGE=your_image.png OUTPUT=./output_mlx MAX_TOKENS=1536

# 真实论文 benchmark
make bench-papers LIMIT=13 MAX_TOKENS=512 BENCH_OUTPUT=./benchmark_papers/full_13
```

注意：`model_hf/`、`model_mlx/`、`output*/`、`benchmark_papers/` 都是本地生成物，不进 git。

## 项目结构

```
baidu-ocr/
├── README.md
├── requirements.txt
├── run_mps.py              # PyTorch MPS 推理 (推荐)
├── generate.py             # MLX 推理入口
├── models/
│   ├── __init__.py
│   ├── model.py            # MLX 主模型
│   ├── vision.py           # MLX 视觉编码器 (SAM + CLIP)
│   └── language.py         # MLX 语言模型 (DeepSeek V2 MoE)
└── scripts/
    ├── download_model.py   # 模型下载
    └── convert_weights.py  # 权重转换 (HF → MLX)
```

## 推理模式

| 模式 | image_size | base_size | crop_mode | 适用场景 |
|------|-----------|-----------|-----------|---------|
| gundam / MLX 默认 | 640 | 1024 | True | 高精度单图，自动局部裁剪 |
| base | 1024 | 1024 | False | 通用单图，全局视图 |
| multi | 1024 | - | False | 多页/PDF |

## 提示词

- `<image>document parsing.` - 文档完整解析（默认）
- `<image>Multi page parsing.` - 多页解析
- `<image>Extract the text in the image.` - 纯文本提取

## 内存需求

- 模型: ~6.67GB
- 推荐: 16GB+ 统一内存的 Apple Silicon Mac
- 8GB 机器可用 float16 但可能较慢

## 注意事项

1. **网络**: 下载脚本默认使用 hf-mirror.com 镜像，无需 VPN
2. **MPS 限制**: PyTorch MPS 使用 float16 (不支持 bfloat16)，精度略有差异
3. **MLX 模式**: 需要先完成权重转换；当前单图 gundam/crop 高精度路径已迁移并验证
4. **首次运行**: 模型加载需要一定时间，后续可考虑量化加速

## 许可证

- 本仓库代码：MIT
- 基础模型：`baidu/Unlimited-OCR`（MIT）
- 部分实现参考了 `lm-sys/FastChat` 与 Hugging Face 远程代码，保留了原始出处说明
