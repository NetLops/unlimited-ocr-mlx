# Unlimited-OCR 本地部署交接文档

## 项目目标

在 Apple Silicon (MPS) 上本地运行百度 Unlimited-OCR 模型进行 OCR 推理。

模型来源: https://huggingface.co/baidu/Unlimited-OCR

## 当前状态: 模型可加载并运行，但输出质量有问题

模型成功加载到 MPS 设备，推理流程能跑通（不报错），但生成的文本是重复垃圾内容。核心问题是 MPS 后端与模型的数值计算存在兼容性问题。

---

## 环境配置

### 系统要求
- macOS (Apple Silicon, M系列芯片)
- Conda (miniconda/anaconda)
- aria2c (可选, 加速下载)

### 创建环境
```bash
conda env create -f environment.yml
conda activate unlimited-ocr
```

### 关键依赖版本 (重要!)
```
python=3.12
torch>=2.10.0        # 需要 2.10+ 才支持 MPS bfloat16
transformers==4.57.1 # 必须用 4.57.x, 不能用 5.x (API不兼容)
mlx>=0.22.0
safetensors>=0.4.0
```

**注意**: transformers 5.x 移除了 `is_torch_fx_available` 等接口，与模型代码不兼容。如果环境中是 5.x 需要降级:
```bash
pip install transformers==4.57.1
```

---

## 项目结构

```
baidu-ocr/
├── run_mps.py                  # 主推理脚本 (PyTorch MPS)
├── run.sh                      # 便捷启动脚本
├── generate.py                 # MLX 推理入口 (未完成)
├── environment.yml             # Conda 环境定义
├── requirements.txt            # pip 依赖
├── test_ocr.png                # 测试图片 (400x200, 简单文字)
├── test_ocr2.png               # 测试图片 (800x400, 中英文)
├── model_hf/                   # 下载的模型权重
│   ├── config.json             # 已修补 (添加 pad_token_id 等)
│   ├── modeling_deepseekv2.py  # 已修补 (is_torch_fx_available)
│   ├── modeling_unlimitedocr.py
│   ├── deepencoder.py
│   ├── model-00001-of-000001.safetensors  # 6.2GB
│   ├── tokenizer.json
│   └── ...
├── models/                     # MLX 模型定义 (未启用)
│   ├── vision.py
│   ├── language.py
│   └── model.py
├── scripts/
│   ├── download_model.py       # 模型下载 (aria2c/curl, hf-mirror.com)
│   └── convert_weights.py      # HF→MLX 权重转换
└── output/                     # OCR 输出目录
```

---

## 已完成的工作

### 1. 模型下载 ✅
- HuggingFace 直连不可用 (DNS 被污染到 31.13.96.193)
- 使用 hf-mirror.com 镜像下载
- aria2c 16线程并行, 速度从 700KB/s 提升到 9.8MB/s
- 所有文件已下载完毕 (6.2GB safetensors)

### 2. 环境搭建 ✅
- Conda 环境配置完成
- transformers 降级到 4.57.1

### 3. 模型兼容性修补 ✅

**model_hf/modeling_deepseekv2.py 第61行** - 修复 import:
```python
try:
    from transformers.utils.import_utils import is_torch_fx_available
except ImportError:
    def is_torch_fx_available():
        return False
```

**model_hf/config.json** - 添加缺失字段:
```json
"pad_token_id": 128815,
"attention_dropout": 0.0,
"hidden_act": "silu"
```

### 4. MPS 推理脚本 (run_mps.py) ✅ (部分)
- Monkey-patch `Tensor.cuda()` → `Tensor.to(mps)`
- Monkey-patch `torch.autocast("cuda")` → `torch.autocast("mps")`
- Monkey-patch `torch.cuda.is_available()` → `True`
- 模型加载 bfloat16, 成功移到 MPS 设备
- 推理流程跑通，无报错

### 5. MLX 路径 (未完成)
- models/ 下有 MLX 模型定义 (vision.py, language.py, model.py)
- scripts/convert_weights.py 可将 HF 权重转为 MLX 格式
- 这条路径未调试，作为备选方案

---

## 未解决的核心问题

### 问题: MPS 上生成内容为重复垃圾

**现象**:
```
输入: test_ocr2.png (包含 "百度无限OCR测试", "Hello World" 等文字)
输出: "1 度 .ellen Chart..." 然后陷入 "_ite_or_ite_or_" 的无限重复
```

模型能识别出第一个字 "度" (百度的度), 说明视觉编码器部分工作, 但语言模型生成很快退化。

**已排除的原因**:
- dtype 不匹配: 已统一为 bfloat16 ✅
- autocast 指向错误设备: 已改为 "mps" ✅
- 模型文件不完整: 6.2GB 大小正确 ✅
- transformers 版本不兼容: 已降级到 4.57.1 ✅

**最可能的原因**:

1. **MPS 数值精度问题** - DeepSeek V2 的 MLA (Multi-head Latent Attention) 和 MoE (Mixture of Experts) 在 MPS 上计算精度不足, 导致 softmax/attention score 退化

2. **MPS autocast 对 bfloat16 支持不完善** - `torch.autocast("mps", dtype=torch.bfloat16)` 可能并未正确对所有操作做类型转换

3. **某些特定 op 在 MPS 上行为异常** - 比如 RoPE 的 cos/sin 计算、einsum 操作、或 SDPA

**建议调试方向**:

1. **尝试 float32 推理** - 修改 `modeling_unlimitedocr.py` 中所有 `.to(torch.bfloat16)` 为 `.to(torch.float32)`, 并禁用 autocast (改为 no-op contextmanager), 看输出是否正确
   
2. **尝试纯 CPU 推理** - 速度很慢但可验证模型本身无问题:
   - 需要增大 `max_length` (输入 token 含大量 image tokens, 200 不够)
   - 预计需要 30+ 分钟

3. **逐层对比** - 在 CUDA 机器上跑一次, dump 中间层输出, 与 MPS 对比找出数值发散的层

4. **MLX 路径** - 完全绕过 PyTorch MPS, 用 Apple 原生 MLX:
   ```bash
   python scripts/convert_weights.py --input-dir ./model_hf --output-dir ./model_mlx
   python generate.py --model-dir ./model_mlx --image test_ocr2.png
   ```
   这条路径代码已写好但未调试。

---

## 快速启动命令

```bash
# 1. 激活环境
conda activate unlimited-ocr

# 2. 下载模型 (如果 model_hf/ 为空)
python scripts/download_model.py --output-dir ./model_hf

# 3. 运行 OCR (当前有输出质量问题)
python run_mps.py --model-dir ./model_hf --image test_ocr2.png --output ./output

# 4. 或用便捷脚本
./run.sh ocr test_ocr2.png
./run.sh pdf document.pdf
```

---

## 网络注意事项

- huggingface.co 在当前网络环境不可直连
- 设置环境变量使用镜像: `export HF_ENDPOINT=https://hf-mirror.com`
- download_model.py 已硬编码使用 hf-mirror.com
- transformers 的 `AutoModel.from_pretrained` 从本地 `model_hf/` 加载, 不需要网络

---

## 模型架构概要

- **参数量**: 3.34B
- **视觉编码器**: CLIP-L (24层, 1024维) + SAM ViT-B (12层, 768维)
- **投影层**: Linear 2048 → 1280
- **语言模型**: DeepSeek V2 MoE (64个专家, 每token激活6个, 2个共享专家)
- **注意力**: MLA (Multi-head Latent Attention) + RoPE + 滑动窗口
- **权重格式**: safetensors, bfloat16

---

## 2026-06-23 更新：MLX 路径已跑通 ✅

### 当前最终状态

- `model_hf -> model_mlx` 权重转换完成。
- MLX 模型可加载全部 **2710/2710** 个权重，带 key/shape 校验，无 missing / mismatch。
- MLX 视觉编码 + 语言生成完整链路已跑通。
- 相比 PyTorch/MPS 重复垃圾输出，MLX smoke 输出正常，能识别测试图文字。

### 关键修复

1. `scripts/convert_weights.py`
   - 改用 `safe_open(..., framework="pt")` 流式读取，绕过 numpy 不支持 bfloat16 的问题。
   - 仅对真正 Conv2d kernel 做 PyTorch `[out,in,kH,kW] -> MLX [out,kH,kW,in]` 转换，避免误转 `sam_model.pos_embed`。
   - 输出 `model_mlx/weights.0000.safetensors`、`weights.0001.safetensors` 和 `config.json`。

2. `models/language.py`
   - 修正 MoE `shared_experts` 维度：`moe_intermediate_size * n_shared_experts = 896 * 2 = 1792`，匹配 HF 权重。
   - 修正 MoE gate 行为：默认不归一化 top-k 权重，按 HF 的 `norm_topk_prob=False` / `routed_scaling_factor=1.0`。
   - 修正 MLX 0.31 下 `mx.where(mask)` 不支持单参的问题。

3. `models/vision.py`
   - 补齐 SAM decomposed relative position bias，实现与 HF `add_decomposed_rel_pos()` 对齐。
   - 增加 1D relative position embedding 线性插值。

4. `models/model.py`
   - 修正 MLX API：`array.broadcast_to(...)` 改为 `mx.broadcast_to(...)`。

5. `generate.py`
   - 分 shard 加载权重，使用 `strict=False`，并额外做完整 key/shape 校验，防止静默漏加载。
   - 修正 `mx.where(mask)` 兼容性。

6. `model_hf/modeling_unlimitedocr.py` / `model_hf/conversation.py`
   - 回退错误添加的 `unlimitedocr` prompt template。
   - 官方 HF 代码使用 `sft_format='plain'`，当前已恢复。

### 已验证命令

```bash
python -m py_compile generate.py run_mps.py scripts/convert_weights.py \
  models/model.py models/language.py models/vision.py \
  model_hf/modeling_unlimitedocr.py model_hf/conversation.py tests/test_run_mps.py

python -m unittest tests.test_run_mps

python scripts/convert_weights.py --input-dir ./model_hf --output-dir ./model_mlx

python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image ./test_ocr.png --output ./output_mlx_verify --max-tokens 64

python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image ./test_ocr2.png --output ./output_mlx_test2 --max-tokens 128
```

### 验证输出

`test_ocr.png`：

```text
<|det|>text [121, 252, 256, 309]<|/det|>Hello, OCR!
<|det|>text [120, 508, 241, 552]<|/det|>OCR
```

`test_ocr2.png`：

```text
<|det|>text [60, 304, 208, 333]<|/det|>Hello World! This is a test
<|det|>text [61, 476, 197, 504]<|/det|>1234567890 ABCDEFG
```

### 当前可用启动方式

```bash
# 如 model_mlx 不存在，先转换一次
python scripts/convert_weights.py --input-dir ./model_hf --output-dir ./model_mlx

# 运行 MLX OCR
python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image your_image.png --output ./output_mlx --max-tokens 1024
```

### 历史注意

- 下方 2026-06-23 晚间更新已完成 MLX 高精度 `gundam/crop` 迁移；此前“MLX 仅 base/global view”的说明已过期。
- PyTorch/MPS 路径仍可能重复退化；当前推荐优先使用 MLX。

---

## 2026-06-23 更新：MLX 高精度 gundam/crop 已完整迁移 ✅

### 当前最终状态

- `generate.py` 默认已切到 PyTorch HF `infer(..., crop_mode=True, base_size=1024, image_size=640)` 对应的高精度 gundam/crop 路径。
- 小图（宽高均 `<= image_size`）走 global-only：`1024` base view，特征/token 数 `273`。
- 大图自动 `dynamic_preprocess()` 切局部 crop，再按 HF 顺序拼接：
  - local crop features tiled + row newline
  - global/base features + row newline
  - `view_seperator`
- image token 构造已复刻 HF：
  - base/global token block
  - 若 crop ratio > 1，再追加 local crop token block
- 生成前强校验：
  - stitched image features 数量
  - image token mask 数量
  - 公式预期数量
  三者不一致会直接报错，避免静默错位。

### 本次改动

1. `generate.py`
   - 新增 `--image-size`、`--base-size`、`--crop-mode`、`--no-crop`、`--crop-batch-size`。
   - 新增 HF 对齐的 `prepare_image_tensors()`、`build_image_tokens()`、`expected_image_feature_count()`。
   - 支持 local crops 分批 vision encode，降低峰值内存。
   - 默认 CLI 即高精度 crop/gundam 模式；base 模式用 `--no-crop --image-size 1024`。

2. `models/model.py`
   - 新增 global-only 与 local-crop feature formatting。
   - crop 模式按 HF `modeling_unlimitedocr.py` 的 local→global→separator 顺序拼接。

3. `tests/test_generate_crop.py`
   - 覆盖 dynamic crop ratio、small image global-only、crop token count、BOS/mask 对齐、no-crop 1024 token count。

4. `README.md`
   - 更新 MLX gundam/crop 与 base/no-crop 启动命令。

### 已验证命令

```bash
python -m py_compile generate.py run_mps.py scripts/convert_weights.py \
  models/model.py models/language.py models/vision.py \
  model_hf/modeling_unlimitedocr.py model_hf/conversation.py \
  tests/test_run_mps.py tests/test_generate_crop.py

python -m unittest tests.test_run_mps tests.test_generate_crop

python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image ./test_ocr.png --output ./output_mlx_crop_smoke \
  --max-tokens 64 --crop-mode --base-size 1024 --image-size 640

python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image ./test_ocr2.png --output ./output_mlx_crop_test2 \
  --max-tokens 128 --crop-mode --base-size 1024 --image-size 640 \
  --crop-batch-size 2

python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image ./test_ocr2.png --output ./output_mlx_base_regression \
  --max-tokens 128 --no-crop --image-size 1024
```

### 验证输出

`test_ocr.png`（crop/gundam，小图 global-only，273 image tokens/features）：

```text
<|det|>text [121, 252, 256, 309]<|/det|>Hello, OCR!
<|det|>text [120, 508, 241, 552]<|/det|>OCR
```

`test_ocr2.png`（crop/gundam，`crop_shape=(2, 1)`，483 image tokens/features）：

```text
<|det|>text [60, 132, 126, 157]<|/det|>OC
<|det|>text [60, 304, 207, 333]<|/det|>Hello World! This is a test
<|det|>text [61, 476, 197, 504]<|/det|>1234567890 ABCDEFG
<|det|>text [60, 652, 156, 677]<|/det|>[Non-Text]
```

### 当前推荐启动方式

```bash
# 如 model_mlx 不存在，先转换一次
python scripts/convert_weights.py --input-dir ./model_hf --output-dir ./model_mlx

# MLX 高精度 gundam/crop（默认）
python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image your_image.png --output ./output_mlx --max-tokens 1024

# MLX base/no-crop 回归模式
python generate.py --model-dir ./model_mlx --tokenizer-dir ./model_hf \
  --image your_image.png --output ./output_mlx_base \
  --max-tokens 1024 --no-crop --image-size 1024
```
