PYTHON ?= python
HF_MODEL_DIR ?= ./model_hf
MLX_MODEL_DIR ?= ./model_mlx
IMAGE ?= ./test_ocr.png
OUTPUT ?= ./output_mlx_make
PROMPT ?= <image>document parsing.
MAX_TOKENS ?= 1024
IMAGE_SIZE ?= 640
BASE_SIZE ?= 1024
CROP_BATCH_SIZE ?= 2
DPI ?= 170
LIMIT ?= 13
BENCH_OUTPUT ?= ./benchmark_papers/make_benchmark

.PHONY: help install download-model convert-model pull-model mlx-info verify smoke smoke-base ocr bench-smoke bench-papers clean-pyc

help:
	@echo "Unlimited-OCR MLX workflow"
	@echo ""
	@echo "Setup/model:"
	@echo "  make install                         Install Python requirements"
	@echo "  make download-model                  Download HF model into $(HF_MODEL_DIR)"
	@echo "  make convert-model                   Convert HF weights into $(MLX_MODEL_DIR)"
	@echo "  make pull-model                      download-model + convert-model"
	@echo ""
	@echo "Run/verify:"
	@echo "  make mlx-info                        Prove MLX runtime/device"
	@echo "  make verify                          py_compile + unit tests"
	@echo "  make smoke                           MLX crop/gundam smoke OCR"
	@echo "  make smoke-base                      MLX no-crop/base smoke OCR"
	@echo "  make ocr IMAGE=path.png OUTPUT=dir   MLX crop/gundam OCR"
	@echo ""
	@echo "Benchmarks:"
	@echo "  make bench-smoke                     1-page real-paper benchmark"
	@echo "  make bench-papers LIMIT=13 MAX_TOKENS=512 BENCH_OUTPUT=dir"

install:
	$(PYTHON) -m pip install -r requirements.txt

download-model:
	$(PYTHON) scripts/download_model.py --output-dir $(HF_MODEL_DIR)

convert-model:
	$(PYTHON) scripts/convert_weights.py --input-dir $(HF_MODEL_DIR) --output-dir $(MLX_MODEL_DIR)

pull-model: download-model convert-model

mlx-info:
	$(PYTHON) -c "import mlx, mlx.core as mx; print('mlx version:', getattr(mlx, '__version__', 'unknown')); print('default_device:', mx.default_device()); a=mx.ones((1024,1024)); b=a@a; mx.eval(b); print('matmul_sum:', float(mx.sum(b)))"

verify:
	$(PYTHON) -m py_compile generate.py run_mps.py scripts/convert_weights.py scripts/download_model.py scripts/benchmark_mlx_papers.py models/model.py models/language.py models/vision.py tests/test_run_mps.py tests/test_generate_crop.py
	$(PYTHON) -m unittest tests.test_run_mps tests.test_generate_crop

smoke:
	$(PYTHON) generate.py --model-dir $(MLX_MODEL_DIR) --tokenizer-dir $(HF_MODEL_DIR) --image ./test_ocr.png --output ./output_mlx_make_smoke --max-tokens 64 --crop-mode --base-size $(BASE_SIZE) --image-size $(IMAGE_SIZE) --crop-batch-size $(CROP_BATCH_SIZE)

smoke-base:
	$(PYTHON) generate.py --model-dir $(MLX_MODEL_DIR) --tokenizer-dir $(HF_MODEL_DIR) --image ./test_ocr2.png --output ./output_mlx_make_base --max-tokens 128 --no-crop --image-size 1024

ocr:
	$(PYTHON) generate.py --model-dir $(MLX_MODEL_DIR) --tokenizer-dir $(HF_MODEL_DIR) --image $(IMAGE) --output $(OUTPUT) --prompt '$(PROMPT)' --max-tokens $(MAX_TOKENS) --crop-mode --base-size $(BASE_SIZE) --image-size $(IMAGE_SIZE) --crop-batch-size $(CROP_BATCH_SIZE)

bench-smoke:
	$(PYTHON) scripts/benchmark_mlx_papers.py --limit 1 --max-tokens 64 --dpi 150 --output-dir ./benchmark_papers/make_smoke --crop-batch-size 1

bench-papers:
	$(PYTHON) scripts/benchmark_mlx_papers.py --limit $(LIMIT) --max-tokens $(MAX_TOKENS) --dpi $(DPI) --output-dir $(BENCH_OUTPUT) --crop-batch-size $(CROP_BATCH_SIZE)

clean-pyc:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete
