"""Run Unlimited-OCR locally with PyTorch MPS (Apple Silicon GPU).

This is the more reliable path: it uses the original model code with
Apple's Metal Performance Shaders backend for GPU acceleration.
"""

import argparse
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModel


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("Warning: MPS not available, falling back to CPU")
    return torch.device("cpu")


def resolve_runtime_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    """Pick a safe runtime dtype for the current device."""
    requested = requested.lower()
    if requested != "auto":
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if requested not in mapping:
            raise ValueError(f"Unsupported dtype: {requested}")
        return mapping[requested]

    if device.type == "mps":
        return torch.float16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def patch_cuda_for_mps(device, enable_autocast: bool = False):
    """Monkey-patch .cuda() calls to use the target device instead.

    The original model code calls .cuda() directly. This patch redirects
    those calls to the MPS device (or CPU).
    Also makes torch.autocast("cuda") a no-op on non-CUDA devices so the
    model can run with explicit runtime dtypes.
    """
    original_cuda = torch.Tensor.cuda
    original_autocast = torch.autocast

    def _patched_cuda(self, *args, **kwargs):
        return self.to(device)

    class _PatchedAutocast:
        """Wraps torch.autocast to no-op for CUDA-only model code on MPS/CPU."""
        def __init__(self, device_type=None, *args, **kwargs):
            if device_type == "cuda":
                if enable_autocast and device.type == "cuda":
                    self._ctx = original_autocast("cuda", *args, **kwargs)
                else:
                    self._ctx = nullcontext()
                return
            self._ctx = original_autocast(device_type, *args, **kwargs)

        def __enter__(self):
            return self._ctx.__enter__()

        def __exit__(self, *args):
            return self._ctx.__exit__(*args)

    torch.Tensor.cuda = _patched_cuda
    torch.autocast = _PatchedAutocast

    # Also patch torch.cuda.is_available to return True
    # so model code paths that check for CUDA don't skip GPU logic
    original_cuda_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True

    return (original_cuda, original_autocast, original_cuda_available)


def restore_cuda(originals):
    original_cuda, original_autocast, original_cuda_available = originals
    torch.Tensor.cuda = original_cuda
    torch.autocast = original_autocast
    torch.cuda.is_available = original_cuda_available


def load_model(model_dir: str, device: torch.device, dtype_choice: str = "auto",
               enable_autocast: bool = False):
    """Load model and tokenizer."""
    print(f"Loading model from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    dtype = resolve_runtime_dtype(device, dtype_choice)
    model = AutoModel.from_pretrained(
        model_dir,
        trust_remote_code=True,
        use_safetensors=True,
        dtype=dtype,
    )
    model = model.eval().to(device)
    if hasattr(model, "config"):
        model.config._runtime_dtype = dtype
        model.config._disable_runtime_autocast = not enable_autocast or device.type != "cuda"
        model.config._autocast_device_type = device.type
    print(f"Model loaded on {device} ({dtype}, autocast={'on' if enable_autocast and device.type == 'cuda' else 'off'})")
    return model, tokenizer


def run_ocr_single(model_dir: str, image_path: str, prompt: str = "<image>document parsing.",
                   output_path: str = "./output", image_size: int = 640,
                   base_size: int = 1024, crop_mode: bool = True,
                   max_length: int = 32768, no_repeat_ngram_size: int = 35,
                   ngram_window: int = 128, dtype_choice: str = "auto",
                   enable_autocast: bool = False, max_new_tokens: int = 1024):
    """Run OCR on a single image."""
    device = get_device()
    print(f"Device: {device}")

    model, tokenizer = load_model(model_dir, device, dtype_choice=dtype_choice,
                                  enable_autocast=enable_autocast)

    # Patch .cuda() and autocast to redirect to our device
    originals = patch_cuda_for_mps(device, enable_autocast=enable_autocast)

    print(f"Processing: {image_path}")
    start = time.time()

    try:
        model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=output_path,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            max_length=max_length,
            no_repeat_ngram_size=no_repeat_ngram_size,
            ngram_window=ngram_window,
            max_new_tokens=max_new_tokens,
            save_results=True,
        )
    finally:
        restore_cuda(originals)

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Results saved to: {output_path}/result.md")


def run_ocr_pdf(model_dir: str, pdf_path: str, output_path: str = "./output",
                image_size: int = 1024, max_length: int = 32768,
                no_repeat_ngram_size: int = 35, ngram_window: int = 1024,
                dpi: int = 300, dtype_choice: str = "auto",
                enable_autocast: bool = False, max_new_tokens: int = 1024):
    """Run OCR on a PDF file."""
    import tempfile
    try:
        import fitz
    except ImportError:
        print("Error: pymupdf required for PDF support. Install with: pip install pymupdf")
        sys.exit(1)

    device = get_device()
    print(f"Device: {device}")

    model, tokenizer = load_model(model_dir, device, dtype_choice=dtype_choice,
                                  enable_autocast=enable_autocast)
    originals = patch_cuda_for_mps(device, enable_autocast=enable_autocast)

    # Convert PDF to images
    print(f"Converting PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    image_paths = []
    for i, page in enumerate(doc):
        out = os.path.join(tmp_dir, f"page_{i+1:04d}.png")
        page.get_pixmap(matrix=mat).save(out)
        image_paths.append(out)
    doc.close()
    print(f"Converted {len(image_paths)} pages")

    start = time.time()

    try:
        model.infer_multi(
            tokenizer,
            prompt="<image>Multi page parsing.",
            image_files=image_paths,
            output_path=output_path,
            image_size=image_size,
            max_length=max_length,
            no_repeat_ngram_size=no_repeat_ngram_size,
            ngram_window=ngram_window,
            max_new_tokens=max_new_tokens,
            save_results=True,
        )
    finally:
        restore_cuda(originals)

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Results saved to: {output_path}/result.md")


def main():
    parser = argparse.ArgumentParser(description="Unlimited-OCR Local Inference (PyTorch MPS)")
    parser.add_argument("--model-dir", type=str, default="./model_hf",
                        help="Path to downloaded model")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to input image")
    parser.add_argument("--pdf", type=str, default=None,
                        help="Path to input PDF")
    parser.add_argument("--prompt", type=str, default="<image>document parsing.",
                        help="OCR prompt")
    parser.add_argument("--output", type=str, default="./output",
                        help="Output directory")
    parser.add_argument("--image-size", type=int, default=640,
                        help="Image crop size (640 for gundam mode)")
    parser.add_argument("--base-size", type=int, default=1024,
                        help="Base image size")
    parser.add_argument("--no-crop", action="store_true",
                        help="Disable crop mode")
    parser.add_argument("--max-length", type=int, default=32768,
                        help="Maximum generation length")
    parser.add_argument("--max-new-tokens", type=int, default=1024,
                        help="Maximum number of new tokens to generate")
    parser.add_argument("--dtype", type=str, default="auto",
                        choices=["auto", "float16", "bfloat16", "float32"],
                        help="Runtime dtype (auto = float16 on MPS, float32 on CPU)")
    parser.add_argument("--autocast", action="store_true",
                        help="Enable autocast only on CUDA; no-op on MPS/CPU")
    parser.add_argument("--dpi", type=int, default=300,
                        help="DPI for PDF rendering")
    args = parser.parse_args()

    if args.pdf:
        run_ocr_pdf(
            model_dir=args.model_dir,
            pdf_path=args.pdf,
            output_path=args.output,
            max_length=args.max_length,
            dpi=args.dpi,
            dtype_choice=args.dtype,
            enable_autocast=args.autocast,
            max_new_tokens=args.max_new_tokens,
        )
    elif args.image:
        run_ocr_single(
            model_dir=args.model_dir,
            image_path=args.image,
            prompt=args.prompt,
            output_path=args.output,
            image_size=args.image_size,
            base_size=args.base_size,
            crop_mode=not args.no_crop,
            max_length=args.max_length,
            dtype_choice=args.dtype,
            enable_autocast=args.autocast,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        parser.error("Either --image or --pdf is required")


if __name__ == "__main__":
    main()
