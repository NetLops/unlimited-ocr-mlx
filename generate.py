"""Unlimited-OCR MLX Inference Script."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from PIL import Image, ImageOps

from models.model import UnlimitedOCRModel, DEFAULT_CONFIG


IMAGE_TOKEN_ID = 128815
BOS_ID = 0
EOS_ID = 1


def load_model(model_dir: str) -> Tuple[UnlimitedOCRModel, dict]:
    """Load MLX model from converted weights."""
    model_path = Path(model_dir)
    config_path = model_path / "config.json"

    with open(config_path) as f:
        config = json.load(f)

    model = UnlimitedOCRModel(config)
    param_shapes = {k: tuple(v.shape) for k, v in tree_flatten(model.parameters())}
    loaded_keys = set()

    # Load weights shard-by-shard to avoid keeping a second full 6GB copy in RAM.
    weight_files = config.get("weight_files", [])
    total_tensors = 0
    for wf in weight_files:
        wf_path = model_path / wf
        print(f"Loading {wf}...")
        shard = mx.load(str(wf_path))
        for key, value in shard.items():
            if key not in param_shapes:
                raise ValueError(f"Unexpected weight in {wf}: {key}")
            if tuple(value.shape) != param_shapes[key]:
                raise ValueError(
                    f"Shape mismatch for {key}: weight={tuple(value.shape)}, "
                    f"model={param_shapes[key]}"
                )
            loaded_keys.add(key)
        model.load_weights(list(shard.items()), strict=False)
        total_tensors += len(shard)
        mx.eval(model.parameters())

    missing = sorted(set(param_shapes) - loaded_keys)
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"Missing {len(missing)} weights; first missing: {preview}")

    mx.eval(model.parameters())
    print(f"Model loaded: {total_tensors} tensors")
    return model, config


def load_tokenizer(tokenizer_dir: str):
    """Load tokenizer from HF files."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    return tokenizer


def image_to_array(image: Image.Image) -> np.ndarray:
    """Apply HF BasicImageTransform: ToTensor + Normalize(mean=std=0.5)."""
    img_array = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    img_array = (img_array - 0.5) / 0.5
    return img_array


def image_to_tensor(image: Image.Image) -> mx.array:
    """Convert a PIL image to one MLX NHWC tensor without resizing/padding."""
    return mx.array(image_to_array(image)[None])  # [1, H, W, 3]


def preprocess_image(image: Image.Image, image_size: int = 1024) -> mx.array:
    """Pad to a square and preprocess a single image for the model."""
    image = image.convert("RGB")
    padded = ImageOps.pad(image, (image_size, image_size), color=(128, 128, 128))
    return image_to_tensor(padded)


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image: Image.Image, min_num=2, max_num=32, image_size=640):
    """Split image into crops based on aspect ratio."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    return processed_images, target_aspect_ratio


def prepare_image_tensors(
    image: Image.Image,
    *,
    crop_mode: bool = True,
    base_size: int = 1024,
    image_size: int = 640,
) -> Tuple[mx.array, Optional[mx.array], Tuple[int, int]]:
    """
    Mirror HF ``infer()`` image preparation.

    Returns:
        global_tensor: [1, base_size/image_size, base_size/image_size, 3]
        local_tensor:  [num_crops, image_size, image_size, 3] or None
        crop_shape:    (width_crop_num, height_crop_num)
    """
    image = image.convert("RGB")

    if crop_mode:
        if image.size[0] <= image_size and image.size[1] <= image_size:
            crops: List[Image.Image] = []
            crop_shape = (1, 1)
        else:
            crops, crop_shape = dynamic_preprocess(image, image_size=image_size)

        # HF gundam path always uses a base/global view padded to base_size.
        global_view = ImageOps.pad(image, (base_size, base_size), color=(128, 128, 128))
        global_tensor = image_to_tensor(global_view)

        width_crop_num, height_crop_num = crop_shape
        if width_crop_num > 1 or height_crop_num > 1:
            local_array = np.stack([image_to_array(crop) for crop in crops], axis=0)
            local_tensor = mx.array(local_array)
        else:
            local_tensor = None

        return global_tensor, local_tensor, (int(width_crop_num), int(height_crop_num))

    # HF no-crop/base path: optionally resize to image_size when <= 640, then pad.
    if image_size <= 640:
        image = image.resize((image_size, image_size))
    global_view = ImageOps.pad(image, (image_size, image_size), color=(128, 128, 128))
    return image_to_tensor(global_view), None, (1, 1)


def encode_images_batched(model: UnlimitedOCRModel, images: mx.array, batch_size: int = 4) -> mx.array:
    """Encode a possibly large crop batch in chunks to avoid peak-memory spikes."""
    if images.shape[0] <= batch_size:
        features = model.encode_images(images)
        mx.eval(features)
        return features

    chunks = []
    for start in range(0, images.shape[0], batch_size):
        end = min(start + batch_size, images.shape[0])
        print(f"  local crops {start + 1}-{end}/{images.shape[0]}")
        chunk = model.encode_images(images[start:end])
        mx.eval(chunk)
        chunks.append(chunk)

    features = mx.concatenate(chunks, axis=0)
    mx.eval(features)
    return features


def build_image_tokens(
    *,
    image_size: int,
    base_size: int,
    crop_mode: bool,
    crop_shape: Tuple[int, int],
) -> List[int]:
    """Build the exact image-token block used by HF ``infer()``."""
    patch_size = 16
    downsample_ratio = 4

    if crop_mode:
        num_queries_base = math.ceil((base_size // patch_size) / downsample_ratio)
        tokenized_image = ([IMAGE_TOKEN_ID] * num_queries_base + [IMAGE_TOKEN_ID]) * num_queries_base
        tokenized_image += [IMAGE_TOKEN_ID]

        width_crop_num, height_crop_num = crop_shape
        if width_crop_num > 1 or height_crop_num > 1:
            num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
            tokenized_image += ([IMAGE_TOKEN_ID] * (num_queries * width_crop_num) + [IMAGE_TOKEN_ID]) * (
                num_queries * height_crop_num
            )
        return tokenized_image

    num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
    tokenized_image = ([IMAGE_TOKEN_ID] * num_queries + [IMAGE_TOKEN_ID]) * num_queries
    tokenized_image += [IMAGE_TOKEN_ID]
    return tokenized_image


def expected_image_feature_count(
    *,
    image_size: int,
    base_size: int,
    crop_mode: bool,
    crop_shape: Tuple[int, int],
) -> int:
    """Expected number of image embeddings after newline/separator stitching."""
    # The feature-grid side equals ceil((input_size // 16) / 4) for this SAM path.
    base_queries = math.ceil((base_size if crop_mode else image_size) // 16 / 4)
    count = base_queries * (base_queries + 1) + 1

    width_crop_num, height_crop_num = crop_shape
    if crop_mode and (width_crop_num > 1 or height_crop_num > 1):
        local_queries = math.ceil((image_size // 16) / 4)
        count += (local_queries * width_crop_num + 1) * (local_queries * height_crop_num)

    return count


def build_input_tokens(tokenizer, prompt: str, has_image: bool, image_size: int = 1024,
                       base_size: int = 1024, crop_mode: bool = False,
                       crop_shape: Tuple[int, int] = (1, 1)) -> Tuple[List[int], List[bool]]:
    """Build input token sequence with image placeholders."""
    image_token = "<image>"

    text_splits = prompt.split(image_token)
    tokenized_str = []
    images_seq_mask = []

    for idx, text_sep in enumerate(text_splits[:-1]):
        tokens = tokenizer.encode(text_sep, add_special_tokens=False)
        tokenized_str += tokens
        images_seq_mask += [False] * len(tokens)

        if has_image:
            tokenized_image = build_image_tokens(
                image_size=image_size,
                base_size=base_size,
                crop_mode=crop_mode,
                crop_shape=crop_shape,
            )
            tokenized_str += tokenized_image
            images_seq_mask += [True] * len(tokenized_image)

    # Last text split
    tokens = tokenizer.encode(text_splits[-1], add_special_tokens=False)
    tokenized_str += tokens
    images_seq_mask += [False] * len(tokens)

    # Add BOS
    tokenized_str = [BOS_ID] + tokenized_str
    images_seq_mask = [False] + images_seq_mask

    return tokenized_str, images_seq_mask


def generate(model: UnlimitedOCRModel, input_ids: mx.array,
             image_embeds: Optional[mx.array], images_seq_mask: mx.array,
             max_tokens: int = 4096, temperature: float = 0.0,
             eos_token_id: int = EOS_ID) -> List[int]:
    """Autoregressive text generation."""

    # Build initial embeddings by substituting image tokens
    embeds = model.language_model.embed_tokens(input_ids)

    if image_embeds is not None:
        # Scatter image embeddings into the sequence
        # MLX 0.31 only supports the three-argument form of mx.where(), so use
        # NumPy for the tiny boolean mask index extraction.
        img_positions = np.nonzero(np.array(images_seq_mask[0]))[0]
        if img_positions.size > 0 and image_embeds.shape[0] == img_positions.size:
            for i in range(image_embeds.shape[0]):
                pos = int(img_positions[i])
                embeds = embeds.at[0, pos, :].add(image_embeds[i] - embeds[0, pos])
        else:
            raise ValueError(
                f"Image feature/token mismatch: features={image_embeds.shape[0]}, "
                f"image token positions={img_positions.size}"
            )

    # Prefill
    logits, cache = model.generate_step(input_ids=None, inputs_embeds=embeds)

    generated = []
    start_time = time.time()

    for step in range(max_tokens):
        if temperature > 0:
            token = mx.random.categorical(logits[0, -1:] / temperature)
        else:
            token = mx.argmax(logits[0, -1:], axis=-1)

        token_id = token.item()
        if token_id == eos_token_id:
            break

        generated.append(token_id)

        # Print progress
        if (step + 1) % 100 == 0:
            elapsed = time.time() - start_time
            tps = (step + 1) / elapsed
            print(f"\r[Generating] tokens={step+1}, {tps:.1f} t/s", end="", flush=True)

        # Next step
        next_input = mx.array([[token_id]])
        logits, cache = model.generate_step(next_input, cache=cache)

    elapsed = time.time() - start_time
    if generated:
        tps = len(generated) / elapsed
        print(f"\r[Done] {len(generated)} tokens in {elapsed:.1f}s ({tps:.1f} t/s)")

    return generated


def run_ocr(model_dir: str, tokenizer_dir: str, image_path: str,
            prompt: str = "<image>document parsing.",
            max_tokens: int = 8192, temperature: float = 0.0,
            output_path: Optional[str] = None,
            image_size: int = 640,
            base_size: int = 1024,
            crop_mode: bool = True,
            crop_batch_size: int = 4):
    """Run OCR on a single image."""

    print("Loading model...")
    model, config = load_model(model_dir)

    print("Loading tokenizer...")
    tokenizer = load_tokenizer(tokenizer_dir)

    print(f"Processing image: {image_path}")
    image = Image.open(image_path).convert("RGB")

    global_tensor, local_tensor, crop_shape = prepare_image_tensors(
        image,
        crop_mode=crop_mode,
        base_size=base_size,
        image_size=image_size,
    )

    print(
        "Encoding image... "
        f"mode={'crop/gundam' if crop_mode else 'base/no-crop'}, "
        f"global={tuple(global_tensor.shape)}, "
        f"crop_shape={crop_shape}, "
        f"local={None if local_tensor is None else tuple(local_tensor.shape)}"
    )
    global_embeds = encode_images_batched(model, global_tensor, batch_size=1)
    if local_tensor is not None:
        local_embeds = encode_images_batched(model, local_tensor, batch_size=crop_batch_size)
        image_features = model.prepare_vision_embeds(
            local_embeds,
            crop_shape=crop_shape,
            global_features=global_embeds,
        )
    else:
        image_features = model.prepare_vision_embeds(global_embeds, crop_shape=(1, 1))
    mx.eval(image_features)

    # Build input tokens
    input_tokens, seq_mask = build_input_tokens(
        tokenizer,
        prompt,
        has_image=True,
        image_size=image_size,
        base_size=base_size,
        crop_mode=crop_mode,
        crop_shape=crop_shape,
    )
    image_token_count = sum(seq_mask)
    expected_features = expected_image_feature_count(
        image_size=image_size,
        base_size=base_size,
        crop_mode=crop_mode,
        crop_shape=crop_shape,
    )
    if image_features.shape[0] != image_token_count:
        raise ValueError(
            f"Image feature/token mismatch before generation: "
            f"features={image_features.shape[0]}, image_tokens={image_token_count}, "
            f"expected_formula={expected_features}, crop_shape={crop_shape}, "
            f"image_size={image_size}, base_size={base_size}, crop_mode={crop_mode}"
        )
    if image_features.shape[0] != expected_features:
        raise ValueError(
            f"Image feature count differs from formula: features={image_features.shape[0]}, "
            f"expected={expected_features}"
        )
    print(f"Image tokens/features: {image_token_count}")

    input_ids = mx.array([input_tokens])
    images_seq_mask = mx.array([seq_mask])

    # Generate
    print("Generating...")
    output_ids = generate(
        model, input_ids, image_features, images_seq_mask,
        max_tokens=max_tokens, temperature=temperature,
        eos_token_id=tokenizer.eos_token_id,
    )

    # Decode
    output_text = tokenizer.decode(output_ids, skip_special_tokens=False)
    stop_str = "<｜end▁of▁sentence｜>"
    if output_text.endswith(stop_str):
        output_text = output_text[:-len(stop_str)]
    output_text = output_text.strip()

    print("\n" + "=" * 60)
    print(output_text)
    print("=" * 60)

    if output_path:
        os.makedirs(output_path, exist_ok=True)
        with open(os.path.join(output_path, "result.md"), "w", encoding="utf-8") as f:
            f.write(output_text)
        print(f"\nSaved to: {output_path}/result.md")

    return output_text


def main():
    parser = argparse.ArgumentParser(description="Unlimited-OCR MLX Inference")
    parser.add_argument("--model-dir", type=str, default="./model_mlx",
                        help="Directory with converted MLX weights")
    parser.add_argument("--tokenizer-dir", type=str, default="./model_hf",
                        help="Directory with tokenizer files")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--prompt", type=str, default="<image>document parsing.",
                        help="Prompt for OCR")
    parser.add_argument("--max-tokens", type=int, default=8192,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0 = greedy)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for results")
    parser.add_argument("--image-size", type=int, default=640,
                        help="Local crop size for crop/gundam mode; no-crop input size")
    parser.add_argument("--base-size", type=int, default=1024,
                        help="Global/base view size for crop/gundam mode")
    parser.add_argument("--crop-mode", dest="crop_mode", action="store_true",
                        help="Enable high-precision crop/gundam mode (default)")
    parser.add_argument("--no-crop", dest="crop_mode", action="store_false",
                        help="Disable crop/gundam mode")
    parser.set_defaults(crop_mode=True)
    parser.add_argument("--crop-batch-size", type=int, default=4,
                        help="Batch size for local crop vision encoding")
    args = parser.parse_args()

    run_ocr(
        model_dir=args.model_dir,
        tokenizer_dir=args.tokenizer_dir,
        image_path=args.image,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        output_path=args.output,
        image_size=args.image_size,
        base_size=args.base_size,
        crop_mode=args.crop_mode,
        crop_batch_size=args.crop_batch_size,
    )


if __name__ == "__main__":
    main()
