"""Convert Unlimited-OCR safetensors weights to MLX format."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open


WEIGHT_MAP = {
    # Language model embeddings
    "model.embed_tokens.weight": "language_model.embed_tokens.weight",
    "model.norm.weight": "language_model.norm.weight",
    "lm_head.weight": "lm_head.weight",
    # Special vision tokens
    "model.image_newline": "image_newline",
    "model.view_seperator": "view_seperator",
    # Projector
    "model.projector.layers.weight": "projector.layers.weight",
    "model.projector.layers.bias": "projector.layers.bias",
}


def map_language_layer_key(key: str) -> str:
    """Map a language model layer key."""
    # model.layers.X.self_attn.{q,k,v,o}_proj.weight
    # model.layers.X.input_layernorm.weight
    # model.layers.X.post_attention_layernorm.weight
    # model.layers.X.mlp.gate.weight (MoE gate)
    # model.layers.X.mlp.experts.Y.{gate,up,down}_proj.weight
    # model.layers.X.mlp.shared_experts.{gate,up,down}_proj.weight
    # model.layers.X.mlp.{gate,up,down}_proj.weight (dense layer)
    prefix = "model.layers."
    if not key.startswith(prefix):
        return None

    rest = key[len(prefix):]
    parts = rest.split(".", 1)
    layer_idx = parts[0]
    suffix = parts[1]

    new_prefix = f"language_model.layers.{layer_idx}."

    if "self_attn" in suffix:
        return new_prefix + suffix
    elif "input_layernorm" in suffix:
        return new_prefix + suffix
    elif "post_attention_layernorm" in suffix:
        return new_prefix + suffix
    elif "mlp.gate.weight" in suffix:
        # MoE router
        return new_prefix + "mlp.gate.weight"
    elif "mlp.experts." in suffix:
        # MoE experts: mlp.experts.N.{gate_proj,up_proj,down_proj}.weight
        return new_prefix + suffix
    elif "mlp.shared_experts." in suffix:
        # Shared experts
        exp_suffix = suffix.replace("mlp.shared_experts.", "mlp.shared_experts.")
        return new_prefix + exp_suffix
    elif "mlp." in suffix:
        # Dense MLP: mlp.gate_proj, mlp.up_proj, mlp.down_proj
        return new_prefix + suffix

    return None


def map_sam_key(key: str) -> str:
    """Map SAM model keys."""
    prefix = "model.sam_model."
    if not key.startswith(prefix):
        return None

    rest = key[len(prefix):]

    # patch_embed.proj.weight/bias
    if rest.startswith("patch_embed."):
        return "sam_model.patch_embed." + rest[len("patch_embed."):]

    # pos_embed
    if rest == "pos_embed":
        return "sam_model.pos_embed"

    # blocks.N.norm1/norm2.weight/bias
    # blocks.N.attn.qkv.weight/bias
    # blocks.N.attn.proj.weight/bias
    # blocks.N.attn.rel_pos_h/rel_pos_w
    # blocks.N.mlp.lin1/lin2.weight/bias
    if rest.startswith("blocks."):
        return "sam_model." + rest

    # neck
    if rest.startswith("neck."):
        idx_map = {"0": "neck_conv1", "1": "neck_ln1", "2": "neck_conv2", "3": "neck_ln2"}
        parts = rest[5:].split(".", 1)
        conv_name = idx_map.get(parts[0], parts[0])
        if len(parts) > 1:
            return f"sam_model.{conv_name}.{parts[1]}"
        return f"sam_model.{conv_name}"

    # net_2, net_3
    if rest.startswith("net_2.") or rest.startswith("net_3."):
        return "sam_model." + rest

    return None


def map_clip_key(key: str) -> str:
    """Map CLIP vision model keys."""
    prefix = "model.vision_model."
    if not key.startswith(prefix):
        return None

    rest = key[len(prefix):]

    # embeddings.*
    if rest.startswith("embeddings."):
        return "vision_model.embeddings." + rest[len("embeddings."):]

    # pre_layrnorm.*
    if rest.startswith("pre_layrnorm."):
        return "vision_model.pre_layrnorm." + rest[len("pre_layrnorm."):]

    # transformer.layers.N.self_attn.qkv_proj -> transformer.layers.N.self_attn.qkv_proj
    # transformer.layers.N.self_attn.out_proj -> ...
    # transformer.layers.N.layer_norm1/2 -> ...
    # transformer.layers.N.mlp.fc1/fc2 -> ...
    if rest.startswith("transformer.layers."):
        parts = rest[len("transformer.layers."):].split(".", 1)
        layer_idx = parts[0]
        suffix = parts[1]

        new_base = f"vision_model.transformer.layers.{layer_idx}."

        if suffix.startswith("self_attn.qkv_proj"):
            return new_base + "self_attn.qkv_proj." + suffix.split(".")[-1]
        elif suffix.startswith("self_attn.out_proj"):
            return new_base + "self_attn.out_proj." + suffix.split(".")[-1]
        elif suffix.startswith("layer_norm1"):
            return new_base + "layer_norm1." + suffix.split(".")[-1]
        elif suffix.startswith("layer_norm2"):
            return new_base + "layer_norm2." + suffix.split(".")[-1]
        elif suffix.startswith("mlp.fc1"):
            return new_base + "mlp.fc1." + suffix.split(".")[-1]
        elif suffix.startswith("mlp.fc2"):
            return new_base + "mlp.fc2." + suffix.split(".")[-1]

    return None


def convert_weight(key: str, tensor):
    """Convert a single weight tensor, handling transpositions for MLX."""
    # Conv2d weights: PyTorch [out, in, kH, kW] -> MLX [out, kH, kW, in].
    if tensor.ndim == 4 and (
        key.endswith("patch_embed.proj.weight")
        or key.endswith("patch_embedding.weight")
        or key.endswith("neck.0.weight")
        or key.endswith("neck.2.weight")
        or key.endswith("net_2.weight")
        or key.endswith("net_3.weight")
    ):
        if hasattr(tensor, "permute"):
            tensor = tensor.permute(0, 2, 3, 1).contiguous()
        else:
            tensor = tensor.transpose(0, 2, 3, 1)

    return tensor


def map_key(key: str) -> str:
    """Map a PyTorch weight key to MLX model key."""
    # Direct mappings
    if key in WEIGHT_MAP:
        return WEIGHT_MAP[key]

    # Try language model layers
    mapped = map_language_layer_key(key)
    if mapped:
        return mapped

    # Try SAM
    mapped = map_sam_key(key)
    if mapped:
        return mapped

    # Try CLIP
    mapped = map_clip_key(key)
    if mapped:
        return mapped

    return None


def convert(input_dir: str, output_dir: str):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    safetensors_files = list(input_path.glob("*.safetensors"))
    if not safetensors_files:
        raise FileNotFoundError(f"No safetensors files found in {input_path}")

    print(f"Found {len(safetensors_files)} safetensors file(s)")

    unmapped = []
    mapped_keys = set()

    # Save as MLX safetensors (chunked if large). Stream tensors from the
    # original safetensors file; numpy cannot represent bfloat16, but torch
    # tensors convert cleanly to MLX bfloat16 arrays.
    chunk_size = 5 * 1024 ** 3  # 5GB per chunk
    current_chunk = {}
    current_size = 0
    chunk_idx = 0
    shard_files = []

    def flush_chunk():
        nonlocal current_chunk, current_size, chunk_idx
        if not current_chunk:
            return
        fname = f"weights.{chunk_idx:04d}.safetensors"
        mx.save_safetensors(str(output_path / fname), current_chunk)
        shard_files.append(fname)
        print(f"Saved {fname} ({current_size / 1024**3:.2f} GB)")
        chunk_idx += 1
        current_chunk = {}
        current_size = 0

    for sf_file in safetensors_files:
        print(f"Processing: {sf_file.name}")
        with safe_open(str(sf_file), framework="pt") as f:
            for key in f.keys():
                mapped_key = map_key(key)
                if mapped_key is None:
                    unmapped.append(key)
                    continue

                tensor = f.get_tensor(key)
                tensor = convert_weight(key, tensor)
                mx_tensor = mx.array(tensor)
                tensor_size = mx_tensor.nbytes
                if current_size + tensor_size > chunk_size and current_chunk:
                    flush_chunk()
                current_chunk[mapped_key] = mx_tensor
                current_size += tensor_size
                mapped_keys.add(mapped_key)

    if unmapped:
        print(f"\nWarning: {len(unmapped)} unmapped keys:")
        for k in unmapped[:20]:
            print(f"  {k}")
        if len(unmapped) > 20:
            print(f"  ... and {len(unmapped) - 20} more")

    print(f"\nConverted {len(mapped_keys)} tensors")
    flush_chunk()

    with open(input_path / "config.json") as f:
        hf_config = json.load(f)

    # Save config
    config = {
        "model_type": "unlimited-ocr",
        "hidden_size": 1280,
        "intermediate_size": 6848,
        "moe_intermediate_size": 896,
        "num_hidden_layers": 12,
        "num_attention_heads": 10,
        "num_key_value_heads": 10,
        "v_head_dim": 128,
        "max_position_embeddings": 32768,
        "vocab_size": 129280,
        "n_routed_experts": 64,
        "num_experts_per_tok": 6,
        "n_shared_experts": 2,
        "first_k_dense_replace": 1,
        "topk_group": 1,
        "n_group": 1,
        "topk_method": hf_config.get("topk_method") or "greedy",
        "norm_topk_prob": hf_config.get("norm_topk_prob") or False,
        "routed_scaling_factor": hf_config.get("routed_scaling_factor") or 1.0,
        "scoring_func": hf_config.get("scoring_func") or "softmax",
        "sliding_window": hf_config.get("sliding_window") or hf_config.get("sliding_window_size"),
        "projector_input_dim": 2048,
        "projector_n_embed": 1280,
        "weight_files": shard_files,
    }

    with open(output_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nConversion complete! Output: {output_path}")
    print(f"Total shards: {len(shard_files)}")


def main():
    parser = argparse.ArgumentParser(description="Convert Unlimited-OCR weights to MLX")
    parser.add_argument("--input-dir", type=str, default="./model_hf",
                        help="Input directory with HF safetensors")
    parser.add_argument("--output-dir", type=str, default="./model_mlx",
                        help="Output directory for MLX weights")
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
