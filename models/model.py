"""Unlimited-OCR MLX Model: Combined vision + language."""

import math
from typing import Optional, Tuple, List

import mlx.core as mx
import mlx.nn as nn

from .vision import CLIPVisionModel, SAMImageEncoder, MlpProjector
from .language import DeepseekV2Model


DEFAULT_CONFIG = {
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
    "projector_input_dim": 2048,
    "projector_n_embed": 1280,
}


class UnlimitedOCRModel(nn.Module):
    """Full Unlimited-OCR model for MLX inference."""

    def __init__(self, config: Optional[dict] = None):
        super().__init__()
        self.config = config or DEFAULT_CONFIG

        # Vision encoders
        self.sam_model = SAMImageEncoder()
        self.vision_model = CLIPVisionModel()

        # Projector
        self.projector = MlpProjector(
            input_dim=self.config["projector_input_dim"],
            n_embed=self.config["projector_n_embed"],
        )

        # Special tokens for image representation
        n_embed = self.config["projector_n_embed"]
        self.image_newline = mx.zeros((n_embed,))
        self.view_seperator = mx.zeros((n_embed,))

        # Language model
        self.language_model = DeepseekV2Model(self.config)

        # LM head
        self.lm_head = nn.Linear(self.config["hidden_size"], self.config["vocab_size"], bias=False)

    def encode_images(self, images: mx.array) -> mx.array:
        """
        Encode images through SAM + CLIP and project to LLM space.
        images: [B, H, W, 3] (NHWC for MLX)
        Returns: [B, num_patches, hidden_size]
        """
        # SAM produces spatial features
        sam_features = self.sam_model(images)  # [B, H', W', 1024]
        B, H, W, C = sam_features.shape
        sam_flat = sam_features.reshape(B, H * W, C)

        # CLIP uses SAM features as patch embeddings
        clip_out = self.vision_model(images, sam_features)  # [B, S+1, 1024]
        clip_features = clip_out[:, 1:]  # Remove CLS token [B, S, 1024]

        # Concatenate CLIP + SAM features
        combined = mx.concatenate([clip_features, sam_flat], axis=-1)  # [B, S, 2048]

        # Project to LLM hidden size
        projected = self.projector(combined)  # [B, S, 1280]
        return projected

    def _format_global_features(self, image_features: mx.array) -> mx.array:
        """Format one square global-view feature map like the HF implementation."""
        n_dim = self.config["projector_n_embed"]
        _, hw, _ = image_features.shape
        h = w = int(math.sqrt(hw))
        if h * w != hw:
            raise ValueError(f"Expected square global feature map, got hw={hw}")

        features = image_features[0].reshape(h, w, n_dim)

        # Add newline token at end of each row
        newline = mx.broadcast_to(self.image_newline[None, None, :], (h, 1, n_dim))
        features = mx.concatenate([features, newline], axis=1)
        return features.reshape(-1, n_dim)

    def _format_local_features(self, local_features: mx.array, crop_shape: Tuple[int, int]) -> mx.array:
        """Tile local crop features and append one newline token per stitched row."""
        n_dim = self.config["projector_n_embed"]
        width_crop_num, height_crop_num = int(crop_shape[0]), int(crop_shape[1])
        num_crops, hw, _ = local_features.shape
        expected_crops = width_crop_num * height_crop_num
        if num_crops != expected_crops:
            raise ValueError(
                f"Local crop count mismatch: features={num_crops}, "
                f"crop_shape={crop_shape} expects {expected_crops}"
            )

        h = w = int(math.sqrt(hw))
        if h * w != hw:
            raise ValueError(f"Expected square local feature map, got hw={hw}")

        # HF order:
        # [height_crop_num, width_crop_num, h, w, dim]
        #   -> [height_crop_num, h, width_crop_num, w, dim]
        #   -> [height_crop_num*h, width_crop_num*w, dim]
        features = local_features.reshape(height_crop_num, width_crop_num, h, w, n_dim)
        features = features.transpose(0, 2, 1, 3, 4)
        features = features.reshape(height_crop_num * h, width_crop_num * w, n_dim)

        newline = mx.broadcast_to(
            self.image_newline[None, None, :],
            (height_crop_num * h, 1, n_dim),
        )
        features = mx.concatenate([features, newline], axis=1)
        return features.reshape(-1, n_dim)

    def prepare_vision_embeds(self, image_features: mx.array, crop_shape: Tuple[int, int],
                              global_features: Optional[mx.array] = None) -> mx.array:
        """
        Arrange image features with newline tokens and view separator.

        Global-only/base mode:
            [global rows + newlines, view_separator]

        High-precision crop/gundam mode mirrors
        ``model_hf/modeling_unlimitedocr.py`` exactly:
            [stitched local crop rows + newlines,
             global rows + newlines,
             view_separator]

        Note: the HF token construction names the first block "base/global", but
        masked scatter receives features in the local→global order above.  We keep
        that order for bit-for-bit architectural compatibility.
        """
        width_crop_num, height_crop_num = int(crop_shape[0]), int(crop_shape[1])

        if global_features is not None and (width_crop_num > 1 or height_crop_num > 1):
            local = self._format_local_features(image_features, crop_shape)
            global_view = self._format_global_features(global_features)
            return mx.concatenate([local, global_view, self.view_seperator[None, :]], axis=0)

        # No local crops: image_features is the single global/base view.
        global_view = self._format_global_features(image_features)
        return mx.concatenate([global_view, self.view_seperator[None, :]], axis=0)

    def generate_step(self, input_ids: mx.array, cache: Optional[List] = None,
                      inputs_embeds: Optional[mx.array] = None) -> Tuple[mx.array, List]:
        """Single generation step."""
        # Create causal mask
        if inputs_embeds is not None:
            seq_len = inputs_embeds.shape[1]
        else:
            seq_len = input_ids.shape[1]

        if seq_len > 1:
            mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len)
            if cache is not None and cache[0] is not None:
                offset = cache[0][0].shape[2]
                mask = mx.pad(mask, [(0, 0), (offset, 0)])
            mask = mask.astype(mx.bfloat16)
        else:
            mask = None

        hidden, new_cache = self.language_model(
            input_ids=input_ids if inputs_embeds is None else None,
            inputs_embeds=inputs_embeds,
            mask=mask,
            cache=cache,
        )

        logits = self.lm_head(hidden[:, -1:, :])
        return logits, new_cache
