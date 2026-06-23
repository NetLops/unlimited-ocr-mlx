"""MLX Vision Encoders: SAM ViT-B + CLIP-L for Unlimited-OCR."""

import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


def quick_gelu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(1.702 * x)


def get_abs_pos(abs_pos: mx.array, tgt_size: int) -> mx.array:
    """Interpolate absolute position embeddings for CLIP."""
    abs_pos_squeezed = abs_pos[0]
    cls_token = abs_pos_squeezed[:1]
    old_pos = abs_pos_squeezed[1:]

    src_size = int(math.sqrt(old_pos.shape[0]))
    tgt_size_sqrt = int(math.sqrt(tgt_size))

    if src_size != tgt_size_sqrt:
        dim = old_pos.shape[-1]
        old_pos = old_pos.reshape(src_size, src_size, dim)
        # Simple bilinear interpolation via numpy-style resize
        # MLX doesn't have F.interpolate, use a workaround
        new_pos = _interpolate_pos_embed(old_pos, tgt_size_sqrt)
        new_pos = new_pos.reshape(tgt_size_sqrt * tgt_size_sqrt, dim)
        return mx.concatenate([cls_token, new_pos], axis=0)[None]
    return abs_pos


def _interpolate_pos_embed(pos_embed: mx.array, tgt_size: int) -> mx.array:
    """Bilinear interpolation for position embeddings. Input: [H, W, C]."""
    src_h, src_w, dim = pos_embed.shape
    if src_h == tgt_size and src_w == tgt_size:
        return pos_embed

    # Use simple nearest-neighbor for MLX (adequate for position embeddings)
    scale_h = src_h / tgt_size
    scale_w = src_w / tgt_size

    rows = mx.arange(tgt_size)
    cols = mx.arange(tgt_size)

    src_rows = mx.clip((rows * scale_h).astype(mx.int32), 0, src_h - 1)
    src_cols = mx.clip((cols * scale_w).astype(mx.int32), 0, src_w - 1)

    result = pos_embed[src_rows][:, src_cols]
    return result


def _interpolate_rel_pos_1d(rel_pos: mx.array, target_len: int) -> mx.array:
    """Linear interpolation for 1D relative position embeddings."""
    src_len, dim = rel_pos.shape
    if src_len == target_len:
        return rel_pos
    if target_len <= 1:
        return rel_pos[:target_len]

    src = rel_pos.astype(mx.float32)
    x = mx.arange(target_len).astype(mx.float32) * ((src_len - 1) / (target_len - 1))
    x0 = mx.floor(x).astype(mx.int32)
    x1 = mx.minimum(x0 + 1, src_len - 1)
    w = (x - x0.astype(mx.float32))[:, None]
    out = src[x0] * (1.0 - w) + src[x1] * w
    return out.astype(rel_pos.dtype)


def get_abs_pos_sam(abs_pos: mx.array, tgt_size: int) -> mx.array:
    """Interpolate absolute position embeddings for SAM."""
    src_size = abs_pos.shape[1]
    if src_size != tgt_size:
        dim = abs_pos.shape[-1]
        pos = abs_pos[0]
        new_pos = _interpolate_pos_embed(pos, tgt_size)
        return new_pos[None]
    return abs_pos


# ─── CLIP Vision Encoder ───


class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 1024, image_size: int = 224, patch_size: int = 14):
        super().__init__()
        self.embed_dim = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.num_positions = self.num_patches + 1

        self.class_embedding = mx.zeros((hidden_size,))
        self.patch_embedding = nn.Conv2d(
            in_channels=3,
            out_channels=hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.position_embedding = nn.Embedding(self.num_positions, hidden_size)

    def __call__(self, pixel_values: mx.array, patch_embeds: Optional[mx.array] = None) -> mx.array:
        batch_size = pixel_values.shape[0]

        if patch_embeds is not None:
            pe = patch_embeds
        else:
            pe = self.patch_embedding(pixel_values)

        # pe: [B, H, W, C] from MLX conv2d → flatten to [B, H*W, C]
        B, H, W, C = pe.shape
        pe = pe.reshape(B, H * W, C)

        class_embeds = mx.broadcast_to(self.class_embedding, (batch_size, 1, self.embed_dim))
        embeddings = mx.concatenate([class_embeds, pe], axis=1)

        pos_ids = mx.arange(self.num_positions)
        pos_embed = self.position_embedding(pos_ids)[None]
        embeddings = embeddings + get_abs_pos(pos_embed, embeddings.shape[1])

        return embeddings


class CLIPAttention(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        B, S, _ = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(B, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        scale = self.head_dim ** -0.5
        attn = (q * scale) @ k.transpose(0, 1, 3, 2)
        attn = mx.softmax(attn, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, S, -1)

        return self.out_proj(out)


class CLIPFeedForward(nn.Module):
    def __init__(self, hidden_size: int = 1024, ffn_size: int = 4096):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_size, bias=True)
        self.fc2 = nn.Linear(ffn_size, hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(quick_gelu(self.fc1(x)))


class CLIPTransformerBlock(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, ffn_size: int = 4096):
        super().__init__()
        self.self_attn = CLIPAttention(hidden_size, num_heads)
        self.mlp = CLIPFeedForward(hidden_size, ffn_size)
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class CLIPTransformer(nn.Module):
    def __init__(self, num_layers: int = 24, hidden_size: int = 1024, num_heads: int = 16, ffn_size: int = 4096):
        super().__init__()
        self.layers = [CLIPTransformerBlock(hidden_size, num_heads, ffn_size) for _ in range(num_layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class CLIPVisionModel(nn.Module):
    """CLIP-L/14 Vision Encoder."""
    def __init__(self):
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(hidden_size=1024, image_size=224, patch_size=14)
        self.pre_layrnorm = nn.LayerNorm(1024)
        self.transformer = CLIPTransformer(num_layers=24, hidden_size=1024, num_heads=16, ffn_size=4096)

    def __call__(self, pixel_values: mx.array, patch_embeds: Optional[mx.array] = None) -> mx.array:
        x = self.embeddings(pixel_values, patch_embeds)
        x = self.pre_layrnorm(x)
        x = self.transformer(x)
        return x


# ─── SAM ViT-B Encoder ───


class SAMPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 16, embed_dim: int = 768):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        # MLX Conv2d: [B, H, W, C] input/output (NHWC)
        x = self.proj(x)
        return x


class SAMMLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.lin2(nn.gelu(self.lin1(x)))


class SAMAttention(nn.Module):
    """SAM attention with optional relative position embeddings."""
    def __init__(self, dim: int, num_heads: int = 12, qkv_bias: bool = True,
                 use_rel_pos: bool = False, input_size: Optional[Tuple[int, int]] = None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_rel_pos = use_rel_pos

        if use_rel_pos and input_size is not None:
            self.rel_pos_h = mx.zeros((2 * input_size[0] - 1, self.head_dim))
            self.rel_pos_w = mx.zeros((2 * input_size[1] - 1, self.head_dim))

    def __call__(self, x: mx.array) -> mx.array:
        B, H, W, _ = x.shape
        S = H * W
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # [B, heads, S, dim]
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        attn = (q * self.scale) @ k.transpose(0, 1, 3, 2)

        if self.use_rel_pos:
            attn = attn + self._get_rel_pos_bias(H, W, q.reshape(B * self.num_heads, S, self.head_dim))

        attn = mx.softmax(attn, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, H, W, -1)
        return self.proj(out)

    def _get_rel_pos_bias(self, H: int, W: int, q: mx.array) -> mx.array:
        """Compute decomposed relative position bias."""
        Rh = self._get_rel_pos(H, H, self.rel_pos_h)
        Rw = self._get_rel_pos(W, W, self.rel_pos_w)

        B_heads, S, dim = q.shape
        r_q = q.reshape(B_heads, H, W, dim)
        rel_h = mx.einsum("bhwc,hkc->bhwk", r_q, Rh)
        rel_w = mx.einsum("bhwc,wkc->bhwk", r_q, Rw)

        rel_h = rel_h[..., None].reshape(B_heads, S, H, 1)
        rel_w = rel_w[..., None, :].reshape(B_heads, S, 1, W)
        bias = (rel_h + rel_w).reshape(B_heads, S, S)

        batch = B_heads // self.num_heads
        return bias.reshape(batch, self.num_heads, S, S)

    @staticmethod
    def _get_rel_pos(q_size: int, k_size: int, rel_pos: mx.array) -> mx.array:
        max_rel_dist = int(2 * max(q_size, k_size) - 1)
        if rel_pos.shape[0] != max_rel_dist:
            rel_pos = _interpolate_rel_pos_1d(rel_pos, max_rel_dist)

        q_coords = mx.arange(q_size).astype(mx.float32)[:, None] * max(k_size / q_size, 1.0)
        k_coords = mx.arange(k_size).astype(mx.float32)[None, :] * max(q_size / k_size, 1.0)
        relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
        return rel_pos[relative_coords.astype(mx.int32)]


class SAMBlock(nn.Module):
    """SAM transformer block with optional window attention."""
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, use_rel_pos: bool = True,
                 window_size: int = 0, input_size: Optional[Tuple[int, int]] = None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SAMAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SAMMLPBlock(dim, int(dim * mlp_ratio))
        self.window_size = window_size

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = x
        x = self.norm1(x)

        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = self._window_partition(x)

        x = self.attn(x)

        if self.window_size > 0:
            x = self._window_unpartition(x, pad_hw, (H, W))

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

    def _window_partition(self, x: mx.array) -> Tuple[mx.array, Tuple[int, int]]:
        B, H, W, C = x.shape
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = mx.pad(x, [(0, 0), (0, pad_h), (0, pad_w), (0, 0)])
        Hp, Wp = H + pad_h, W + pad_w
        x = x.reshape(B, Hp // ws, ws, Wp // ws, ws, C)
        x = x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, C)
        return x, (Hp, Wp)

    def _window_unpartition(self, windows: mx.array, pad_hw: Tuple[int, int], hw: Tuple[int, int]) -> mx.array:
        Hp, Wp = pad_hw
        H, W = hw
        ws = self.window_size
        B = windows.shape[0] // (Hp * Wp // ws // ws)
        x = windows.reshape(B, Hp // ws, Wp // ws, ws, ws, -1)
        x = x.transpose(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, -1)
        if Hp > H or Wp > W:
            x = x[:, :H, :W, :]
        return x


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for conv features."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((num_channels,))
        self.bias = mx.zeros((num_channels,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, H, W, C] in MLX (NHWC)
        u = x.mean(axis=-1, keepdims=True)
        s = ((x - u) ** 2).mean(axis=-1, keepdims=True)
        x = (x - u) / mx.sqrt(s + self.eps)
        x = self.weight * x + self.bias
        return x


class SAMImageEncoder(nn.Module):
    """SAM ViT-B image encoder with neck and downsampling."""
    def __init__(self):
        super().__init__()
        embed_dim = 768
        depth = 12
        num_heads = 12
        img_size = 1024
        patch_size = 16
        out_chans = 256
        global_attn_indexes = [2, 5, 8, 11]
        window_size = 14

        self.img_size = img_size
        self.patch_embed = SAMPatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        feat_size = img_size // patch_size
        self.pos_embed = mx.zeros((1, feat_size, feat_size, embed_dim))

        self.blocks = []
        for i in range(depth):
            block = SAMBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                use_rel_pos=True,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=(feat_size, feat_size),
            )
            self.blocks.append(block)

        # Neck: Conv2d layers to reduce channels
        # In MLX, Conv2d operates on NHWC
        self.neck_conv1 = nn.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False)
        self.neck_ln1 = LayerNorm2d(out_chans)
        self.neck_conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False)
        self.neck_ln2 = LayerNorm2d(out_chans)

        # Downsampling convs
        self.net_2 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, H, W, 3] (NHWC in MLX)
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos_sam(self.pos_embed, x.shape[1])

        for blk in self.blocks:
            x = blk(x)

        # Neck
        x = self.neck_conv1(x)
        x = self.neck_ln1(x)
        x = self.neck_conv2(x)
        x = self.neck_ln2(x)

        # Downsample
        x = self.net_2(x)
        x = self.net_3(x)

        return x


# ─── Combined Vision + Projector ───


class MlpProjector(nn.Module):
    """Linear projector from vision features to LLM hidden dim."""
    def __init__(self, input_dim: int = 2048, n_embed: int = 1280):
        super().__init__()
        self.layers = nn.Linear(input_dim, n_embed)

    def __call__(self, x: mx.array) -> mx.array:
        return self.layers(x)
