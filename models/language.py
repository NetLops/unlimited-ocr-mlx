"""MLX DeepSeek V2 MoE Language Model for Unlimited-OCR."""

from typing import Optional, Tuple, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        n = mx.rsqrt(x.astype(mx.float32).square().mean(-1, keepdims=True) + self.eps)
        return (x * n).astype(x.dtype) * self.weight


class RotaryEmbedding:
    def __init__(self, dim: int, max_position: int = 32768, base: float = 10000.0):
        inv_freq = 1.0 / (base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim))
        self.inv_freq = inv_freq
        self.dim = dim

    def __call__(self, positions: mx.array) -> Tuple[mx.array, mx.array]:
        freqs = positions[:, None].astype(mx.float32) * self.inv_freq[None, :]
        cos = mx.cos(freqs)
        sin = mx.sin(freqs)
        # Repeat for full dim
        cos = mx.concatenate([cos, cos], axis=-1)
        sin = mx.concatenate([sin, sin], axis=-1)
        return cos, sin


def apply_rotary_pos_emb(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply RoPE. x: [B, heads, S, head_dim]."""
    head_dim = x.shape[-1]
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    cos = cos[None, None, :, :]  # [1, 1, S, dim]
    sin = sin[None, None, :, :]
    return x * cos + rotated * sin


class DeepseekAttention(nn.Module):
    """Standard GQA attention (no MLA for this model)."""
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int,
                 v_head_dim: int, max_position: int = 32768):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = v_head_dim
        self.hidden_size = hidden_size

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

        self.rope = RotaryEmbedding(self.head_dim, max_position)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None,
                 cache: Optional[Tuple[mx.array, mx.array]] = None) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        B, S, _ = x.shape

        q = self.q_proj(x).reshape(B, S, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, S, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, S, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Determine position offset from cache
        offset = 0
        if cache is not None:
            offset = cache[0].shape[2]

        positions = mx.arange(offset, offset + S)
        cos, sin = self.rope(positions)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        # KV cache
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        new_cache = (k, v)

        # GQA: expand KV heads
        if self.num_kv_heads < self.num_heads:
            repeat_factor = self.num_heads // self.num_kv_heads
            k = mx.repeat(k, repeat_factor, axis=1)
            v = mx.repeat(v, repeat_factor, axis=1)

        scale = self.head_dim ** -0.5
        attn = (q * scale) @ k.transpose(0, 1, 3, 2)

        if mask is not None:
            attn = attn + mask

        attn = mx.softmax(attn.astype(mx.float32), axis=-1).astype(q.dtype)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, S, -1)

        return self.o_proj(out), new_cache


class MoEGate(nn.Module):
    """Router for MoE layer."""
    def __init__(self, hidden_size: int, n_routed_experts: int, num_experts_per_tok: int,
                 topk_group: int = 1, n_group: int = 1,
                 norm_topk_prob: bool = False, routed_scaling_factor: float = 1.0,
                 scoring_func: str = "softmax", topk_method: str = "greedy"):
        super().__init__()
        self.weight = mx.zeros((n_routed_experts, hidden_size))
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.topk_group = topk_group
        self.n_group = n_group
        self.norm_topk_prob = bool(norm_topk_prob)
        self.routed_scaling_factor = 1.0 if routed_scaling_factor is None else routed_scaling_factor
        self.scoring_func = scoring_func or "softmax"
        self.topk_method = topk_method or "greedy"

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        # x: [B*S, hidden]
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T  # [B*S, n_experts]
        if self.scoring_func == "softmax":
            scores = mx.softmax(logits, axis=-1)
        elif self.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
        else:
            raise NotImplementedError(f"Unsupported MoE gate scoring function: {self.scoring_func}")

        if self.topk_method not in ("greedy", "gready"):
            raise NotImplementedError(f"Unsupported MoE gate top-k method: {self.topk_method}")

        topk_indices = mx.argpartition(-scores, kth=self.num_experts_per_tok, axis=-1)[:, :self.num_experts_per_tok]
        topk_weights = mx.take_along_axis(scores, topk_indices, axis=-1)
        if self.num_experts_per_tok > 1 and self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(axis=-1, keepdims=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_weights.astype(x.dtype), topk_indices


class MoEExpert(nn.Module):
    """Single MoE expert (SwiGLU FFN)."""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepseekMoE(nn.Module):
    """Mixture of Experts layer with shared experts."""
    def __init__(self, hidden_size: int, moe_intermediate_size: int,
                 n_routed_experts: int, num_experts_per_tok: int,
                 n_shared_experts: int, intermediate_size: int,
                 topk_group: int = 1, n_group: int = 1,
                 norm_topk_prob: bool = False, routed_scaling_factor: float = 1.0,
                 scoring_func: str = "softmax", topk_method: str = "greedy"):
        super().__init__()
        self.gate = MoEGate(
            hidden_size, n_routed_experts, num_experts_per_tok,
            topk_group, n_group, norm_topk_prob, routed_scaling_factor,
            scoring_func, topk_method,
        )
        self.experts = [MoEExpert(hidden_size, moe_intermediate_size) for _ in range(n_routed_experts)]
        self.n_shared_experts = n_shared_experts
        if n_shared_experts > 0:
            # HF weights use moe_intermediate_size * n_shared_experts for the shared MLP.
            shared_intermediate = moe_intermediate_size * n_shared_experts
            self.shared_experts = MoEExpert(hidden_size, shared_intermediate)

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])

        # Shared experts
        shared_out = self.shared_experts(x_flat) if self.n_shared_experts > 0 else mx.zeros_like(x_flat)

        # Routed experts
        weights, indices = self.gate(x_flat)
        routed_out = mx.zeros_like(x_flat)

        for i, expert in enumerate(self.experts):
            # Find tokens routed to this expert
            mask = (indices == i).any(axis=-1)
            mask_np = np.array(mask)
            if not mask_np.any():
                continue
            token_indices_np = np.nonzero(mask_np)[0]
            if token_indices_np.size == 0:
                continue
            token_indices = mx.array(token_indices_np, dtype=mx.int32)

            expert_input = x_flat[token_indices]
            expert_output = expert(expert_input)

            # Get the weight for this expert for selected tokens
            expert_weights = mx.where(indices[token_indices] == i, weights[token_indices], 0.0).sum(axis=-1, keepdims=True)
            routed_out = routed_out.at[token_indices].add(expert_output * expert_weights)

        output = shared_out + routed_out
        return output.reshape(orig_shape)


class DenseMLP(nn.Module):
    """Dense FFN (SwiGLU) for non-MoE layers."""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepseekTransformerBlock(nn.Module):
    """Single transformer layer (may be dense or MoE)."""
    def __init__(self, layer_idx: int, config: dict):
        super().__init__()
        hidden_size = config["hidden_size"]
        num_heads = config["num_attention_heads"]
        num_kv_heads = config["num_key_value_heads"]
        v_head_dim = config["v_head_dim"]
        max_pos = config["max_position_embeddings"]

        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.self_attn = DeepseekAttention(hidden_size, num_heads, num_kv_heads, v_head_dim, max_pos)

        first_k_dense = config["first_k_dense_replace"]
        if layer_idx < first_k_dense:
            self.mlp = DenseMLP(hidden_size, config["intermediate_size"])
        else:
            self.mlp = DeepseekMoE(
                hidden_size=hidden_size,
                moe_intermediate_size=config["moe_intermediate_size"],
                n_routed_experts=config["n_routed_experts"],
                num_experts_per_tok=config["num_experts_per_tok"],
                n_shared_experts=config["n_shared_experts"],
                intermediate_size=config["intermediate_size"],
                topk_group=config.get("topk_group", 1),
                n_group=config.get("n_group", 1),
                norm_topk_prob=config.get("norm_topk_prob", False),
                routed_scaling_factor=config.get("routed_scaling_factor", 1.0),
                scoring_func=config.get("scoring_func", "softmax"),
                topk_method=config.get("topk_method", "greedy"),
            )

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None,
                 cache: Optional[Tuple] = None) -> Tuple[mx.array, Optional[Tuple]]:
        residual = x
        x = self.input_layernorm(x)
        attn_out, new_cache = self.self_attn(x, mask=mask, cache=cache)
        x = residual + attn_out

        residual = x
        x = self.post_attention_layernorm(x)
        x = residual + self.mlp(x)

        return x, new_cache


class DeepseekV2Model(nn.Module):
    """DeepSeek V2 language model backbone."""
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.layers = [
            DeepseekTransformerBlock(i, config)
            for i in range(config["num_hidden_layers"])
        ]
        self.norm = RMSNorm(config["hidden_size"])

    def __call__(self, input_ids: Optional[mx.array] = None,
                 inputs_embeds: Optional[mx.array] = None,
                 mask: Optional[mx.array] = None,
                 cache: Optional[List[Tuple]] = None) -> Tuple[mx.array, List[Tuple]]:
        if inputs_embeds is None:
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            x, c = layer(x, mask=mask, cache=layer_cache)
            new_cache.append(c)

        x = self.norm(x)
        return x, new_cache
