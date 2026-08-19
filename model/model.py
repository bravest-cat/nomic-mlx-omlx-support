import math
import mlx.core as mx
import mlx.nn as nn


class NomicAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, rope_theta=1000.0):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.Wqkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.rope_theta = rope_theta

    def rope(self, x, offset=0):
        # x: [B, H, T, D]
        seq_len = x.shape[2]
        half = self.head_dim // 2

        positions = mx.arange(
            offset,
            offset + seq_len,
            dtype=mx.float32,
        )

        freqs = 1.0 / (
            self.rope_theta
            ** (mx.arange(0, half, dtype=mx.float32) / half)
        )

        angles = positions[:, None] * freqs[None, :]
        cos = mx.cos(angles)[None, None, :, :]
        sin = mx.sin(angles)[None, None, :, :]

        x1 = x[..., :half]
        x2 = x[..., half:]

        return mx.concatenate(
            [
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos,
            ],
            axis=-1,
        )

    def __call__(self, x, attention_mask=None):
        B, T, C = x.shape

        qkv = self.Wqkv(x)
        qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.transpose(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        q = self.rope(q)
        k = self.rope(k)

        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale

        if attention_mask is not None:
            scores = scores + attention_mask

        weights = mx.softmax(scores, axis=-1)

        y = weights @ v

        y = y.transpose(0, 2, 1, 3)
        y = y.reshape(B, T, C)

        return self.out_proj(y)


class NomicMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()

        self.fc11 = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False,
        )

        self.fc12 = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False,
        )

        self.fc2 = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=False,
        )

    def __call__(self, x):
        # SwiGLU
        return self.fc2(
            self.fc11(x) * nn.silu(self.fc12(x))
        )


class NomicBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        intermediate_size,
        rope_theta,
        eps,
    ):
        super().__init__()

        self.attn = NomicAttention(
            hidden_size,
            num_heads,
            rope_theta,
        )

        self.norm1 = nn.LayerNorm(
            hidden_size,
            eps=eps,
        )

        self.norm2 = nn.LayerNorm(
            hidden_size,
            eps=eps,
        )

        self.mlp = NomicMLP(
            hidden_size,
            intermediate_size,
        )

    def __call__(self, x, attention_mask=None):
        # NomicBERT v1.5 uses post-normalization.
        attn_out = self.attn(
            x,
            attention_mask,
        )

        x = self.norm1(x + attn_out)

        mlp_out = self.mlp(x)

        x = self.norm2(x + mlp_out)

        return x


class NomicBert(nn.Module):
    def __init__(
        self,
        vocab_size=30528,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        intermediate_size=3072,
        max_position_embeddings=2048,
        type_vocab_size=2,
        rope_theta=1000.0,
        eps=1e-12,
    ):
        super().__init__()

        self.hidden_size = hidden_size

        self.word_embeddings = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.token_type_embeddings = nn.Embedding(
            type_vocab_size,
            hidden_size,
        )

        self.emb_ln = nn.LayerNorm(
            hidden_size,
            eps=eps,
        )

        self.layers = [
            NomicBlock(
                hidden_size,
                num_heads,
                intermediate_size,
                rope_theta,
                eps,
            )
            for _ in range(num_layers)
        ]

    def __call__(
        self,
        input_ids,
        token_type_ids=None,
        attention_mask=None,
    ):
        B, T = input_ids.shape

        x = self.word_embeddings(input_ids)

        if token_type_ids is not None:
            x = x + self.token_type_embeddings(
                token_type_ids
            )

        x = self.emb_ln(x)

        additive_mask = None

        if attention_mask is not None:
            additive_mask = (
                (1.0 - attention_mask.astype(mx.float32))
                * -1e9
            )

            additive_mask = additive_mask[:, None, None, :]

        for layer in self.layers:
            x = layer(
                x,
                additive_mask,
            )

        return x


def mean_pool(hidden_states, attention_mask):
    mask = attention_mask.astype(hidden_states.dtype)
    mask = mask[..., None]

    summed = mx.sum(
        hidden_states * mask,
        axis=1,
    )

    counts = mx.maximum(
        mx.sum(mask, axis=1),
        mx.array(1.0, dtype=hidden_states.dtype),
    )

    return summed / counts


def normalize_embeddings(x):
    return x / mx.maximum(
        mx.linalg.norm(x, axis=-1, keepdims=True),
        mx.array(1e-12, dtype=x.dtype),
    )
