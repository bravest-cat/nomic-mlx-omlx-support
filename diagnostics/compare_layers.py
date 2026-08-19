import os
import sys
import numpy as np
import torch
import mlx.core as mx

MODEL_DIR = os.path.expanduser("~/.omlx/models/nomic-embed-text-v1.5")
sys.path.insert(0, MODEL_DIR)

from transformers import AutoModel, AutoTokenizer
from model import NomicBert

TEXT = "What processor does Apple's Mac mini use?"

def compare(name, hf, mlx):
    hf = np.asarray(hf, dtype=np.float32)
    mlx = np.asarray(mlx, dtype=np.float32)

    diff = np.abs(hf - mlx)

    cosine = np.dot(
        hf.reshape(-1),
        mlx.reshape(-1)
    ) / (
        np.linalg.norm(hf.reshape(-1)) *
        np.linalg.norm(mlx.reshape(-1))
    )

    print(f"\n{name}")
    print("-" * 70)
    print("HF shape :", hf.shape)
    print("MLX shape:", mlx.shape)
    print("max abs diff :", diff.max())
    print("mean abs diff:", diff.mean())
    print("cosine       :", cosine)

print("=" * 70)
print("TOKENIZER")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)

enc = tokenizer(
    TEXT,
    return_tensors="pt",
    padding=True,
    truncation=True,
)

input_ids = enc["input_ids"]
attention_mask = enc["attention_mask"]

print("Input IDs:", input_ids.shape)
print(input_ids)
print("Attention:", attention_mask)

print("\n" + "=" * 70)
print("LOADING HF")
print("=" * 70)

hf = AutoModel.from_pretrained(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)
hf.eval()

print("\n" + "=" * 70)
print("LOADING MLX")
print("=" * 70)

mlx = NomicBert()

weights = mx.load(
    os.path.join(MODEL_DIR, "model.safetensors")
)

mlx.load_weights(list(weights.items()))

print("MLX weights loaded:", len(weights))

# ------------------------------------------------------------
# SAME INPUTS FOR BOTH
# ------------------------------------------------------------

ids_mlx = mx.array(input_ids.numpy())
mask_mlx = mx.array(attention_mask.numpy())
types_mlx = mx.zeros_like(ids_mlx)

# ------------------------------------------------------------
# HF EMBEDDING STAGE
# ------------------------------------------------------------

with torch.no_grad():
    hf_word = hf.embeddings.word_embeddings(input_ids)
    hf_type = hf.embeddings.token_type_embeddings(
        torch.zeros_like(input_ids)
    )

    hf_emb = hf_word + hf_type
    hf_emb_ln = hf.emb_ln(hf_emb)

# ------------------------------------------------------------
# MLX EMBEDDING STAGE
# ------------------------------------------------------------

mlx_word = mlx.word_embeddings(ids_mlx)
mlx_type = mlx.token_type_embeddings(types_mlx)

mlx_emb = mlx_word + mlx_type
mlx_emb_ln = mlx.emb_ln(mlx_emb)

mx.eval(
    mlx_word,
    mlx_type,
    mlx_emb,
    mlx_emb_ln,
)

# ------------------------------------------------------------
# COMPARE
# ------------------------------------------------------------

compare(
    "WORD EMBEDDINGS",
    hf_word.numpy(),
    mlx_word,
)

compare(
    "TOKEN TYPE EMBEDDINGS",
    hf_type.numpy(),
    mlx_type,
)

compare(
    "WORD + TOKEN TYPE",
    hf_emb.numpy(),
    mlx_emb,
)

compare(
    "AFTER EMBEDDING LAYER NORM",
    hf_emb_ln.numpy(),
    mlx_emb_ln,
)

print("\n" + "=" * 70)
print("FIRST 5 TOKENS — AFTER EMBEDDING LN")
print("=" * 70)

print("\nHF:")
print(hf_emb_ln[0, :5, :10].numpy())

print("\nMLX:")
print(np.array(mlx_emb_ln[0, :5, :10]))

# ------------------------------------------------------------
# ATTENTION INTERNAL DIAGNOSTIC
# ------------------------------------------------------------

print("=" * 70)
print("ATTENTION INTERNAL DIAGNOSTIC")
print("=" * 70)

hf_x = hf_emb_ln
mlx_x = mlx_emb_ln

num_heads = 12
head_dim = 768 // num_heads
scale = head_dim ** -0.5
rope_theta = 1000.0

# HF QKV
with torch.no_grad():
    hf_qkv = hf.encoder.layers[0].attn.Wqkv(hf_x)
    hf_qkv = hf_qkv.reshape(
        1, hf_x.shape[1], 3, num_heads, head_dim
    )

hf_q = hf_qkv[:, :, 0].permute(0, 2, 1, 3)
hf_k = hf_qkv[:, :, 1].permute(0, 2, 1, 3)
hf_v = hf_qkv[:, :, 2].permute(0, 2, 1, 3)

# MLX QKV
mlx_qkv = mlx.layers[0].attn.Wqkv(mlx_x)
mlx_qkv = mlx_qkv.reshape(
    1, mlx_x.shape[1], 3, num_heads, head_dim
)

mlx_q = mlx_qkv[:, :, 0].transpose(0, 2, 1, 3)
mlx_k = mlx_qkv[:, :, 1].transpose(0, 2, 1, 3)
mlx_v = mlx_qkv[:, :, 2].transpose(0, 2, 1, 3)

mx.eval(mlx_q, mlx_k, mlx_v)

compare("Q BEFORE ROPE", hf_q.detach().cpu().numpy(), mlx_q)
compare("K BEFORE ROPE", hf_k.detach().cpu().numpy(), mlx_k)
compare("V", hf_v.detach().cpu().numpy(), mlx_v)

# ------------------------------------------------------------
# RoPE
# ------------------------------------------------------------

def rope_torch(x):
    seq_len = x.shape[2]
    half = head_dim // 2

    positions = torch.arange(
        seq_len,
        dtype=torch.float32,
        device=x.device,
    )

    inv_freq = 1.0 / (
        rope_theta ** (
            torch.arange(
                0,
                head_dim,
                2,
                dtype=torch.float32,
                device=x.device,
            ) / head_dim
        )
    )

    freqs = positions[:, None] * inv_freq[None, :]
    cos = torch.cos(freqs)[None, None, :, :]
    sin = torch.sin(freqs)[None, None, :, :]

    x1 = x[..., :half]
    x2 = x[..., half:]

    return torch.cat(
        [
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos,
        ],
        dim=-1,
    )

hf_q_rope = rope_torch(hf_q)
hf_k_rope = rope_torch(hf_k)

mlx_q_rope = mlx.layers[0].attn.rope(mlx_q)
mlx_k_rope = mlx.layers[0].attn.rope(mlx_k)

mx.eval(mlx_q_rope, mlx_k_rope)

compare(
    "Q AFTER ROPE",
    hf_q_rope.detach().cpu().numpy(),
    mlx_q_rope,
)

compare(
    "K AFTER ROPE",
    hf_k_rope.detach().cpu().numpy(),
    mlx_k_rope,
)

# ------------------------------------------------------------
# ATTENTION SCORES
# ------------------------------------------------------------

hf_scores = (
    hf_q_rope @ hf_k_rope.transpose(-1, -2)
) * scale

mlx_scores = (
    mlx_q_rope @ mlx_k_rope.transpose(0, 1, 3, 2)
) * scale

mx.eval(mlx_scores)

compare(
    "ATTENTION SCORES",
    hf_scores.detach().cpu().numpy(),
    mlx_scores,
)

# ------------------------------------------------------------
# SOFTMAX
# ------------------------------------------------------------

hf_weights = torch.softmax(
    hf_scores.float(),
    dim=-1,
)

mlx_weights = mx.softmax(
    mlx_scores.astype(mx.float32),
    axis=-1,
)

mx.eval(mlx_weights)

compare(
    "ATTENTION SOFTMAX",
    hf_weights.detach().cpu().numpy(),
    mlx_weights,
)

# ------------------------------------------------------------
# ATTENTION @ V
# ------------------------------------------------------------

hf_context = hf_weights @ hf_v
mlx_context = mlx_weights @ mlx_v

mx.eval(mlx_context)

compare(
    "ATTENTION @ V",
    hf_context.detach().cpu().numpy(),
    mlx_context,
)

# ------------------------------------------------------------
# OUT PROJECTION
# ------------------------------------------------------------

hf_context_out = hf_context.transpose(1, 2).reshape(
    1, hf_x.shape[1], 768
)

mlx_context_out = mlx_context.transpose(
    0, 2, 1, 3
).reshape(
    1, mlx_x.shape[1], 768
)

with torch.no_grad():
    hf_attn_out = hf.encoder.layers[0].attn.out_proj(
        hf_context_out
    )

mlx_attn_out = mlx.layers[0].attn.out_proj(
    mlx_context_out
)

mx.eval(mlx_attn_out)

compare(
    "OUT PROJECTION",
    hf_attn_out.detach().cpu().numpy(),
    mlx_attn_out,
)

print("=" * 70)
print("END ATTENTION INTERNAL DIAGNOSTIC")
print("=" * 70)

print("=" * 70)
print("MLP INTERNAL DIAGNOSTIC")
print("=" * 70)

# HF
with torch.no_grad():

    hf_attn = hf.encoder.layers[0].attn(
        hf_emb_ln,
        attention_mask=attention_mask[:, None, None, :].to(dtype=torch.float32),
        is_padded_inputs=True,
    )

    hf_norm1 = hf.encoder.layers[0].norm1(
        (hf_attn + hf_emb_ln).to(
            dtype=hf.encoder.layers[0].norm1.weight.dtype
        )
    )

    hf_x = hf_norm1

    hf_y = hf.encoder.layers[0].mlp.fc11(hf_x)
    hf_gate = hf.encoder.layers[0].mlp.fc12(hf_x)
    hf_silu = torch.nn.functional.silu(hf_gate)
    hf_mul = hf_y * hf_silu
    hf_out = hf.encoder.layers[0].mlp.fc2(hf_mul)

# MLX gets the EXACT SAME HF tensor
mlx_x = mx.array(
    hf_x.detach().cpu().numpy()
)

mlx_layer = mlx.layers[0]

mlx_y = mlx_layer.mlp.fc11(mlx_x)
mlx_gate = mlx_layer.mlp.fc12(mlx_x)
mlx_silu = mx.sigmoid(mlx_gate) * mlx_gate
mlx_mul = mlx_y * mlx_silu
mlx_out = mlx_layer.mlp.fc2(mlx_mul)

mx.eval(
    mlx_y,
    mlx_gate,
    mlx_silu,
    mlx_mul,
    mlx_out,
)

def compare(name, a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    print("\n" + name)
    print("-" * 70)
    print("max diff :", np.max(np.abs(a - b)))
    print("mean diff:", np.mean(np.abs(a - b)))

    aa = a.reshape(-1)
    bb = b.reshape(-1)

    print(
        "cosine   :",
        np.dot(aa, bb) /
        (np.linalg.norm(aa) * np.linalg.norm(bb))
    )

compare(
    "FC11",
    hf_y.cpu().numpy(),
    mlx_y,
)

compare(
    "FC12 / GATE",
    hf_gate.cpu().numpy(),
    mlx_gate,
)

compare(
    "SILU",
    hf_silu.cpu().numpy(),
    mlx_silu,
)

compare(
    "GATED PRODUCT",
    hf_mul.cpu().numpy(),
    mlx_mul,
)

compare(
    "FC2 / FINAL MLP",
    hf_out.cpu().numpy(),
    mlx_out,
)
print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print("=" * 70)
print("ACTUAL MLX-vs-HF MLP INPUT DIAGNOSTIC")
print("=" * 70)

# ------------------------------------------------------------
# HF: actual input entering MLP
# ------------------------------------------------------------

with torch.no_grad():
    hf_attn_real = hf.encoder.layers[0].attn(
        hf_emb_ln,
        attention_mask=attention_mask.to(dtype=hf_emb_ln.dtype),
    )[0]

    hf_after_norm1_real = hf.encoder.layers[0].norm1(
        hf_emb_ln + hf_attn_real
    )

# ------------------------------------------------------------
# MLX: actual input entering MLP
# ------------------------------------------------------------

mlx_attn_real = mlx.layers[0].attn(
    mlx_emb_ln,
    mask_mlx,
)

mlx_after_norm1_real = mlx.layers[0].norm1(
    mlx_emb_ln + mlx_attn_real
)

mx.eval(
    mlx_attn_real,
    mlx_after_norm1_real,
)

compare(
    "ACTUAL INPUT TO MLP / AFTER NORM1",
    hf_after_norm1_real.detach().cpu().numpy(),
    mlx_after_norm1_real,
)

# ------------------------------------------------------------
# MLP using each implementation's ACTUAL input
# ------------------------------------------------------------

with torch.no_grad():
    hf_y_real = hf.encoder.layers[0].mlp.fc11(
        hf_after_norm1_real
    )

    hf_gate_real = hf.encoder.layers[0].mlp.fc12(
        hf_after_norm1_real
    )

    hf_silu_real = torch.nn.functional.silu(
        hf_gate_real
    )

    hf_mul_real = hf_y_real * hf_silu_real

    hf_out_real = hf.encoder.layers[0].mlp.fc2(
        hf_mul_real
    )

mlx_y_real = mlx.layers[0].mlp.fc11(
    mlx_after_norm1_real
)

mlx_gate_real = mlx.layers[0].mlp.fc12(
    mlx_after_norm1_real
)

mlx_silu_real = (
    mx.sigmoid(mlx_gate_real) *
    mlx_gate_real
)

mlx_mul_real = (
    mlx_y_real *
    mlx_silu_real
)

mlx_out_real = mlx.layers[0].mlp.fc2(
    mlx_mul_real
)

mx.eval(
    mlx_y_real,
    mlx_gate_real,
    mlx_silu_real,
    mlx_mul_real,
    mlx_out_real,
)

compare(
    "REAL FC11",
    hf_y_real.detach().cpu().numpy(),
    mlx_y_real,
)

compare(
    "REAL FC12 / GATE",
    hf_gate_real.detach().cpu().numpy(),
    mlx_gate_real,
)

compare(
    "REAL SILU",
    hf_silu_real.detach().cpu().numpy(),
    mlx_silu_real,
)

compare(
    "REAL GATED PRODUCT",
    hf_mul_real.detach().cpu().numpy(),
    mlx_mul_real,
)

compare(
    "REAL FC2 / FINAL MLP",
    hf_out_real.detach().cpu().numpy(),
    mlx_out_real,
)

print("=" * 70)
print("END ACTUAL MLP DIAGNOSTIC")
print("=" * 70)

print("=" * 70)
print("FINAL EMBEDDING PIPELINE DIAGNOSTIC")
print("=" * 70)

# ------------------------------------------------------------
# FULL HF HIDDEN STATES
# ------------------------------------------------------------

with torch.no_grad():
    hf_outputs = hf(
        input_ids=input_ids,
        token_type_ids=torch.zeros_like(input_ids),
        attention_mask=attention_mask,
    )

    hf_hidden = hf_outputs.last_hidden_state

# ------------------------------------------------------------
# FULL MLX HIDDEN STATES
# ------------------------------------------------------------

mlx_hidden = mlx(
    ids_mlx,
    types_mlx,
    mask_mlx,
)

mx.eval(mlx_hidden)

compare(
    "FINAL HIDDEN STATES",
    hf_hidden.detach().cpu().numpy(),
    mlx_hidden,
)

# ------------------------------------------------------------
# MEAN POOLING
# ------------------------------------------------------------

with torch.no_grad():
    hf_mask = attention_mask.to(
        dtype=hf_hidden.dtype
    ).unsqueeze(-1)

    hf_sum = torch.sum(
        hf_hidden * hf_mask,
        dim=1,
    )

    hf_count = torch.clamp(
        hf_mask.sum(dim=1),
        min=1e-9,
    )

    hf_pooled = hf_sum / hf_count

mlx_pooled = mean_pool(
    mlx_hidden,
    mask_mlx,
)

mx.eval(mlx_pooled)

compare(
    "MEAN POOLED",
    hf_pooled.detach().cpu().numpy(),
    mlx_pooled,
)

# ------------------------------------------------------------
# NORMALIZATION
# ------------------------------------------------------------

with torch.no_grad():
    hf_final = torch.nn.functional.normalize(
        hf_pooled,
        p=2,
        dim=-1,
    )

mlx_final = normalize_embeddings(
    mlx_pooled,
)

mx.eval(mlx_final)

compare(
    "FINAL NORMALIZED EMBEDDING",
    hf_final.detach().cpu().numpy(),
    mlx_final,
)

# ------------------------------------------------------------
# PAIRWISE COSINE
# ------------------------------------------------------------

hf_np = hf_final.detach().cpu().numpy()
mlx_np = np.array(mlx_final)

print("=" * 70)
print("PAIRWISE FINAL EMBEDDING COSINE")
print("=" * 70)

hf_norm = hf_np / np.linalg.norm(
    hf_np,
    axis=-1,
    keepdims=True,
)

mlx_norm = mlx_np / np.linalg.norm(
    mlx_np,
    axis=-1,
    keepdims=True,
)

print("\nHF:")
print(hf_norm @ hf_norm.T)

print("\nMLX:")
print(mlx_norm @ mlx_norm.T)

print("=" * 70)
print("END FINAL EMBEDDING DIAGNOSTIC")
print("=" * 70)


print("=" * 70)
print("LAYER-BY-LAYER HF vs MLX DIAGNOSTIC")
print("=" * 70)

# HF layer-by-layer
with torch.no_grad():
    hf_x = hf.embeddings(
        input_ids=input_ids,
        token_type_ids=torch.zeros_like(input_ids),
    )

    hf_states = []

    for i, layer in enumerate(hf.encoder.layers):
        hf_x = layer(
            hf_x,
            attention_mask=hf_attention_mask,
        )
        hf_states.append(
            hf_x.detach().cpu().numpy()
        )

# MLX layer-by-layer
mlx_x = mlx.word_embeddings(ids_mlx)
mlx_x = mlx_x + mlx.token_type_embeddings(types_mlx)
mlx_x = mlx.emb_ln(mlx_x)

mx.eval(mlx_x)

mlx_states = []

for i, layer in enumerate(mlx.layers):
    mlx_x = layer(
        mlx_x,
        mask_mlx,
    )

    mx.eval(mlx_x)

    mlx_states.append(
        np.array(mlx_x)
    )

# Compare every layer
for i in range(len(hf_states)):

    a = hf_states[i]
    b = mlx_states[i]

    diff = np.abs(a - b)

    aa = a.reshape(-1)
    bb = b.reshape(-1)

    cosine = np.dot(aa, bb) / (
        np.linalg.norm(aa) *
        np.linalg.norm(bb)
    )

    print(
        f"Layer {i:02d} | "
        f"max={diff.max():.6f} | "
        f"mean={diff.mean():.6f} | "
        f"cosine={cosine:.9f}"
    )

print("=" * 70)
print("END LAYER-BY-LAYER DIAGNOSTIC")
print("=" * 70)

