import sys
import numpy as np
import torch
import mlx.core as mx

sys.path.insert(
    0,
    "/Users/rb/.omlx/models/nomic-embed-text-v1.5"
)

from model import NomicBert

from transformers import AutoTokenizer
from transformers import AutoModel

MODEL_DIR = "/Users/rb/.omlx/models/nomic-embed-text-v1.5"

print("=" * 70)
print("LOADING")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

hf = AutoModel.from_pretrained(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)

hf.eval()

mlx = NomicBert()

weights = mx.load(
    MODEL_DIR + "/model.safetensors"
)

mlx.load_weights(
    list(weights.items())
)

# ------------------------------------------------------------
# TOKENIZE
# ------------------------------------------------------------

text = "What does this model understand?"

enc = tokenizer(
    text,
    return_tensors="pt",
)

input_ids = enc["input_ids"]
attention_mask = enc["attention_mask"].bool()

token_type_ids = torch.zeros_like(input_ids)

ids_mlx = mx.array(
    input_ids.numpy()
)

types_mlx = mx.array(
    token_type_ids.numpy()
)

mask_mlx = mx.array(
    attention_mask.numpy()
)

# ------------------------------------------------------------
# EMBEDDING STAGE
# ------------------------------------------------------------

with torch.no_grad():

    hf_x = hf.embeddings(
        input_ids=input_ids,
        token_type_ids=token_type_ids,
    )

mlx_x = mlx.word_embeddings(ids_mlx)
mlx_x = mlx_x + mlx.token_type_embeddings(types_mlx)
mlx_x = mlx.emb_ln(mlx_x)

mx.eval(mlx_x)

# ------------------------------------------------------------
# COMPARISON
# ------------------------------------------------------------

def compare(name, a, b):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    diff = np.abs(a - b)

    aa = a.reshape(-1)
    bb = b.reshape(-1)

    cosine = np.dot(aa, bb) / (
        np.linalg.norm(aa) *
        np.linalg.norm(bb)
    )

    print(
        f"{name:8s} | "
        f"max={diff.max():.6f} | "
        f"mean={diff.mean():.6f} | "
        f"cosine={cosine:.9f}"
    )

# ------------------------------------------------------------
# LAYER BY LAYER
# ------------------------------------------------------------

# ------------------------------------------------------------
# EMBEDDING STAGE
# ------------------------------------------------------------

with torch.no_grad():
    hf_word = hf.embeddings.word_embeddings(input_ids)
    hf_type = hf.embeddings.token_type_embeddings(
        torch.zeros_like(input_ids)
    )
    hf_emb = hf_word + hf_type
    hf_emb_ln = hf.emb_ln(hf_emb)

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

compare(
    "EMBEDDING LN -> LAYER 0 INPUT",
    hf_emb_ln.detach().cpu().numpy(),
    mlx_emb_ln,
)

print()
print("=" * 70)
print("LAYER 0 EXACT POST-NORM DIAGNOSTIC")
print("=" * 70)

# ------------------------------------------------------------
# Start from the already verified embedding output
# ------------------------------------------------------------

hf_x = hf_emb_ln
mlx_x = mlx_emb_ln

layer = hf.encoder.layers[0]
mlx_layer = mlx.layers[0]

# ------------------------------------------------------------
# HF ATTENTION
# ------------------------------------------------------------

with torch.no_grad():
    hf_attn = layer.attn(
        hf_x,
        attention_mask=None,
        is_padded_inputs=True,
    )

# ------------------------------------------------------------
# MLX ATTENTION
# ------------------------------------------------------------

mlx_attn = mlx_layer.attn(
    mlx_x,
    mask_mlx,
)

mx.eval(mlx_attn)

compare(
    "ATTENTION OUTPUT",
    hf_attn.detach().cpu().numpy(),
    mlx_attn,
)

# ------------------------------------------------------------
# RESIDUAL 1
# HF: attention + original hidden states
# ------------------------------------------------------------

with torch.no_grad():
    hf_res1 = hf_attn + hf_x

mlx_res1 = mlx_attn + mlx_x

mx.eval(mlx_res1)

compare(
    "RESIDUAL 1",
    hf_res1.detach().cpu().numpy(),
    mlx_res1,
)

# ------------------------------------------------------------
# NORM 1
# ------------------------------------------------------------

with torch.no_grad():
    hf_norm1 = layer.norm1(hf_res1)

mlx_norm1 = mlx_layer.norm1(mlx_res1)

mx.eval(mlx_norm1)

compare(
    "NORM 1",
    hf_norm1.detach().cpu().numpy(),
    mlx_norm1,
)

# ------------------------------------------------------------
# HF MLP
# ------------------------------------------------------------

with torch.no_grad():
    hf_mlp = layer.mlp(hf_norm1)

# ------------------------------------------------------------
# MLX MLP
# ------------------------------------------------------------

mlx_mlp = mlx_layer.mlp(mlx_norm1)

mx.eval(mlx_mlp)

compare(
    "MLP OUTPUT",
    hf_mlp.detach().cpu().numpy(),
    mlx_mlp,
)

# ------------------------------------------------------------
# RESIDUAL 2
# HF: MLP + normalized attention residual
# ------------------------------------------------------------

with torch.no_grad():
    hf_res2 = hf_mlp + hf_norm1

mlx_res2 = mlx_mlp + mlx_norm1

mx.eval(mlx_res2)

compare(
    "RESIDUAL 2",
    hf_res2.detach().cpu().numpy(),
    mlx_res2,
)

# ------------------------------------------------------------
# NORM 2 / FINAL LAYER OUTPUT
# ------------------------------------------------------------

with torch.no_grad():
    hf_final = layer.norm2(hf_res2)

mlx_final = mlx_layer.norm2(mlx_res2)

mx.eval(mlx_final)

compare(
    "FINAL LAYER 0",
    hf_final.detach().cpu().numpy(),
    mlx_final,
)

print("=" * 70)
print("DONE")
print("=" * 70)

# ============================================================
# FULL 12-LAYER HF vs MLX
# ============================================================

print()
print("=" * 70)
print("FULL 12-LAYER HF vs MLX")
print("=" * 70)

# Start both from the already verified Layer-0 input
hf_full = hf_emb_ln
mlx_full = mlx_emb_ln

for i in range(len(mlx.layers)):
    layer = hf.encoder.layers[i]
    mlx_layer = mlx.layers[i]

    # --------------------------------------------------------
    # HF: exact NomicBERT post-norm block
    # --------------------------------------------------------
    with torch.no_grad():
        hf_attn = layer.attn(
            hf_full,
            attention_mask=None,
            is_padded_inputs=True,
        )

        hf_full = layer.norm1(
            hf_full + hf_attn
        )

        hf_mlp = layer.mlp(hf_full)

        hf_full = layer.norm2(
            hf_full + hf_mlp
        )

    # --------------------------------------------------------
    # MLX: exact same post-norm block
    # --------------------------------------------------------
    mlx_attn = mlx_layer.attn(
        mlx_full,
        mask_mlx,
    )

    mlx_full = mlx_layer.norm1(
        mlx_full + mlx_attn
    )

    mlx_mlp = mlx_layer.mlp(mlx_full)

    mlx_full = mlx_layer.norm2(
        mlx_full + mlx_mlp
    )

    mx.eval(mlx_full)

    compare(
        f"Layer {i:02d}",
        hf_full.detach().cpu().numpy(),
        mlx_full,
    )

print("=" * 70)
print("DONE")
print("=" * 70)

# ============================================================
# MLX EMBEDDING HELPERS
# ============================================================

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


# ============================================================
# FINAL EMBEDDING HF vs MLX
# ============================================================

print()
print("=" * 70)
print("FINAL EMBEDDING HF vs MLX")
print("=" * 70)

# ------------------------------------------------------------
# HF final hidden states
# We already computed the exact 12-layer output above:
#     hf_full
# ------------------------------------------------------------

# HF mean pooling
with torch.no_grad():
    hf_mask = attention_mask.to(dtype=hf_full.dtype).unsqueeze(-1)

    hf_sum = (hf_full * hf_mask).sum(dim=1)

    hf_count = torch.clamp(
        hf_mask.sum(dim=1),
        min=1.0,
    )

    hf_embedding = hf_sum / hf_count

    # L2 normalization
    hf_embedding = hf_embedding / torch.clamp(
        torch.linalg.norm(
            hf_embedding,
            dim=-1,
            keepdim=True,
        ),
        min=1e-12,
    )

# ------------------------------------------------------------
# MLX final hidden states
# ------------------------------------------------------------

mlx_embedding = mean_pool(
    mlx_full,
    mask_mlx,
)

mlx_embedding = normalize_embeddings(
    mlx_embedding,
)

mx.eval(mlx_embedding)

compare(
    "FINAL EMBEDDING",
    hf_embedding.detach().cpu().numpy(),
    mlx_embedding,
)

print("=" * 70)
print("DONE")
print("=" * 70)
