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

def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def compare(name, hf, mlx):
    hf = np.asarray(hf, dtype=np.float32)
    mlx = np.asarray(mlx, dtype=np.float32)

    print(f"\n{name}")
    print("-" * 70)
    print("shape       :", hf.shape, mlx.shape)
    print("max diff    :", np.max(np.abs(hf - mlx)))
    print("mean diff   :", np.mean(np.abs(hf - mlx)))
    print("cosine      :", cosine(hf, mlx))

tokenizer = AutoTokenizer.from_pretrained(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)

enc = tokenizer(
    TEXT,
    return_tensors="pt",
)

input_ids = enc["input_ids"]
attention_mask = enc["attention_mask"]

# ------------------------------------------------------------
# HF
# ------------------------------------------------------------

hf = AutoModel.from_pretrained(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)
hf.eval()

with torch.no_grad():
    hf_x = hf.embeddings(input_ids=input_ids)
    hf_x = hf.emb_ln(hf_x)

    hf_layer = hf.encoder.layers[0]

    hf_attn = hf_layer.attn(
        hf_x,
        attention_mask=hf.get_extended_attention_mask(
            attention_mask,
            hf_x.shape[:-1],
        ),
    )

    hf_after_attn = hf_layer.norm1(
        hf_x + hf_attn
    )

    hf_mlp = hf_layer.mlp(hf_after_attn)

    hf_out = hf_layer.norm2(
        hf_after_attn + hf_mlp
    )

# ------------------------------------------------------------
# MLX
# ------------------------------------------------------------

mlx = NomicBert()

weights = mx.load(
    os.path.join(MODEL_DIR, "model.safetensors")
)
mlx.load_weights(list(weights.items()))

ids = mx.array(input_ids.numpy())
mask = mx.array(attention_mask.numpy())
types = mx.zeros_like(ids)

mlx_x = mlx.word_embeddings(ids)
mlx_x = mlx_x + mlx.token_type_embeddings(types)
mlx_x = mlx.emb_ln(mlx_x)

mx.eval(mlx_x)

layer = mlx.layers[0]

# MLX additive attention mask
mlx_mask = (
    (1.0 - mask.astype(mx.float32)) * -1e9
)
mlx_mask = mlx_mask[:, None, None, :]

# Run attention directly
mlx_attn = layer.attn(
    mlx_x,
    mlx_mask,
)

mx.eval(mlx_attn)

mlx_after_attn = layer.norm1(
    mlx_x + mlx_attn
)

mx.eval(mlx_after_attn)

mlx_mlp = layer.mlp(
    mlx_after_attn
)

mx.eval(mlx_mlp)

mlx_out = layer.norm2(
    mlx_after_attn + mlx_mlp
)

mx.eval(mlx_out)

# ------------------------------------------------------------
# COMPARE
# ------------------------------------------------------------

compare(
    "INPUT TO LAYER 0",
    hf_x.numpy(),
    mlx_x,
)

compare(
    "ATTENTION OUTPUT",
    hf_attn.numpy(),
    mlx_attn,
)

compare(
    "AFTER NORM1",
    hf_after_attn.numpy(),
    mlx_after_attn,
)

compare(
    "MLP OUTPUT",
    hf_mlp.numpy(),
    mlx_mlp,
)

compare(
    "LAYER 0 OUTPUT",
    hf_out.numpy(),
    mlx_out,
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
