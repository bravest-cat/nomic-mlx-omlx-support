import os
import time
import gc
import numpy as np
import torch
import mlx.core as mx

from transformers import AutoTokenizer, AutoModel

from model import NomicBert, mean_pool, normalize_embeddings


def torch_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.to(dtype=hidden_states.dtype).unsqueeze(-1)
    summed = torch.sum(hidden_states * mask, dim=1)
    counts = torch.clamp(
        torch.sum(mask, dim=1),
        min=1.0,
    )
    return summed / counts


def torch_normalize_embeddings(x):
    # Nomic v1.5:
    # mean pool -> LayerNorm -> L2 normalize
    x = torch.nn.functional.layer_norm(
        x,
        normalized_shape=(x.shape[-1],),
    )
    return x / torch.clamp(
        torch.linalg.norm(x, dim=-1, keepdim=True),
        min=1e-12,
    )


MODEL_DIR = os.path.expanduser(
    "~/.omlx/models/nomic-embed-text-v1.5"
)

TEXTS = [
    "What does this model understand?",
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning models transform text into numerical representations.",
    "Semantic search finds documents with similar meanings.",
    "Embeddings allow computers to compare the meaning of different sentences.",
    "Nomic Embed is designed for high quality text representations.",
    "Apple silicon provides unified memory for CPU and GPU workloads.",
    "This is a benchmark comparing PyTorch and MLX inference.",
] * 64

BATCH_SIZES = [1, 8, 16, 32]
WARMUP = 3
RUNS = 10
MAX_LENGTH = 512


def cosine_rows(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)

    return num / np.maximum(den, 1e-12)


def make_batches(batch_size):
    return [
        TEXTS[i:i + batch_size]
        for i in range(0, len(TEXTS), batch_size)
    ]


print("=" * 70)
print("NOMIC EMBED TEXT v1.5")
print("HF PyTorch vs MLX END-TO-END BENCHMARK")
print("=" * 70)

print()
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)

print("Loading HF model...")
hf = AutoModel.from_pretrained(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)

hf.eval()

print("Loading MLX model...")
mlx = NomicBert()

weights = mx.load(
    os.path.join(MODEL_DIR, "model.safetensors")
)

mlx.load_weights(list(weights.items()))

print()
print("<All keys matched successfully>")

print()
print("=" * 70)
print("MODEL")
print("=" * 70)

print("HF :", type(hf).__name__)
print("MLX:", type(mlx).__name__)
print("Texts:", len(TEXTS))
print("Warmup:", WARMUP)
print("Timed runs:", RUNS)

# ============================================================
# PREPARE ALL TOKENIZED DATA
# ============================================================

encoded = {}

for batch_size in BATCH_SIZES:
    batches = make_batches(batch_size)

    encoded[batch_size] = []

    for texts in batches:
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded[batch_size].append(enc)


# ============================================================
# HF BENCHMARK
# ============================================================

def benchmark_hf(batch_size):

    batches = encoded[batch_size]

    # Warmup
    with torch.no_grad():
        for enc in batches[:WARMUP]:
            out = hf(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            )

            pooled = torch_mean_pool(
                out.last_hidden_state,
                enc["attention_mask"],
            )

            pooled = torch_normalize_embeddings(pooled)

    times = []
    embeddings = []

    with torch.no_grad():

        for _ in range(RUNS):

            start = time.perf_counter()

            run_embeddings = []

            for enc in batches:

                out = hf(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )

                pooled = torch_mean_pool(
                    out.last_hidden_state,
                    enc["attention_mask"],
                )

                pooled = torch_normalize_embeddings(pooled)

                run_embeddings.append(
                    pooled.detach().cpu().numpy()
                )

            elapsed = time.perf_counter() - start

            times.append(elapsed)

            embeddings = run_embeddings

    # One final deterministic pass for comparison
    final_embeddings = []

    with torch.no_grad():

        for enc in batches:

            out = hf(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            )

            pooled = torch_mean_pool(
                out.last_hidden_state,
                enc["attention_mask"],
            )

            pooled = torch_normalize_embeddings(pooled)

            final_embeddings.append(
                pooled.detach().cpu().numpy()
            )

    final_embeddings = np.concatenate(
        final_embeddings,
        axis=0,
    )

    return (
        np.median(times),
        final_embeddings,
    )


# ============================================================
# MLX BENCHMARK
# ============================================================

def benchmark_mlx(batch_size):

    batches = encoded[batch_size]

    # Warmup
    for enc in batches[:WARMUP]:

        ids = mx.array(
            enc["input_ids"].numpy()
        )

        mask = mx.array(
            enc["attention_mask"].numpy()
        )

        types = mx.zeros_like(ids)

        out = mlx(
            ids,
            types,
            mask,
        )

        pooled = mean_pool(
            out,
            mask,
        )

        pooled = normalize_embeddings(pooled)

        mx.eval(pooled)

    times = []
    embeddings = []

    for _ in range(RUNS):

        start = time.perf_counter()

        run_embeddings = []

        for enc in batches:

            ids = mx.array(
                enc["input_ids"].numpy()
            )

            mask = mx.array(
                enc["attention_mask"].numpy()
            )

            types = mx.zeros_like(ids)

            out = mlx(
                ids,
                types,
                mask,
            )

            pooled = mean_pool(
                out,
                mask,
            )

            pooled = normalize_embeddings(pooled)

            mx.eval(pooled)

            run_embeddings.append(
                np.array(pooled)
            )

        elapsed = time.perf_counter() - start

        times.append(elapsed)

        embeddings = run_embeddings

    # Final deterministic pass
    final_embeddings = []

    for enc in batches:

        ids = mx.array(
            enc["input_ids"].numpy()
        )

        mask = mx.array(
            enc["attention_mask"].numpy()
        )

        types = mx.zeros_like(ids)

        out = mlx(
            ids,
            types,
            mask,
        )

        pooled = mean_pool(
            out,
            mask,
        )

        pooled = normalize_embeddings(pooled)

        mx.eval(pooled)

        final_embeddings.append(
            np.array(pooled)
        )

    final_embeddings = np.concatenate(
        final_embeddings,
        axis=0,
    )

    return (
        np.median(times),
        final_embeddings,
    )


# ============================================================
# RUN BENCHMARK
# ============================================================


# ============================================================
# HF vs MLX EMBEDDING PIPELINE DIAGNOSTIC
# ============================================================

print()
print("=" * 70)
print("HF vs MLX EMBEDDING PIPELINE DIAGNOSTIC")
print("=" * 70)

# Use one deterministic batch.
diag_enc = encoded[BATCH_SIZES[0]][0]

with torch.no_grad():
    diag_hf_out = hf(
        input_ids=diag_enc["input_ids"],
        attention_mask=diag_enc["attention_mask"],
    )

diag_ids = mx.array(diag_enc["input_ids"].numpy())
diag_mask = mx.array(diag_enc["attention_mask"].numpy())
diag_types = mx.zeros_like(diag_ids)

diag_mlx_out = mlx(
    diag_ids,
    diag_types,
    diag_mask,
)

mx.eval(diag_mlx_out)

# ------------------------------------------------------------
# 1. FINAL HIDDEN STATE
# ------------------------------------------------------------

hf_hidden = diag_hf_out.last_hidden_state.detach().cpu().numpy()
mlx_hidden = np.array(diag_mlx_out)

hidden_diff = np.abs(hf_hidden - mlx_hidden)

hf_hidden_flat = hf_hidden.reshape(-1)
mlx_hidden_flat = mlx_hidden.reshape(-1)

hidden_cos = np.dot(
    hf_hidden_flat,
    mlx_hidden_flat,
) / (
    np.linalg.norm(hf_hidden_flat)
    * np.linalg.norm(mlx_hidden_flat)
)

print()
print("1. FINAL HIDDEN STATE")
print(
    f"   max diff : {hidden_diff.max():.9f}"
)
print(
    f"   mean diff: {hidden_diff.mean():.9f}"
)
print(
    f"   cosine   : {hidden_cos:.9f}"
)

# ------------------------------------------------------------
# 2. MEAN POOLED VECTOR
# ------------------------------------------------------------

hf_pooled = torch_mean_pool(
    diag_hf_out.last_hidden_state,
    diag_enc["attention_mask"],
)

mlx_pooled = mean_pool(
    diag_mlx_out,
    diag_mask,
)

mx.eval(mlx_pooled)

hf_pooled_np = hf_pooled.detach().cpu().numpy()
mlx_pooled_np = np.array(mlx_pooled)

pooled_diff = np.abs(
    hf_pooled_np - mlx_pooled_np
)

pooled_cos = np.sum(
    hf_pooled_np * mlx_pooled_np,
    axis=-1,
) / (
    np.linalg.norm(hf_pooled_np, axis=-1)
    * np.linalg.norm(mlx_pooled_np, axis=-1)
)

print()
print("2. MEAN POOLED VECTOR")
print(
    f"   max diff : {pooled_diff.max():.9f}"
)
print(
    f"   mean diff: {pooled_diff.mean():.9f}"
)
print(
    f"   cosine   : {pooled_cos.mean():.9f}"
)

# ------------------------------------------------------------
# 3. FINAL NORMALIZED EMBEDDING
# ------------------------------------------------------------

hf_normalized = torch_normalize_embeddings(
    hf_pooled
)

mlx_normalized = normalize_embeddings(
    mlx_pooled
)

mx.eval(mlx_normalized)

hf_normalized_np = (
    hf_normalized.detach().cpu().numpy()
)

mlx_normalized_np = np.array(
    mlx_normalized
)

normalized_diff = np.abs(
    hf_normalized_np - mlx_normalized_np
)

normalized_cos = np.sum(
    hf_normalized_np * mlx_normalized_np,
    axis=-1,
)

print()
print("3. FINAL NORMALIZED EMBEDDING")
print(
    f"   max diff : {normalized_diff.max():.9f}"
)
print(
    f"   mean diff: {normalized_diff.mean():.9f}"
)
print(
    f"   cosine   : {normalized_cos.mean():.9f}"
)

print()
print("=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)
print()

results = []

print()
print("=" * 70)
print("BENCHMARK RESULTS")
print("=" * 70)

for batch_size in BATCH_SIZES:

    print()
    print("-" * 70)
    print(f"BATCH SIZE: {batch_size}")
    print("-" * 70)

    gc.collect()

    hf_time, hf_emb = benchmark_hf(batch_size)

    print(
        f"HF   : {hf_time:.4f}s | "
        f"{len(TEXTS) / hf_time:.2f} embeddings/sec"
    )

    gc.collect()

    mlx_time, mlx_emb = benchmark_mlx(batch_size)

    print(
        f"MLX  : {mlx_time:.4f}s | "
        f"{len(TEXTS) / mlx_time:.2f} embeddings/sec"
    )

    speedup = hf_time / mlx_time

    cosines = cosine_rows(
        hf_emb,
        mlx_emb,
    )

    print(
        f"Speedup: {speedup:.2f}x"
    )

    print(
        f"Cosine mean : {cosines.mean():.9f}"
    )

    print(
        f"Cosine min  : {cosines.min():.9f}"
    )

    print(
        f"Cosine max  : {cosines.max():.9f}"
    )

    print(
        f"Max abs diff: "
        f"{np.max(np.abs(hf_emb - mlx_emb)):.9f}"
    )

    results.append(
        (
            batch_size,
            hf_time,
            mlx_time,
            speedup,
            cosines.mean(),
            cosines.min(),
            np.max(np.abs(hf_emb - mlx_emb)),
        )
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print()
print(
    f"{'Batch':>6} "
    f"{'HF(s)':>10} "
    f"{'MLX(s)':>10} "
    f"{'Speedup':>10} "
    f"{'Cosine':>14}"
)

print("-" * 70)

for (
    batch,
    hf_time,
    mlx_time,
    speedup,
    cosine,
    cosine_min,
    max_diff,
) in results:

    print(
        f"{batch:>6} "
        f"{hf_time:>10.4f} "
        f"{mlx_time:>10.4f} "
        f"{speedup:>9.2f}x "
        f"{cosine:>14.9f}"
    )

print()
print("=" * 70)
print("DONE")
print("=" * 70)
