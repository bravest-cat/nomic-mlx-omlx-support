import os
import sys
import time
import numpy as np
import mlx.core as mx
from transformers import AutoTokenizer, AutoModel

# ============================================================
# CORRECT MODEL SOURCES
# ============================================================

HF_MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
MLX_MODEL_DIR = os.path.expanduser(
    "~/.omlx/models/nomic-embed-text-v1.5"
)

if not os.path.isdir(MLX_MODEL_DIR):
    raise SystemExit(f"MLX model directory not found: {MLX_MODEL_DIR}")

if not os.path.exists(os.path.join(MLX_MODEL_DIR, "model.safetensors")):
    raise SystemExit(
        f"MLX model.safetensors not found in: {MLX_MODEL_DIR}"
    )

sys.path.insert(0, MLX_MODEL_DIR)

from model import NomicBert, mean_pool, normalize_embeddings

# ============================================================
# CORPUS
# ============================================================

CORPUS = [
    ("cpu", "The Mac mini uses an Apple M4 chip."),
    ("ram", "The computer has 16 GB of unified memory."),
    ("llm", "Qwen 3.5 models are running locally with MLX."),
    ("quant", "oQ quantization is used to reduce model memory requirements."),
    ("agent", "Hermes Agent can work with local AI models."),
    ("embedding", "Nomic Embed Text v1.5 is used for semantic embeddings."),
    ("benchmark", "MLX inference is being compared against Hugging Face."),
    ("context", "The local Qwen model supports a 32K context window."),
    ("storage", "Limited SSD storage makes model storage difficult."),
    ("vision", "Qwen vision-language models have also been tested."),
    ("cpu", "An Apple M4 processor powers the computer."),
    ("ram", "The system has 16 GB of unified RAM."),
    ("llm", "Qwen language models are deployed locally."),
    ("quant", "Quantization reduces the memory footprint of larger models."),
    ("agent", "Hermes is the agent framework used with the local setup."),
    ("embedding", "The Nomic v1.5 text encoder was converted to MLX."),
    ("benchmark", "MLX and PyTorch Hugging Face inference are compared."),
    ("context", "The local Qwen system has a 32K token context."),
    ("storage", "The internal SSD limits how many models can be stored."),
    ("vision", "Vision-language Qwen models have been experimented with."),
    ("cpu", "The machine's main processor is Apple's M4."),
    ("ram", "There are 16 GB of working memory in the Mac."),
    ("llm", "The locally deployed LLM family is Qwen 3.5."),
    ("quant", "Model quantization is used to fit bigger networks into RAM."),
    ("agent", "The local AI setup uses Hermes Agent."),
    ("embedding", "Nomic Embed Text v1.5 generates the semantic vectors."),
    ("benchmark", "Inference speed is compared between MLX and Hugging Face."),
    ("context", "The supported token window is 32K."),
    ("storage", "Limited storage makes maintaining many models difficult."),
    ("vision", "Qwen multimodal models have been tested locally."),
    ("cpu", "The computer contains an Apple M4 chip."),
    ("ram", "The Mac has 16 GB unified memory."),
    ("llm", "Qwen 3.5 is being run through MLX."),
    ("quant", "Larger models are made to fit using oQ quantization."),
    ("agent", "Hermes Agent interacts with the local models."),
    ("embedding", "The embedding model in use is Nomic Embed Text v1.5."),
    ("benchmark", "The benchmark compares MLX with Hugging Face."),
    ("context", "The Qwen model can handle a 32K context window."),
    ("storage", "SSD capacity is a limitation for local model storage."),
    ("vision", "Qwen vision-language models were tested besides text models."),
    ("cpu", "Which Apple processor is installed in the machine?"),
    ("ram", "How much unified memory is available?"),
    ("llm", "Which LLM family is running locally?"),
    ("quant", "What method reduces the memory required by larger models?"),
    ("agent", "Which software agent is integrated with the setup?"),
    ("embedding", "Which Nomic model is being used for embeddings?"),
    ("benchmark", "Which two inference stacks are being benchmarked?"),
    ("context", "What context length does the local Qwen model support?"),
    ("storage", "What prevents unlimited local model storage?"),
    ("vision", "What kind of Qwen models were tested besides text models?"),
    ("cpu", "What processor does the computer use?"),
    ("ram", "How much RAM does the machine have?"),
    ("llm", "Which language models are being run locally?"),
    ("quant", "How are larger models made to require less memory?"),
    ("agent", "What agent framework is used with the local AI setup?"),
    ("embedding", "Which model is used to generate semantic embeddings?"),
    ("benchmark", "What inference frameworks are being compared?"),
    ("context", "How many tokens can the local Qwen model handle?"),
    ("storage", "What limits how many models can be kept locally?"),
    ("vision", "Have vision-language models been tested?"),
    ("cpu", "Identify the computer's main processor."),
    ("ram", "What is the system's unified RAM capacity?"),
    ("llm", "What neural language models are being executed on-device?"),
    ("quant", "What technique is being used to fit larger neural networks into memory?"),
    ("agent", "Which autonomous agent software is being used?"),
    ("embedding", "What text encoder was converted to MLX?"),
    ("benchmark", "Is MLX being evaluated against PyTorch or another framework?"),
    ("context", "What is the context length of the local Qwen setup?"),
    ("storage", "What hardware resource limits the local model collection?"),
    ("vision", "What kind of multimodal models have been experimented with?"),
    ("cpu", "How does the Mac mini's processor identify it?"),
    ("ram", "How much working memory is available?"),
    ("llm", "Name the locally deployed LLM family."),
    ("quant", "What is being done to reduce model memory footprint?"),
    ("agent", "Which agent interacts with the local models?"),
    ("embedding", "Which embedding model is used for vector search?"),
    ("benchmark", "Which two inference stacks are compared for speed?"),
    ("context", "How large is the supported token window?"),
    ("storage", "Why is keeping many models locally difficult?"),
    ("vision", "What multimodal experiments have been performed?"),
    ("cpu", "Which Apple processor does the machine use?"),
    ("ram", "How much unified memory does the Mac have?"),
    ("llm", "What models are running through MLX?"),
    ("quant", "How can a bigger model fit into limited RAM?"),
    ("agent", "What software agent is integrated with the local setup?"),
    ("embedding", "Which Nomic model is being used?"),
    ("benchmark", "What are the two systems being benchmarked?"),
    ("context", "What context window is available to the local Qwen model?"),
    ("storage", "What prevents storing unlimited models?"),
    ("vision", "Which type of Qwen models were tested besides text models?"),
    ("cpu", "What chip powers the Mac mini?"),
    ("ram", "How much unified memory does the machine have?"),
    ("llm", "Which language models are being run locally?"),
    ("quant", "How are larger models made to fit into memory?"),
    ("agent", "Which agent works with the local AI models?"),
    ("embedding", "Which embedding model is being used?"),
    ("benchmark", "What inference frameworks are being compared?"),
    ("context", "How much context can the local Qwen model handle?"),
    ("storage", "What hardware limitation affects model storage?"),
    ("vision", "Have vision-language models been tested?"),
]

# First 10 distinct query formulations repeated/varied
QUERIES = [
    ("cpu", "What processor is inside the computer?"),
    ("ram", "How much unified memory does the machine have?"),
    ("llm", "Which language models are being run locally?"),
    ("quant", "How are larger models made to require less memory?"),
    ("agent", "What agent framework is used with the local AI setup?"),
    ("embedding", "Which model is used to generate semantic embeddings?"),
    ("benchmark", "What inference frameworks are being compared?"),
    ("context", "How many tokens can the local Qwen model handle?"),
    ("storage", "What limits how many models can be kept locally?"),
    ("vision", "Have vision-language models been tested?"),
    ("cpu", "What chip powers the Mac mini?"),
    ("ram", "What is the system's unified RAM capacity?"),
    ("llm", "What neural language models are being executed on-device?"),
    ("quant", "What technique is being used to fit larger neural networks into memory?"),
    ("agent", "Which autonomous agent software is being used?"),
    ("embedding", "What text encoder was converted to MLX?"),
    ("benchmark", "Is MLX being evaluated against PyTorch or another framework?"),
    ("context", "What is the context length of the local Qwen setup?"),
    ("storage", "What hardware resource limits the local model collection?"),
    ("vision", "What kind of multimodal models have been experimented with?"),
    ("cpu", "Identify the computer's main processor."),
    ("ram", "How much working memory is available?"),
    ("llm", "Name the locally deployed LLM family."),
    ("quant", "What is being done to reduce model memory footprint?"),
    ("agent", "Which agent interacts with the local models?"),
    ("embedding", "Which embedding model is used for vector search?"),
    ("benchmark", "Which two inference stacks are compared for speed?"),
    ("context", "How large is the supported token window?"),
    ("storage", "Why is keeping many models locally difficult?"),
    ("vision", "What multimodal experiments have been performed?"),
    ("cpu", "Which Apple processor does the machine use?"),
    ("ram", "How much unified memory does the Mac have?"),
    ("llm", "What models are running through MLX?"),
    ("quant", "How can a bigger model fit into limited RAM?"),
    ("agent", "What software agent is integrated with the local setup?"),
    ("embedding", "Which Nomic model is being used?"),
    ("benchmark", "What are the two systems being benchmarked?"),
    ("context", "What context window is available to the local Qwen model?"),
    ("storage", "What prevents storing unlimited models?"),
    ("vision", "Which type of Qwen models were tested besides text models?"),
]

# ============================================================
# LOAD HF — DIRECTLY FROM THE CORRECT HF REPOSITORY
# ============================================================

print("=" * 70)
print("NOMIC EMBED TEXT v1.5")
print("HF vs MLX SEMANTIC RETRIEVAL BENCHMARK")
print("=" * 70)
print()
print("HF model :", HF_MODEL_ID)
print("MLX path :", MLX_MODEL_DIR)
print("Corpus   :", len(CORPUS), "documents")
print("Queries  :", len(QUERIES))
print()

print("Loading HF tokenizer...")
hf_tokenizer = AutoTokenizer.from_pretrained(
    HF_MODEL_ID,
    trust_remote_code=True,
)

print("Loading HF model...")
hf = AutoModel.from_pretrained(
    HF_MODEL_ID,
    trust_remote_code=True,
)
hf.eval()

print("✓ HF model loaded")
print()

# ============================================================
# LOAD MLX
# ============================================================

print("Loading MLX model...")

mlx = NomicBert()

weights = mx.load(
    os.path.join(MLX_MODEL_DIR, "model.safetensors")
)

mlx.load_weights(list(weights.items()))

print("✓ MLX model loaded")
print()

# ============================================================
# EMBEDDING FUNCTIONS
# ============================================================

def hf_embed(texts):
    import torch

    enc = hf_tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=2048,
        return_tensors="pt",
    )

    with torch.no_grad():
        out = hf(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            token_type_ids=enc.get("token_type_ids"),
        )

    hidden = out.last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)

    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

    emb = torch.nn.functional.normalize(
        pooled,
        p=2,
        dim=1,
    )

    return emb.cpu().numpy()


def mlx_embed(texts):
    enc = hf_tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=2048,
        return_tensors="np",
    )

    ids = mx.array(enc["input_ids"])
    mask = mx.array(enc["attention_mask"])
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

    # emb_ln is already applied inside NomicBert().
    emb = normalize_embeddings(pooled)

    mx.eval(emb)

    return np.array(emb)


# ============================================================
# EMBEDDINGS
# ============================================================

print("=" * 70)
print("EMBEDDING")
print("=" * 70)

print("Embedding corpus with HF...")
t = time.perf_counter()
hf_corpus = hf_embed([x[1] for x in CORPUS])
hf_corpus_time = time.perf_counter() - t

print("Embedding queries with HF...")
t = time.perf_counter()
hf_queries = hf_embed([x[1] for x in QUERIES])
hf_query_time = time.perf_counter() - t

print("Embedding corpus with MLX...")
t = time.perf_counter()
mlx_corpus = mlx_embed([x[1] for x in CORPUS])
mlx_corpus_time = time.perf_counter() - t

print("Embedding queries with MLX...")
t = time.perf_counter()
mlx_queries = mlx_embed([x[1] for x in QUERIES])
mlx_query_time = time.perf_counter() - t

# ============================================================
# NUMERICAL EQUIVALENCE
# ============================================================

cosines = np.sum(hf_corpus * mlx_corpus, axis=1)
diff = np.abs(hf_corpus - mlx_corpus)

print()
print("=" * 70)
print("HF vs MLX EMBEDDING EQUIVALENCE")
print("=" * 70)

print(f"Cosine mean : {cosines.mean():.9f}")
print(f"Cosine min  : {cosines.min():.9f}")
print(f"Cosine max  : {cosines.max():.9f}")
print(f"Max abs diff: {diff.max():.9f}")

# ============================================================
# RETRIEVAL
# ============================================================

def retrieve(query_vectors, corpus_vectors):
    scores = query_vectors @ corpus_vectors.T
    return np.argsort(-scores, axis=1)


hf_rankings = retrieve(hf_queries, hf_corpus)
mlx_rankings = retrieve(mlx_queries, mlx_corpus)

def metrics(rankings):
    ranks = []

    for q, (expected, _) in enumerate(QUERIES):
        labels = [CORPUS[i][0] for i in rankings[q]]

        rank = labels.index(expected) + 1
        ranks.append(rank)

    ranks = np.array(ranks)

    return {
        "top1": np.mean(ranks <= 1),
        "top3": np.mean(ranks <= 3),
        "top5": np.mean(ranks <= 5),
        "mrr": np.mean(1.0 / ranks),
        "ranks": ranks,
    }


hf_m = metrics(hf_rankings)
mlx_m = metrics(mlx_rankings)

print()
print("=" * 70)
print("RETRIEVAL QUALITY")
print("=" * 70)

print(
    f"{'Metric':<15}"
    f"{'HF':>10}"
    f"{'MLX':>10}"
    f"{'Difference':>15}"
)

print("-" * 55)

for name in ["top1", "top3", "top5", "mrr"]:
    hf_v = hf_m[name] * 100
    mlx_v = mlx_m[name] * 100

    print(
        f"{name.upper():<15}"
        f"{hf_v:>9.1f}%"
        f"{mlx_v:>9.1f}%"
        f"{mlx_v - hf_v:>13.1f} pp"
    )

# ============================================================
# AGREEMENT
# ============================================================

exact = np.mean(
    np.all(hf_rankings == mlx_rankings, axis=1)
)

top1_agreement = np.mean(
    hf_rankings[:, 0] == mlx_rankings[:, 0]
)

top3_agreement = np.mean([
    set(hf_rankings[i, :3]) == set(mlx_rankings[i, :3])
    for i in range(len(QUERIES))
])

print()
print("=" * 70)
print("HF vs MLX RETRIEVAL AGREEMENT")
print("=" * 70)

print(f"Exact rank agreement : {exact * 100:.1f}%")
print(f"Top-1 agreement      : {top1_agreement * 100:.1f}%")
print(f"Top-3 agreement      : {top3_agreement * 100:.1f}%")

# ============================================================
# RANK COMPARISON
# ============================================================

print()
print("=" * 70)
print("RETRIEVAL RANK COMPARISON")
print("=" * 70)

for i, (expected, query) in enumerate(QUERIES):
    print(
        f"Q{i+1:02d} {expected:<10}"
        f"HF rank={hf_m['ranks'][i]:>3d} "
        f"MLX rank={mlx_m['ranks'][i]:>3d} | "
        f"{query}"
    )

# ============================================================
# SPEED
# ============================================================

def speed_test(embed_fn, texts, batch_sizes):
    results = []

    for batch_size in batch_sizes:
        batch = texts[:batch_size]

        # warmup
        for _ in range(2):
            embed_fn(batch)

        t = time.perf_counter()
        embed_fn(batch)
        elapsed = time.perf_counter() - t

        results.append(
            (
                batch_size,
                elapsed,
                batch_size / elapsed,
            )
        )

    return results


print()
print("=" * 70)
print("EMBEDDING SPEED")
print("=" * 70)

speed_texts = [x[1] for x in CORPUS]

for batch_size in [1, 8, 16, 32]:
    hf_speed = speed_test(
        hf_embed,
        speed_texts,
        [batch_size],
    )[0]

    mlx_speed = speed_test(
        mlx_embed,
        speed_texts,
        [batch_size],
    )[0]

    speedup = hf_speed[2] / mlx_speed[2]

    print()
    print("-" * 70)
    print(f"BATCH SIZE: {batch_size}")
    print("-" * 70)

    print(
        f"HF  : {hf_speed[1]:.4f}s | "
        f"{hf_speed[2]:.2f} embeddings/sec"
    )

    print(
        f"MLX : {mlx_speed[1]:.4f}s | "
        f"{mlx_speed[2]:.2f} embeddings/sec"
    )

    print(f"Speedup: {speedup:.2f}x")

# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print()
print("RETRIEVAL")
print("-" * 70)

print(
    f"HF  Top-1: {hf_m['top1']*100:.1f}% | "
    f"Top-3: {hf_m['top3']*100:.1f}% | "
    f"Top-5: {hf_m['top5']*100:.1f}% | "
    f"MRR: {hf_m['mrr']:.4f}"
)

print(
    f"MLX Top-1: {mlx_m['top1']*100:.1f}% | "
    f"Top-3: {mlx_m['top3']*100:.1f}% | "
    f"Top-5: {mlx_m['top5']*100:.1f}% | "
    f"MRR: {mlx_m['mrr']:.4f}"
)

print()
print("NUMERICAL AGREEMENT")
print("-" * 70)
print(f"Embedding cosine mean: {cosines.mean():.9f}")
print(f"Maximum absolute diff: {diff.max():.9f}")

print()
print("=" * 70)
print("DONE")
print("=" * 70)
