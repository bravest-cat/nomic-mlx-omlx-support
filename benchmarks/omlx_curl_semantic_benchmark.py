import os
import sys
import json
import time
import subprocess
import numpy as np

# ============================================================
# CONFIG
# ============================================================

MLX_DIR = os.path.expanduser(
    "~/.omlx/models/nomic-embed-text-v1.5"
)

API_URL = "http://127.0.0.1:8000/v1/embeddings"
BASE_DIR = os.getcwd()

# Reuse the EXACT corpus and queries from the existing benchmark.
BENCHMARK_FILE = os.path.join(
    BASE_DIR,
    "semantic_search_benchmark.py"
)

# ============================================================
# LOAD CORPUS / QUERIES FROM EXISTING BENCHMARK
# ============================================================

namespace = {}

with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
    source = f.read()

# Extract definitions without executing the benchmark.
tree = compile(source, BENCHMARK_FILE, "exec")

allowed = {
    node for node in tree.co_names
}

# We only need the data definitions.  Try normal names first.
import ast

module = ast.parse(source)

wanted = {
    "CORPUS",
    "QUERIES",
    "DOCUMENTS",
    "QUESTIONS",
}

for node in module.body:
    if isinstance(node, ast.Assign):
        names = [
            t.id for t in node.targets
            if isinstance(t, ast.Name)
        ]

        if any(name in wanted for name in names):
            code = compile(
                ast.Module(body=[node], type_ignores=[]),
                BENCHMARK_FILE,
                "exec"
            )
            exec(code, namespace)

CORPUS = (
    namespace.get("CORPUS")
    or namespace.get("DOCUMENTS")
)

QUERIES = (
    namespace.get("QUERIES")
    or namespace.get("QUESTIONS")
)

if CORPUS is None or QUERIES is None:
    raise SystemExit(
        "Could not find CORPUS/QUERIES in "
        "semantic_search_benchmark.py"
    )

# Normalize possible formats.
def normalize_corpus(corpus):
    out = []

    for i, item in enumerate(corpus):
        if isinstance(item, str):
            out.append((i + 1, item))
        elif isinstance(item, (tuple, list)):
            if len(item) >= 2:
                # Existing benchmark commonly uses:
                # (label, text)
                if isinstance(item[0], str) and isinstance(item[1], str):
                    out.append((item[0], item[1]))
                else:
                    out.append((i + 1, str(item[1])))
        elif isinstance(item, dict):
            label = item.get(
                "label",
                item.get("id", i + 1)
            )
            text = item.get(
                "text",
                item.get("content", "")
            )
            out.append((label, text))

    return out


def normalize_queries(queries):
    out = []

    for i, item in enumerate(queries):
        if isinstance(item, str):
            out.append((i + 1, item))
        elif isinstance(item, (tuple, list)):
            if len(item) >= 2:
                # Common format:
                # (expected_label, query)
                out.append((item[0], item[1]))
        elif isinstance(item, dict):
            expected = item.get(
                "expected",
                item.get("label", item.get("id"))
            )
            query = item.get(
                "query",
                item.get("text", "")
            )
            out.append((expected, query))

    return out


CORPUS = normalize_corpus(CORPUS)
QUERIES = normalize_queries(QUERIES)

if not CORPUS:
    raise SystemExit("Corpus is empty.")

if not QUERIES:
    raise SystemExit("Queries are empty.")

# ============================================================
# GET oMLX MODEL ID
# ============================================================

def get_models():
    result = subprocess.run(
        [
            "curl",
            "-sf",
            "http://127.0.0.1:8000/v1/models",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    data = json.loads(result.stdout)

    return [
        item["id"]
        for item in data.get("data", [])
    ]


models = get_models()

if not models:
    raise SystemExit(
        "oMLX returned no models from /v1/models"
    )

# Prefer the Nomic embedding model.
model_id = next(
    (
        m for m in models
        if "nomic" in m.lower()
        and "embed" in m.lower()
    ),
    models[0],
)

print("=" * 70)
print("NOMIC EMBED TEXT v1.5")
print("oMLX /v1/embeddings CURL SEMANTIC RETRIEVAL BENCHMARK")
print("=" * 70)
print()
print("oMLX endpoint :", API_URL)
print("Model ID      :", model_id)
print("Corpus        :", len(CORPUS), "documents")
print("Queries       :", len(QUERIES))
print()

# ============================================================
# CURL EMBEDDING REQUEST
# ============================================================

def curl_embed(texts):
    payload = json.dumps({
        "model": model_id,
        "input": texts,
    })

    start = time.perf_counter()

    result = subprocess.run(
        [
            "curl",
            "-sf",
            API_URL,
            "-H",
            "Content-Type: application/json",
            "-d",
            payload,
        ],
        capture_output=True,
        text=True,
    )

    elapsed = time.perf_counter() - start

    if result.returncode != 0:
        raise RuntimeError(
            "curl failed:\n" + result.stderr
        )

    try:
        data = json.loads(result.stdout)
    except Exception:
        raise RuntimeError(
            "Invalid JSON from oMLX:\n"
            + result.stdout
        )

    if "error" in data:
        raise RuntimeError(
            "oMLX API error:\n"
            + json.dumps(data["error"], indent=2)
        )

    rows = sorted(
        data["data"],
        key=lambda x: x["index"]
    )

    embeddings = np.asarray(
        [row["embedding"] for row in rows],
        dtype=np.float32,
    )

    return embeddings, elapsed


# ============================================================
# DIRECT MLX REFERENCE
# ============================================================

sys.path.insert(0, MLX_DIR)

import mlx.core as mx
from transformers import AutoTokenizer

from model import (
    NomicBert,
    mean_pool,
    normalize_embeddings,
)

print("Loading direct MLX reference...")
tokenizer = AutoTokenizer.from_pretrained(
    MLX_DIR,
    trust_remote_code=True,
)

mlx_model = NomicBert()

weights = mx.load(
    os.path.join(
        MLX_DIR,
        "model.safetensors"
    )
)

mlx_model.load_weights(
    list(weights.items())
)

print("✓ Direct MLX reference loaded")
print()

def direct_mlx_embed(texts):
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=2048,
        return_tensors="np",
    )

    ids = mx.array(enc["input_ids"])
    mask = mx.array(enc["attention_mask"])
    types = mx.zeros_like(ids)

    out = mlx_model(
        ids,
        types,
        mask,
    )

    pooled = mean_pool(
        out,
        mask,
    )

    emb = normalize_embeddings(pooled)

    mx.eval(emb)

    return np.asarray(
        emb,
        dtype=np.float32,
    )


# ============================================================
# EMBEDDING ALL DATA THROUGH CURL
# ============================================================

corpus_texts = [x[1] for x in CORPUS]
query_texts = [x[1] for x in QUERIES]

print("=" * 70)
print("oMLX API EMBEDDING")
print("=" * 70)

api_start = time.perf_counter()

corpus_api, corpus_api_time = curl_embed(
    corpus_texts
)

query_api, query_api_time = curl_embed(
    query_texts
)

api_total = time.perf_counter() - api_start

print(
    f"Corpus API time : {corpus_api_time:.4f}s"
)

print(
    f"Query API time  : {query_api_time:.4f}s"
)

print(
    f"Total API time  : {api_total:.4f}s"
)

print()

# ============================================================
# DIRECT MLX EMBEDDINGS
# ============================================================

print("=" * 70)
print("DIRECT MLX REFERENCE EMBEDDING")
print("=" * 70)

direct_start = time.perf_counter()

corpus_mlx = direct_mlx_embed(
    corpus_texts
)

query_mlx = direct_mlx_embed(
    query_texts
)

direct_total = time.perf_counter() - direct_start

print(
    f"Direct MLX time : {direct_total:.4f}s"
)

print()

# ============================================================
# API VS DIRECT MLX NUMERICAL AGREEMENT
# ============================================================

def cosine_pairwise(a, b):
    numerator = np.sum(a * b, axis=1)

    denominator = (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
    )

    return numerator / denominator


corpus_cos = cosine_pairwise(
    corpus_api,
    corpus_mlx
)

query_cos = cosine_pairwise(
    query_api,
    query_mlx
)

all_cos = np.concatenate([
    corpus_cos,
    query_cos,
])

max_abs_diff = np.max(
    np.abs(
        np.concatenate([
            corpus_api,
            query_api,
        ])
        -
        np.concatenate([
            corpus_mlx,
            query_mlx,
        ])
    )
)

print("=" * 70)
print("oMLX API vs DIRECT MLX EQUIVALENCE")
print("=" * 70)

print(
    f"Cosine mean : {np.mean(all_cos):.9f}"
)

print(
    f"Cosine min  : {np.min(all_cos):.9f}"
)

print(
    f"Cosine max  : {np.max(all_cos):.9f}"
)

print(
    f"Max abs diff: {max_abs_diff:.9f}"
)

print()

# ============================================================
# RETRIEVAL
# ============================================================

def retrieval_metrics(
    corpus_embeddings,
    query_embeddings,
):
    ranks = []

    for expected, query_embedding in zip(
        [x[0] for x in QUERIES],
        query_embeddings,
    ):
        scores = corpus_embeddings @ query_embedding

        order = np.argsort(-scores)

        labels = [
            CORPUS[i][0]
            for i in order
        ]

        try:
            rank = labels.index(expected) + 1
        except ValueError:
            rank = len(labels) + 1

        ranks.append(rank)

    ranks = np.asarray(ranks)

    top1 = np.mean(ranks <= 1)
    top3 = np.mean(ranks <= 3)
    top5 = np.mean(ranks <= 5)
    mrr = np.mean(1.0 / ranks)

    return ranks, top1, top3, top5, mrr


api_ranks, api_top1, api_top3, api_top5, api_mrr = (
    retrieval_metrics(
        corpus_api,
        query_api,
    )
)

mlx_ranks, mlx_top1, mlx_top3, mlx_top5, mlx_mrr = (
    retrieval_metrics(
        corpus_mlx,
        query_mlx,
    )
)

# ============================================================
# RETRIEVAL QUALITY
# ============================================================

print("=" * 70)
print("RETRIEVAL QUALITY")
print("=" * 70)

print(
    f"{'Metric':<12}"
    f"{'Direct MLX':>14}"
    f"{'oMLX curl':>14}"
    f"{'Difference':>14}"
)

print("-" * 54)

for name, mlx_value, api_value in [
    ("Top-1", mlx_top1, api_top1),
    ("Top-3", mlx_top3, api_top3),
    ("Top-5", mlx_top5, api_top5),
    ("MRR", mlx_mrr, api_mrr),
]:
    print(
        f"{name:<12}"
        f"{mlx_value * 100:>13.1f}%"
        f"{api_value * 100:>13.1f}%"
        f"{(api_value - mlx_value) * 100:>13.1f} pp"
    )

print()

# ============================================================
# RANK AGREEMENT
# ============================================================

exact_rank = np.mean(
    api_ranks == mlx_ranks
)

top1_agreement = np.mean(
    (api_ranks <= 1)
    ==
    (mlx_ranks <= 1)
)

top3_agreement = np.mean(
    (api_ranks <= 3)
    ==
    (mlx_ranks <= 3)
)

print("=" * 70)
print("oMLX API vs DIRECT MLX RETRIEVAL AGREEMENT")
print("=" * 70)

print(
    f"Exact rank agreement : "
    f"{exact_rank * 100:.1f}%"
)

print(
    f"Top-1 agreement      : "
    f"{top1_agreement * 100:.1f}%"
)

print(
    f"Top-3 agreement      : "
    f"{top3_agreement * 100:.1f}%"
)

print()

# ============================================================
# RANK COMPARISON
# ============================================================

print("=" * 70)
print("RETRIEVAL RANK COMPARISON")
print("=" * 70)

for i, ((expected, query), mlx_rank, api_rank) in enumerate(
    zip(
        QUERIES,
        mlx_ranks,
        api_ranks,
    ),
    1,
):
    print(
        f"Q{i:02d} "
        f"{str(expected):10s} "
        f"Direct MLX rank={mlx_rank:3d} "
        f"oMLX rank={api_rank:3d} | "
        f"{query}"
    )

print()

# ============================================================
# API THROUGHPUT / LATENCY
# ============================================================

print("=" * 70)
print("oMLX CURL API THROUGHPUT / LATENCY")
print("=" * 70)

# Use repeated requests from the same corpus so we measure
# actual HTTP + curl + server + embedding overhead.

TEST_TEXTS = corpus_texts

for batch_size in [1, 8, 16, 32]:
    batches = [
        TEST_TEXTS[i:i + batch_size]
        for i in range(
            0,
            len(TEST_TEXTS),
            batch_size,
        )
    ]

    # Warmup
    for batch in batches[:2]:
        curl_embed(batch)

    start = time.perf_counter()

    request_times = []
    total_embeddings = 0

    for batch in batches:
        _, elapsed = curl_embed(batch)

        request_times.append(elapsed)
        total_embeddings += len(batch)

    total_time = time.perf_counter() - start

    throughput = (
        total_embeddings / total_time
    )

    avg_latency = np.mean(request_times)
    p95_latency = np.percentile(
        request_times,
        95,
    )

    print()
    print("-" * 70)
    print(f"BATCH SIZE: {batch_size}")
    print("-" * 70)

    print(
        f"Total time      : {total_time:.4f}s"
    )

    print(
        f"Embeddings      : {total_embeddings}"
    )

    print(
        f"Throughput      : {throughput:.2f} embeddings/sec"
    )

    print(
        f"Avg request     : {avg_latency * 1000:.2f} ms"
    )

    print(
        f"P95 request     : {p95_latency * 1000:.2f} ms"
    )

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print()
print("NUMERICAL AGREEMENT")
print("-" * 70)

print(
    f"Cosine mean : {np.mean(all_cos):.9f}"
)

print(
    f"Max abs diff: {max_abs_diff:.9f}"
)

print()
print("RETRIEVAL")
print("-" * 70)

print(
    f"Direct MLX "
    f"Top-1: {mlx_top1 * 100:.1f}% | "
    f"Top-3: {mlx_top3 * 100:.1f}% | "
    f"Top-5: {mlx_top5 * 100:.1f}% | "
    f"MRR: {mlx_mrr:.4f}"
)

print(
    f"oMLX curl  "
    f"Top-1: {api_top1 * 100:.1f}% | "
    f"Top-3: {api_top3 * 100:.1f}% | "
    f"Top-5: {api_top5 * 100:.1f}% | "
    f"MRR: {api_mrr:.4f}"
)

print()
print("LATENCY / THROUGHPUT")
print("-" * 70)

print(
    f"Corpus API time : {corpus_api_time:.4f}s"
)

print(
    f"Query API time  : {query_api_time:.4f}s"
)

print(
    f"Total API time  : {api_total:.4f}s"
)

print(
    f"Direct MLX time : {direct_total:.4f}s"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)
