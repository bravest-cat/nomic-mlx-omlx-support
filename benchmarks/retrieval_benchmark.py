import os
import time
import numpy as np
import torch
import mlx.core as mx

from transformers import AutoTokenizer, AutoModel
from model import NomicBert, mean_pool, normalize_embeddings

MODEL_DIR = os.path.expanduser("~/.omlx/models/nomic-embed-text-v1.5")

# ============================================================
# CORPUS
# ============================================================

CORE = [
    ("cpu", "The Mac mini uses an Apple M4 processor."),
    ("ram", "The computer has 16 GB of unified memory."),
    ("llm", "Qwen 3.5 models are running locally with MLX."),
    ("quant", "oQ quantization reduces model memory requirements."),
    ("agent", "Hermes Agent works with local AI models."),
    ("embedding", "Nomic Embed Text v1.5 is used for semantic embeddings."),
    ("benchmark", "MLX inference is being compared against Hugging Face."),
    ("context", "The local Qwen model supports a 32K context window."),
    ("storage", "Limited SSD storage constrains local model storage."),
    ("vision", "Qwen vision-language models have been tested locally."),
]

DISTRACTORS = [
    "The Pacific Ocean is the largest ocean on Earth.",
    "Water freezes at zero degrees Celsius under standard conditions.",
    "Photosynthesis converts light energy into chemical energy.",
    "The Earth completes one orbit around the Sun each year.",
    "A triangle has three sides and three angles.",
    "Python is a popular general-purpose programming language.",
    "The human heart pumps blood throughout the body.",
    "Iron is a chemical element with the symbol Fe.",
    "Mount Everest is the highest mountain above sea level.",
    "The Amazon rainforest contains enormous biological diversity.",
    "Sound travels through mechanical vibrations in a medium.",
    "The Moon orbits the Earth.",
    "A database stores and retrieves structured information.",
    "HTTP is a protocol used for communication on the web.",
    "A compiler translates source code into another form.",
    "Binary numbers use only zero and one.",
    "Electric current is measured in amperes.",
    "The speed of light in vacuum is approximately constant.",
    "Plants require water, light and carbon dioxide for photosynthesis.",
    "The periodic table organizes chemical elements.",
    "Gravity attracts objects with mass toward one another.",
    "Neural networks are computational models inspired by biological neurons.",
    "A CPU executes instructions supplied by software.",
    "RAM provides temporary working memory for active programs.",
    "Solid state drives store data using flash memory.",
    "A GPU is highly parallel and useful for many numerical workloads.",
    "Machine learning models can be trained using large datasets.",
    "Natural language processing deals with computational language tasks.",
    "Vector databases are commonly used for semantic retrieval.",
    "Cosine similarity measures angular similarity between vectors.",
    "Embedding models map text into numerical vector representations.",
    "Retrieval systems rank documents according to relevance.",
    "Batch processing can improve hardware utilization.",
    "Quantization can reduce neural network memory usage.",
    "Inference is the process of generating model outputs.",
    "Context windows determine how much text a language model can process.",
    "Vision-language models process combinations of visual and textual information.",
    "Local inference runs models directly on user hardware.",
    "Apple silicon integrates CPU, GPU and unified memory.",
    "Model weights contain learned numerical parameters.",
    "Transformer models use attention mechanisms.",
    "Attention allows tokens to interact with other tokens.",
    "Layer normalization stabilizes neural network computations.",
    "Mean pooling combines token representations into one vector.",
    "Semantic search retrieves text based on meaning rather than exact words.",
    "Benchmarking measures system performance under controlled conditions.",
    "Throughput measures how many items can be processed per unit time.",
    "Latency measures the time required to complete an operation.",
    "Memory bandwidth affects many machine-learning workloads.",
    "Hardware acceleration can improve neural-network inference speed.",
    "Software frameworks provide abstractions for running machine-learning models.",
    "Open-source models can be downloaded and run locally.",
    "Model size affects memory requirements and inference performance.",
    "Smaller quantized models can fit on constrained hardware.",
    "Embedding quality can be evaluated using retrieval benchmarks.",
    "Top-k retrieval measures whether the correct result appears among the first k results.",
    "Mean reciprocal rank rewards systems that rank the correct result highly.",
    "A retrieval corpus may contain relevant and irrelevant documents.",
    "Query-document similarity is commonly calculated using vector operations.",
    "Dense retrieval represents queries and documents as dense vectors.",
    "Semantic similarity can connect differently worded descriptions.",
    "A tokenizer converts text into tokens for a language model.",
    "Padding allows sequences of different lengths to form a batch.",
    "Attention masks indicate which tokens should be considered.",
    "A transformer encoder produces contextual token representations.",
    "The final hidden state contains contextualized representations.",
    "Pooling converts token-level representations into a fixed-size embedding.",
    "Normalization can make embedding vector magnitudes comparable.",
    "Cosine similarity is frequently used with normalized embeddings.",
    "MLX is a machine-learning framework optimized for Apple silicon.",
    "Hugging Face Transformers provides implementations of many transformer models.",
    "PyTorch is widely used for machine-learning research and inference.",
    "Inference benchmarks should use identical inputs when comparing systems.",
    "Numerical equivalence can be checked using cosine similarity and absolute error.",
    "A model conversion should preserve learned weights.",
    "Incorrect weight mapping can cause large embedding differences.",
    "Post-normalization can affect the final embedding representation.",
    "A semantic benchmark should include distractor documents.",
    "Hard negatives are documents that are semantically related but incorrect.",
    "Retrieval accuracy depends on both the embedding model and corpus.",
    "Increasing corpus size makes retrieval more challenging.",
    "Queries should express the same intent using varied wording.",
    "Paraphrases are useful for testing semantic rather than lexical matching.",
    "Exact keyword overlap is not required for successful semantic retrieval.",
    "A good embedding model should place related meanings near each other.",
    "Unrelated documents should generally receive lower similarity scores.",
]

CORPUS = CORE + [
    (f"dist_{i:03d}", text)
    for i, text in enumerate(DISTRACTORS, 1)
]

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

BATCH_SIZES = [1, 8, 16, 32]
WARMUP = 2
RUNS = 5


def torch_mean_pool(hidden, mask):
    m = mask.to(hidden.dtype).unsqueeze(-1)
    summed = (hidden * m).sum(dim=1)
    counts = m.sum(dim=1).clamp_min(1.0)
    return summed / counts


def torch_normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def mlx_embed(texts):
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

    out = mlx(ids, types, mask)
    pooled = mean_pool(out, mask)
    emb = normalize_embeddings(pooled)

    mx.eval(emb)

    return np.array(emb)


def hf_embed(texts):
    enc = tokenizer(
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
        )

        pooled = torch_mean_pool(
            out.last_hidden_state,
            enc["attention_mask"],
        )

        emb = torch_normalize(pooled)

    return emb.cpu().numpy()


def retrieval_metrics(embeddings, query_embeddings):
    scores = query_embeddings @ embeddings.T

    ranks = []

    for qi, (expected, _) in enumerate(QUERIES):
        order = np.argsort(-scores[qi])

        expected_index = next(
            i for i, item in enumerate(CORPUS)
            if item[0] == expected
        )

        rank = int(np.where(order == expected_index)[0][0]) + 1
        ranks.append(rank)

    ranks = np.array(ranks)

    return {
        "top1": np.mean(ranks <= 1),
        "top3": np.mean(ranks <= 3),
        "top5": np.mean(ranks <= 5),
        "mrr": np.mean(1.0 / ranks),
        "ranks": ranks,
        "scores": scores,
    }


print("=" * 70)
print("NOMIC EMBED TEXT v1.5")
print("HF vs MLX SEMANTIC RETRIEVAL BENCHMARK")
print("=" * 70)
print()
print(f"Corpus : {len(CORPUS)} documents")
print(f"Queries: {len(QUERIES)}")
print()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
)

print("Loading HF model...")

hf = AutoModel.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
)

hf.eval()

print("Loading MLX model...")

mlx = NomicBert()

weights = mx.load(
    os.path.join(MODEL_DIR, "model.safetensors")
)

mlx.load_weights(list(weights.items()))

print("<All keys matched successfully>")
print()

# ============================================================
# NUMERICAL EQUIVALENCE
# ============================================================

test_texts = [x[1] for x in CORPUS[:10]]

hf_test = hf_embed(test_texts)
mlx_test = mlx_embed(test_texts)

cos = np.sum(
    hf_test * mlx_test,
    axis=1,
)

print("=" * 70)
print("HF vs MLX EMBEDDING EQUIVALENCE")
print("=" * 70)

print(f"Cosine mean : {cos.mean():.9f}")
print(f"Cosine min  : {cos.min():.9f}")
print(f"Cosine max  : {cos.max():.9f}")
print(
    f"Max abs diff: "
    f"{np.max(np.abs(hf_test - mlx_test)):.9f}"
)

print()

# ============================================================
# RETRIEVAL QUALITY
# ============================================================

print("=" * 70)
print("RETRIEVAL QUALITY")
print("=" * 70)

corpus_texts = [x[1] for x in CORPUS]
query_texts = [x[1] for x in QUERIES]

print("Embedding corpus with HF...")
hf_corpus = hf_embed(corpus_texts)

print("Embedding queries with HF...")
hf_queries = hf_embed(query_texts)

print("Embedding corpus with MLX...")
mlx_corpus = mlx_embed(corpus_texts)

print("Embedding queries with MLX...")
mlx_queries = mlx_embed(query_texts)

hf_metrics = retrieval_metrics(
    hf_corpus,
    hf_queries,
)

mlx_metrics = retrieval_metrics(
    mlx_corpus,
    mlx_queries,
)

print()
print(
    f"{'Metric':<15}"
    f"{'HF':>12}"
    f"{'MLX':>12}"
    f"{'Difference':>15}"
)

print("-" * 54)

for name, key in [
    ("Top-1", "top1"),
    ("Top-3", "top3"),
    ("Top-5", "top5"),
    ("MRR", "mrr"),
]:

    h = hf_metrics[key]
    m = mlx_metrics[key]

    print(
        f"{name:<15}"
        f"{h * 100:>11.1f}%"
        f"{m * 100:>11.1f}%"
        f"{(m - h) * 100:>14.1f} pp"
    )

# ============================================================
# RANK AGREEMENT
# ============================================================

same_rank = np.mean(
    hf_metrics["ranks"] ==
    mlx_metrics["ranks"]
)

same_top1 = np.mean(
    (
        hf_metrics["ranks"] <= 1
    ) ==
    (
        mlx_metrics["ranks"] <= 1
    )
)

same_top3 = np.mean(
    (
        hf_metrics["ranks"] <= 3
    ) ==
    (
        mlx_metrics["ranks"] <= 3
    )
)

print()
print("=" * 70)
print("HF vs MLX RETRIEVAL AGREEMENT")
print("=" * 70)

print(
    f"Exact rank agreement : "
    f"{same_rank * 100:.1f}%"
)

print(
    f"Top-1 agreement      : "
    f"{same_top1 * 100:.1f}%"
)

print(
    f"Top-3 agreement      : "
    f"{same_top3 * 100:.1f}%"
)

# ============================================================
# HARD CASES
# ============================================================

print()
print("=" * 70)
print("RETRIEVAL RANK COMPARISON")
print("=" * 70)

for i, (expected, query) in enumerate(QUERIES):
    print(
        f"Q{i + 1:02d} "
        f"{expected:<10s} "
        f"HF rank={hf_metrics['ranks'][i]:>3d} "
        f"MLX rank={mlx_metrics['ranks'][i]:>3d} "
        f"| {query}"
    )

# ============================================================
# SPEED
# ============================================================

print()
print("=" * 70)
print("EMBEDDING SPEED")
print("=" * 70)

speed_results = []

for batch_size in BATCH_SIZES:

    texts = corpus_texts[:batch_size]

    for _ in range(WARMUP):
        hf_embed(texts)
        mlx_embed(texts)

    hf_times = []
    mlx_times = []

    for _ in range(RUNS):

        start = time.perf_counter()
        hf_embed(texts)
        hf_times.append(
            time.perf_counter() - start
        )

        start = time.perf_counter()
        mlx_embed(texts)
        mlx_times.append(
            time.perf_counter() - start
        )

    hf_time = np.median(hf_times)
    mlx_time = np.median(mlx_times)

    hf_rate = batch_size / hf_time
    mlx_rate = batch_size / mlx_time

    speedup = hf_time / mlx_time

    speed_results.append(
        (
            batch_size,
            hf_time,
            mlx_time,
            speedup,
        )
    )

    print()
    print("-" * 70)
    print(f"BATCH SIZE: {batch_size}")
    print("-" * 70)

    print(
        f"HF  : {hf_time:.4f}s | "
        f"{hf_rate:.2f} embeddings/sec"
    )

    print(
        f"MLX : {mlx_time:.4f}s | "
        f"{mlx_rate:.2f} embeddings/sec"
    )

    print(f"Speedup: {speedup:.2f}x")

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print()
print("RETRIEVAL")
print("-" * 70)
print(
    f"HF  Top-1: {hf_metrics['top1'] * 100:.1f}% | "
    f"Top-3: {hf_metrics['top3'] * 100:.1f}% | "
    f"Top-5: {hf_metrics['top5'] * 100:.1f}% | "
    f"MRR: {hf_metrics['mrr']:.4f}"
)

print(
    f"MLX Top-1: {mlx_metrics['top1'] * 100:.1f}% | "
    f"Top-3: {mlx_metrics['top3'] * 100:.1f}% | "
    f"Top-5: {mlx_metrics['top5'] * 100:.1f}% | "
    f"MRR: {mlx_metrics['mrr']:.4f}"
)

print()
print("NUMERICAL AGREEMENT")
print("-" * 70)
print(
    f"Embedding cosine mean: "
    f"{cos.mean():.9f}"
)
print(
    f"Maximum absolute diff: "
    f"{np.max(np.abs(hf_test - mlx_test)):.9f}"
)

print()
print("SPEED")
print("-" * 70)

for batch, ht, mt, sp in speed_results:
    print(
        f"Batch {batch:>2}: "
        f"{sp:.2f}x MLX speedup"
    )

print()
print("=" * 70)
print("DONE")
print("=" * 70)
