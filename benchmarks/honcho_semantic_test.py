import os
import sys
import time
import uuid
import numpy as np
import mlx.core as mx

from honcho import Honcho

# ============================================================
# CONFIG
# ============================================================

MODEL_DIR = os.path.expanduser(
    "~/.omlx/models/nomic-embed-text-v1.5"
)

WORKSPACE_ID = f"nomic-mlx-semantic-{uuid.uuid4().hex[:8]}"
SESSION_ID = "semantic-test"
TOP_K = 5

# ============================================================
# IMPORT YOUR VALIDATED MLX MODEL
# ============================================================

sys.path.insert(0, MODEL_DIR)

from model import NomicBert, mean_pool, normalize_embeddings
from transformers import AutoTokenizer

# ============================================================
# CONTROLLED SEMANTIC MEMORY CORPUS
# ============================================================

CORPUS = [
    ("gpu", "I use a Mac mini with an Apple M4 chip for my local AI experiments."),
    ("memory", "The machine has 16 GB of unified memory."),
    ("llm", "I run Qwen 3.5 models locally using MLX and oMLX."),
    ("quantization", "I experiment with oQ quantization levels to fit larger models into limited memory."),
    ("agent", "I use Hermes Agent with local models and external coding tools."),
    ("embedding", "I converted Nomic Embed Text v1.5 to MLX for local embedding inference."),
    ("benchmark", "I care about comparing MLX inference speed and numerical agreement with Hugging Face."),
    ("context", "My local Qwen model can handle a 32K context window."),
    ("storage", "My Mac mini has a relatively small internal SSD, so model storage is a constraint."),
    ("vision", "I have also experimented with Qwen vision-language models through MLX."),
    ("unrelated1", "The Pacific Ocean is the largest ocean on Earth."),
    ("unrelated2", "Photosynthesis allows plants to convert light energy into chemical energy."),
]

QUERIES = [
    ("gpu", "What computer am I using for my local AI setup?"),
    ("memory", "How much unified RAM does my machine have?"),
    ("llm", "Which language models am I running locally?"),
    ("quantization", "What am I doing to make larger models fit in memory?"),
    ("agent", "Which agent framework am I using with my local AI models?"),
    ("embedding", "Which embedding model did I convert to MLX?"),
    ("benchmark", "What am I comparing between MLX and Hugging Face?"),
    ("context", "How large a context can my local Qwen model handle?"),
    ("storage", "What hardware limitation affects how many models I can keep locally?"),
    ("vision", "Have I worked with vision-language models locally?"),
]

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("HONCHO + MLX NOMIC v1.5 SEMANTIC TEST")
print("=" * 70)
print()
print("Workspace:", WORKSPACE_ID)
print("Model    :", MODEL_DIR)
print()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
)

mlx = NomicBert()

weights = mx.load(
    os.path.join(MODEL_DIR, "model.safetensors")
)

mlx.load_weights(list(weights.items()))

print("✓ MLX model loaded")
print()

# ============================================================
# HONCHO
# ============================================================

api_key = os.environ.get("HONCHO_API_KEY")

if not api_key:
    raise SystemExit(
        "HONCHO_API_KEY is not set.\n"
        "Export it first, then rerun this command."
    )

honcho = Honcho(
    workspace_id=WORKSPACE_ID,
    api_key=api_key,
)

user = honcho.peer("semantic-test-user")
assistant = honcho.peer("semantic-test-assistant")

session = honcho.session(SESSION_ID)
session.add_peers([user, assistant])

messages = []

for label, text in CORPUS:
    messages.append(user.message(text))

print("=" * 70)
print("INGESTING CORPUS INTO HONCHO")
print("=" * 70)

session.add_messages(messages)

print(f"✓ Added {len(messages)} semantic memories")
print()

# ============================================================
# LOCAL MLX EMBEDDING
# ============================================================

def embed(texts):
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

    out = mlx(
        ids,
        types,
        mask,
    )

    pooled = mean_pool(
        out,
        mask,
    )

    # IMPORTANT:
    # emb_ln is already applied inside mlx()
    # before the transformer layers.
    emb = normalize_embeddings(pooled)

    mx.eval(emb)

    return np.array(emb)


print("=" * 70)
print("EMBEDDING CORPUS WITH MLX")
print("=" * 70)

corpus_texts = [text for _, text in CORPUS]

start = time.perf_counter()
corpus_embeddings = embed(corpus_texts)
embed_time = time.perf_counter() - start

print(
    f"✓ Embedded {len(corpus_texts)} memories "
    f"in {embed_time:.4f}s"
)
print()

# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def cosine_scores(query_embedding, corpus_embeddings):
    return corpus_embeddings @ query_embedding


query_texts = [q for _, q in QUERIES]
query_embeddings = embed(query_texts)

results = []

print("=" * 70)
print("SEMANTIC RETRIEVAL")
print("=" * 70)

for qi, ((expected, query), qemb) in enumerate(
    zip(QUERIES, query_embeddings)
):

    scores = cosine_scores(qemb, corpus_embeddings)

    order = np.argsort(-scores)

    ranked_labels = [
        CORPUS[i][0]
        for i in order
    ]

    ranked_scores = [
        float(scores[i])
        for i in order
    ]

    rank = (
        ranked_labels.index(expected) + 1
        if expected in ranked_labels
        else None
    )

    top1 = ranked_labels[0] == expected
    top3 = expected in ranked_labels[:3]

    reciprocal_rank = (
        1.0 / rank
        if rank is not None
        else 0.0
    )

    results.append(
        {
            "expected": expected,
            "rank": rank,
            "top1": top1,
            "top3": top3,
            "rr": reciprocal_rank,
        }
    )

    print()
    print(f"Q{qi + 1:02d}: {query}")
    print(f"Expected: {expected}")
    print()

    for r, idx in enumerate(order[:TOP_K], 1):
        label, text = CORPUS[idx]

        marker = "✓" if label == expected else " "

        print(
            f"{marker} {r}. "
            f"{label:12s} "
            f"score={scores[idx]:.6f}"
        )
        print(f"     {text}")

    print(
        f"--> expected rank: {rank} | "
        f"Top-1: {'YES' if top1 else 'NO'} | "
        f"Top-3: {'YES' if top3 else 'NO'}"
    )

# ============================================================
# SUMMARY
# ============================================================

top1_accuracy = np.mean(
    [r["top1"] for r in results]
)

top3_accuracy = np.mean(
    [r["top3"] for r in results]
)

mrr = np.mean(
    [r["rr"] for r in results]
)

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print(
    f"Queries       : {len(results)}"
)

print(
    f"Top-1 accuracy: {top1_accuracy * 100:.1f}%"
)

print(
    f"Top-3 accuracy: {top3_accuracy * 100:.1f}%"
)

print(
    f"MRR           : {mrr:.4f}"
)

print(
    f"Embedding time: {embed_time:.4f}s"
)

print()
print("=" * 70)
print("HONCHO WORKSPACE")
print("=" * 70)

print(WORKSPACE_ID)

print()
print("=" * 70)
print("DONE")
print("=" * 70)
