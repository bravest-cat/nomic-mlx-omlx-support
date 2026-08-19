from pathlib import Path
import json

import mlx.core as mx
from transformers import AutoTokenizer

from model import NomicBert, mean_pool, normalize_embeddings


ROOT = Path.cwd()

with open(ROOT / "config.json") as f:
    config = json.load(f)

model = NomicBert(
    vocab_size=config["vocab_size"],
    hidden_size=config["hidden_size"],
    num_layers=config["num_hidden_layers"],
    num_heads=config["num_attention_heads"],
    intermediate_size=config["intermediate_size"],
    max_position_embeddings=config["max_position_embeddings"],
    type_vocab_size=config["type_vocab_size"],
    rope_theta=config["rotary_emb_base"],
    eps=config["layer_norm_eps"],
)

weights = mx.load(ROOT / "model.safetensors")
model.load_weights(list(weights.items()))

tokenizer = AutoTokenizer.from_pretrained(
    ROOT,
    local_files_only=True,
)

texts = [
    "search_document: The Mac Mini M4 has unified memory.",
    "search_query: What is the memory architecture of the Mac Mini M4?",
]

encoded = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="np",
)

input_ids = mx.array(encoded["input_ids"])
attention_mask = mx.array(encoded["attention_mask"])

hidden = model(
    input_ids,
    attention_mask=attention_mask,
)

embeddings = mean_pool(
    hidden,
    attention_mask,
)

embeddings = normalize_embeddings(embeddings)

mx.eval(embeddings)

print("Input shape:", input_ids.shape)
print("Hidden shape:", hidden.shape)
print("Embedding shape:", embeddings.shape)
print()
print("Embedding norms:")
print(mx.linalg.norm(embeddings, axis=-1))
print()
print("First 10 values:")
print(embeddings[:, :10])
