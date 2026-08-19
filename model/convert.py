from pathlib import Path
import json

import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open
from mlx.utils import tree_flatten

from model import NomicBert


SNAP = Path.home() / (
    ".cache/huggingface/hub/"
    "models--nomic-ai--nomic-embed-text-v1.5/"
    "snapshots/"
    "e9b6763023c676ca8431644204f50c2b100d9aab"
)

OUT = Path.cwd() / "model.safetensors"


def load_hf_weights():
    weights = {}

    with safe_open(
        SNAP / "model.safetensors",
        framework="numpy",
    ) as f:
        for key in f.keys():
            weights[key] = mx.array(f.get_tensor(key))

    return weights


def set_path(tree, path, value):
    parts = path.split(".")

    obj = tree

    for part in parts[:-1]:
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)

    last = parts[-1]

    if last.isdigit():
        obj[int(last)] = value
    else:
        setattr(obj, last, value)


def main():
    with open(SNAP / "config.json") as f:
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

    hf = load_hf_weights()

    mlx_weights = dict(
        tree_flatten(model.parameters())
    )

    converted = {}

    # Embeddings
    converted["word_embeddings.weight"] = hf[
        "embeddings.word_embeddings.weight"
    ]

    converted["token_type_embeddings.weight"] = hf[
        "embeddings.token_type_embeddings.weight"
    ]

    converted["emb_ln.weight"] = hf[
        "emb_ln.weight"
    ]

    converted["emb_ln.bias"] = hf[
        "emb_ln.bias"
    ]

    # Transformer layers
    for i in range(config["num_hidden_layers"]):
        prefix = f"encoder.layers.{i}"

        converted[
            f"layers.{i}.norm1.weight"
        ] = hf[f"{prefix}.norm1.weight"]

        converted[
            f"layers.{i}.norm1.bias"
        ] = hf[f"{prefix}.norm1.bias"]

        converted[
            f"layers.{i}.attn.Wqkv.weight"
        ] = hf[f"{prefix}.attn.Wqkv.weight"]

        converted[
            f"layers.{i}.attn.out_proj.weight"
        ] = hf[f"{prefix}.attn.out_proj.weight"]

        converted[
            f"layers.{i}.norm2.weight"
        ] = hf[f"{prefix}.norm2.weight"]

        converted[
            f"layers.{i}.norm2.bias"
        ] = hf[f"{prefix}.norm2.bias"]

        converted[
            f"layers.{i}.mlp.fc11.weight"
        ] = hf[f"{prefix}.mlp.fc11.weight"]

        converted[
            f"layers.{i}.mlp.fc12.weight"
        ] = hf[f"{prefix}.mlp.fc12.weight"]

        converted[
            f"layers.{i}.mlp.fc2.weight"
        ] = hf[f"{prefix}.mlp.fc2.weight"]

    # Convert everything to FP16 for the first MLX checkpoint.
    converted = {
        k: v.astype(mx.float16)
        for k, v in converted.items()
    }

    mx.save_safetensors(
        str(OUT),
        converted,
    )

    print(f"Saved: {OUT}")
    print(f"Tensors: {len(converted)}")

    for k, v in converted.items():
        print(f"{k:55} {tuple(v.shape)} {v.dtype}")


if __name__ == "__main__":
    main()
