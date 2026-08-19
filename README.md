# Nomic Embed Text v1.5 - MLX + oMLX Integration

This repository contains the required implementations and patches to fully support **Nomic Embed Text v1.5** in direct MLX and the [oMLX](https://github.com/jundot/omlx) inference server.

## Overview

The Nomic Embed Text v1.5 model introduces specific architectural adjustments (such as post-normalization and customized SwiGLU gating) that standard Hugging Face BERT/RoBERTa conversions do not natively capture. 

This repository preserves:
1. The **MLX model implementation** (`model/model.py`) required for correct conversion and direct evaluation.
2. The **oMLX framework patches** (`patches/`) required to properly instantiate and pool the Nomic model within the oMLX API server.
3. **Regression Benchmarks** to verify zero-degradation performance against Hugging Face.

## Supported oMLX Version

Currently verified for: **oMLX 0.6.1**

## Installation / Patch Application

To apply these patches to your local oMLX installation:

```bash
# Verify your installation status
./scripts/verify_patches.sh

# Apply the patches to the oMLX site-packages
./scripts/apply_patches.sh
```

## Upgrade Procedure

When upgrading MLX or oMLX in the future, follow this strict procedure to avoid regressions:

1. Upgrade MLX/oMLX normally.
2. Detect the new version.
3. Recover the pristine source of the new oMLX version.
4. Apply these Nomic patches against the new source.
5. Resolve any conflicts if upstream modified the same code.
6. Run HF ↔ MLX regression tests (`benchmarks/`).
7. Run MLX ↔ oMLX regression tests.
8. Run semantic retrieval regression.
9. Verify the `/v1/embeddings` API endpoint.
10. Only use the upgraded installation once all tests pass.

## Hugging Face Model Artifact Structure

When pushing the model to Hugging Face, include only the following immutable artifacts:
- `model.safetensors`
- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `vocab.txt`

Do not commit these large binaries to this repository.

## Diagnostics

Diagnostic scripts like `layer_compare.py` are preserved in the `diagnostics/` folder to assist in resolving future layer-by-layer discrepancies if the model implementation changes.
