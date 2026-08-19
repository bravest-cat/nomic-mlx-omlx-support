# Baseline Evaluation

This document outlines the known-good evaluation metrics that must be preserved when modifying the MLX implementation, upgrading the oMLX framework, or creating new conversions.

### HF → MLX Equivalent (Direct Inference)

*   **Cosine similarity mean:** ≈ 0.999999762
*   **Max absolute difference:** ≈ 0.000202283
*   **Retrieval Top-1 / Top-3 / Top-5:** 100%
*   **MRR (Mean Reciprocal Rank):** 1.0

### MLX → oMLX Equivalent (API via `/v1/embeddings`)

*   **Cosine similarity mean:** ≈ 1.000000000
*   **Max absolute difference:** ≈ 0.000000164
*   **Retrieval Top-1 / Top-3 / Top-5:** 100%
*   **MRR (Mean Reciprocal Rank):** 1.0
*   **Exact rank agreement:** 100%

### API Contract

The updated framework must preserve the exact expected output structure from the standard completions API:
```bash
POST http://127.0.0.1:8000/v1/embeddings
```
