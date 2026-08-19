#!/usr/bin/env bash
set -euo pipefail

echo "Verifying oMLX installation and patches..."
OMLX_BIN=$(command -v omlx || true)
if [ -z "$OMLX_BIN" ]; then
    echo "FAIL: oMLX not found in PATH."
    exit 1
fi

OMLX_VERSION=$("$OMLX_BIN" --version 2>/dev/null || echo "unknown")
echo "oMLX version: $OMLX_VERSION"

OMLX_PYTHON=$(head -n 1 "$OMLX_BIN" | sed 's/^#!//')
if [ ! -x "$OMLX_PYTHON" ]; then
    OMLX_PYTHON="python3"
fi

OMLX_PKG_DIR=$("$OMLX_PYTHON" -c "import os, omlx; print(os.path.dirname(omlx.__file__))" 2>/dev/null || true)

if [ -z "$OMLX_PKG_DIR" ] || [ ! -d "$OMLX_PKG_DIR" ]; then
    echo "FAIL: Could not determine oMLX package directory."
    exit 1
fi

FAIL=0

if [ ! -f "$OMLX_PKG_DIR/models/nomic_bert.py" ]; then
    echo "FAIL: NomicBert support (nomic_bert.py) is missing."
    FAIL=1
else
    echo "PASS: NomicBert support exists."
fi

if grep -q '"nomic-embed-text": "mean"' "$OMLX_PKG_DIR/models/embedding.py"; then
    echo "PASS: embedding.py contains Nomic embedding integration."
else
    echo "FAIL: embedding.py does NOT contain Nomic integration."
    FAIL=1
fi

if grep -q '"NomicBertModel": "nomic_bert"' "$OMLX_PKG_DIR/model_discovery.py"; then
    echo "PASS: model_discovery.py contains NomicBert architecture registration."
else
    echo "FAIL: model_discovery.py does NOT contain NomicBert architecture registration."
    FAIL=1
fi

if grep -q "NomicBERT v1.5 uses post-normalization" "$OMLX_PKG_DIR/models/nomic_bert.py"; then
    echo "PASS: NomicBert implementation is patched."
else
    echo "FAIL: NomicBert implementation is missing post-normalization patch."
    FAIL=1
fi

echo ""
if [ "$FAIL" -eq 0 ]; then
    echo "OVERALL: PASS"
else
    echo "OVERALL: FAIL"
    exit 1
fi
