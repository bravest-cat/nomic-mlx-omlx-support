#!/usr/bin/env bash
set -euo pipefail

echo "Detecting oMLX installation..."
OMLX_BIN=$(command -v omlx || true)
if [ -z "$OMLX_BIN" ]; then
    echo "ERROR: oMLX not found in PATH."
    exit 1
fi

OMLX_VERSION=$("$OMLX_BIN" --version 2>/dev/null || echo "unknown")
echo "Found oMLX version: $OMLX_VERSION"

if [[ "$OMLX_VERSION" != *"0.6.1"* ]]; then
    echo "ERROR: This patch set is only verified for oMLX 0.6.1."
    echo "Please update the patches and regression tests before applying to a new version."
    exit 1
fi

OMLX_PYTHON=$(head -n 1 "$OMLX_BIN" | sed 's/^#!//')
if [ ! -x "$OMLX_PYTHON" ]; then
    OMLX_PYTHON="python3"
fi

OMLX_PKG_DIR=$("$OMLX_PYTHON" -c "import os, omlx; print(os.path.dirname(omlx.__file__))" 2>/dev/null || true)

if [ -z "$OMLX_PKG_DIR" ] || [ ! -d "$OMLX_PKG_DIR" ]; then
    echo "ERROR: Could not determine oMLX package directory."
    exit 1
fi

echo "oMLX package directory: $OMLX_PKG_DIR"

PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../patches" && pwd)"

echo "Checking if patches are already applied..."

if grep -q '"nomic-embed-text": "mean"' "$OMLX_PKG_DIR/models/embedding.py"; then
    echo "SUCCESS: Patches appear to be already applied (found 'nomic-embed-text' in embedding.py)."
    exit 0
fi

echo "Applying patches..."
patch -d "$OMLX_PKG_DIR" -p1 < "$PATCH_DIR/omlx_embedding.patch"
patch -d "$OMLX_PKG_DIR" -p1 < "$PATCH_DIR/omlx_model_discovery.patch"
patch -d "$OMLX_PKG_DIR" -p1 < "$PATCH_DIR/omlx_nomic_bert.patch"

echo "Patches applied successfully."
