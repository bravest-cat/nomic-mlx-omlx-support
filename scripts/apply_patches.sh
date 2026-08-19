#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$(cd "$SCRIPT_DIR/../patches" && pwd)"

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

echo "Checking current patch state..."
if "$SCRIPT_DIR/verify_patches.sh" > /dev/null 2>&1; then
    echo "SUCCESS: The complete Nomic patch set is already applied."
    exit 0
fi

echo "Installation is pristine or partially patched. Applying necessary patches safely..."

# Patch 1: embedding.py
if grep -q '"nomic-embed-text": "mean"' "$OMLX_PKG_DIR/models/embedding.py"; then
    echo " -> embedding.py is already patched. Skipping."
else
    echo " -> Patching embedding.py..."
    patch -N -d "$OMLX_PKG_DIR" -p1 < "$PATCH_DIR/omlx_embedding.patch"
fi

# Patch 2: model_discovery.py
if grep -q '"NomicBertModel": "nomic_bert"' "$OMLX_PKG_DIR/model_discovery.py"; then
    echo " -> model_discovery.py is already patched. Skipping."
else
    echo " -> Patching model_discovery.py..."
    patch -N -d "$OMLX_PKG_DIR" -p1 < "$PATCH_DIR/omlx_model_discovery.patch"
fi

# Patch 3: nomic_bert.py
if [ -f "$OMLX_PKG_DIR/models/nomic_bert.py" ] && grep -q "NomicBERT v1.5 uses post-normalization" "$OMLX_PKG_DIR/models/nomic_bert.py"; then
    echo " -> nomic_bert.py is already patched. Skipping."
else
    echo " -> Patching nomic_bert.py..."
    patch -N -d "$OMLX_PKG_DIR" -p1 < "$PATCH_DIR/omlx_nomic_bert.patch"
fi

echo ""
echo "Verifying final patch state..."
if "$SCRIPT_DIR/verify_patches.sh"; then
    echo "SUCCESS: All Nomic patches have been successfully applied."
    exit 0
else
    echo "ERROR: Verification failed after patching. Some patches may have failed to apply."
    exit 1
fi
