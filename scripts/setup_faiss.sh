#!/usr/bin/env bash
# Optional setup helper to install Meta's FAISS C++ library (`libfaiss`)
# into .opt/faiss and build LiTorch's FAISS extension (build/liblitorch_faiss.so).
#
# Usage:
#   ./scripts/setup_faiss.sh            # Install libfaiss (CPU) into .opt/faiss & build

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DEST="$ROOT_DIR/.opt/faiss"

if [ ! -f "$DEST/include/faiss/Index.h" ]; then
    echo "=== Installing Meta FAISS (libfaiss CPU) into $DEST ==="
    if command -v conda >/dev/null 2>&1; then
        conda create -y -p "$DEST" -c conda-forge --override-channels "libfaiss=*=*_cpu"
    else
        echo "Error: conda not found. Install libfaiss (e.g. libfaiss-dev) and run: make faiss FAISS_PREFIX=/usr" >&2
        exit 1
    fi
    echo "=== Installed FAISS into $DEST ==="
else
    echo "=== FAISS already present at $DEST ==="
fi

if grep -q "^faiss:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_faiss.so ==="
    make faiss
fi
