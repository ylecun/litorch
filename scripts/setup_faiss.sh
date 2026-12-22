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

if [ -f "$DEST/include/faiss/Index.h" ]; then
    echo "=== FAISS already present at $DEST ==="
elif [ -f "/usr/include/faiss/Index.h" ] || [ -f "/usr/local/include/faiss/Index.h" ] || [ -f "/opt/homebrew/include/faiss/Index.h" ]; then
    echo "=== Using system-installed FAISS headers ==="
else
    echo "=== Installing Meta FAISS (libfaiss CPU) into $DEST ==="
    if command -v conda >/dev/null 2>&1; then
        conda create -y -p "$DEST" -c conda-forge --override-channels "libfaiss=*=*_cpu"
    else
        echo "Error: FAISS headers not found and conda is unavailable. Run './lipip install faiss --sys-deps' or install libfaiss-dev." >&2
        exit 1
    fi
    echo "=== Installed FAISS into $DEST ==="
fi

if grep -q "^faiss:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_faiss.so ==="
    make faiss
fi
