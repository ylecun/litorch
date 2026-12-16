#!/usr/bin/env bash
# Optional setup helper to install the official raylib C SDK into .opt/raylib
# and build LiTorch's raylib extension (build/liblitorch_raylib.so).
#
# Usage:
#   ./scripts/setup_raylib.sh            # Install raylib 5.5 into .opt/raylib & build
#   RAYLIB_VERSION=5.5 ./scripts/setup_raylib.sh

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RAYLIB_VERSION="${RAYLIB_VERSION:-5.5}"
DEST="$ROOT_DIR/.opt/raylib"
URL="https://github.com/raysan5/raylib/releases/download/${RAYLIB_VERSION}/raylib-${RAYLIB_VERSION}_linux_amd64.tar.gz"

if [ ! -f "$DEST/include/raylib.h" ]; then
    echo "=== Downloading official raylib ${RAYLIB_VERSION} C SDK ==="
    TMP_TGZ="$(mktemp /tmp/raylib-XXXXXX.tar.gz)"
    trap 'rm -f "$TMP_TGZ"' EXIT
    curl -fL --progress-bar "$URL" -o "$TMP_TGZ"
    mkdir -p "$DEST"
    tar -xzf "$TMP_TGZ" --strip-components=1 -C "$DEST"
    echo "=== Installed raylib ${RAYLIB_VERSION} into $DEST ==="
else
    echo "=== raylib already present at $DEST ==="
fi

if grep -q "^raylib:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_raylib.so ==="
    make raylib
fi
