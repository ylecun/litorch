#!/usr/bin/env bash
# Optional setup helper to install the official Google DeepMind MuJoCo C SDK
# into .opt/mujoco and build LiTorch's MuJoCo extension (build/liblitorch_mujoco.so).
#
# Usage:
#   ./scripts/setup_mujoco.sh            # Install MuJoCo 4.1.0 into .opt/mujoco & build
#   MUJOCO_VERSION=3.3.0 ./scripts/setup_mujoco.sh

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MUJOCO_VERSION="${MUJOCO_VERSION:-4.1.0}"
DEST="$ROOT_DIR/.opt/mujoco"
URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/mujoco-${MUJOCO_VERSION}-linux-x86_64.tar.gz"

if [ ! -f "$DEST/include/mujoco/mujoco.h" ]; then
    echo "=== Downloading official MuJoCo ${MUJOCO_VERSION} C SDK ==="
    TMP_TGZ="$(mktemp /tmp/mujoco-XXXXXX.tar.gz)"
    trap 'rm -f "$TMP_TGZ"' EXIT
    curl -fL --progress-bar "$URL" -o "$TMP_TGZ"
    mkdir -p "$DEST"
    tar -xzf "$TMP_TGZ" --strip-components=1 -C "$DEST"
    echo "=== Installed MuJoCo ${MUJOCO_VERSION} into $DEST ==="
else
    echo "=== MuJoCo already present at $DEST ==="
fi

if grep -q "^mujoco:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_mujoco.so ==="
    make mujoco
fi
