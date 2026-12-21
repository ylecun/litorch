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
UNAME_S="$(uname -s)"

if [ ! -f "$DEST/include/mujoco/mujoco.h" ]; then
    echo "=== Downloading official MuJoCo ${MUJOCO_VERSION} C SDK (${UNAME_S}) ==="
    if [ "$UNAME_S" = "Darwin" ]; then
        URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/mujoco-${MUJOCO_VERSION}-macos-universal2.dmg"
        TMP_DMG="$(mktemp /tmp/mujoco-XXXXXX.dmg)"
        MNT_DIR="$(mktemp -d /tmp/mujoco-mnt-XXXXXX)"
        cleanup() {
            hdiutil detach "$MNT_DIR" -quiet 2>/dev/null || true
            rmdir "$MNT_DIR" 2>/dev/null || true
            rm -f "$TMP_DMG"
        }
        trap cleanup EXIT
        curl -fL --progress-bar "$URL" -o "$TMP_DMG"
        hdiutil attach -nobrowse -readonly -mountpoint "$MNT_DIR" "$TMP_DMG" >/dev/null
        mkdir -p "$DEST/include"
        rm -rf "$DEST/mujoco.framework"
        cp -R "$MNT_DIR/mujoco.framework" "$DEST/mujoco.framework"
        ln -sfn ../mujoco.framework/Headers "$DEST/include/mujoco"
        if [ -d "$MNT_DIR/model" ]; then
            cp -R "$MNT_DIR/model" "$DEST/model"
        elif [ -d "$MNT_DIR/MuJoCo.app/Contents/Resources/model" ]; then
            cp -R "$MNT_DIR/MuJoCo.app/Contents/Resources/model" "$DEST/model"
        fi
    else
        URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/mujoco-${MUJOCO_VERSION}-linux-x86_64.tar.gz"
        TMP_TGZ="$(mktemp /tmp/mujoco-XXXXXX.tar.gz)"
        trap 'rm -f "$TMP_TGZ"' EXIT
        curl -fL --progress-bar "$URL" -o "$TMP_TGZ"
        mkdir -p "$DEST"
        tar -xzf "$TMP_TGZ" --strip-components=1 -C "$DEST"
    fi
    echo "=== Installed MuJoCo ${MUJOCO_VERSION} into $DEST ==="
else
    echo "=== MuJoCo already present at $DEST ==="
fi

if [ -d "$ROOT_DIR/.venv/bin" ]; then
    export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi

if grep -q "^mujoco:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_mujoco.so ==="
    make mujoco
fi
