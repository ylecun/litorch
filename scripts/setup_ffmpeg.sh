#!/usr/bin/env bash
# Optional setup helper to install FFmpeg C/C++ libraries (libavformat, libavcodec,
# libavutil, libswscale + ffmpeg CLI) into .opt/ffmpeg and build LiTorch's Video
# & V4L2 Camera extension (build/liblitorch_video.so).
#
# Usage:
#   bash scripts/setup_ffmpeg.sh

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DEST="$ROOT_DIR/.opt/ffmpeg"

if [ -f "$DEST/include/libavformat/avformat.h" ]; then
    echo "=== FFmpeg already present at $DEST ==="
elif pkg-config --exists libavformat libavcodec libavutil libswscale 2>/dev/null || [ -f "/usr/include/libavformat/avformat.h" ] || [ -f "/usr/include/x86_64-linux-gnu/libavformat/avformat.h" ] || [ -f "/usr/include/aarch64-linux-gnu/libavformat/avformat.h" ] || [ -f "/opt/homebrew/include/libavformat/avformat.h" ]; then
    echo "=== Using system-installed FFmpeg libraries ==="
else
    echo "=== Installing FFmpeg (libavformat/libavcodec/libswscale) into $DEST ==="
    if command -v conda >/dev/null 2>&1; then
        conda create -y -p "$DEST" -c conda-forge --override-channels ffmpeg
    else
        echo "Error: FFmpeg dev libraries not found and conda is unavailable. Run './lipip install video --sys-deps' or install libavformat-dev libavcodec-dev libavutil-dev libswscale-dev." >&2
        exit 1
    fi
    echo "=== Installed FFmpeg into $DEST ==="
fi

if grep -q "^video:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_video.so ==="
    make video
fi
