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
    echo "Error: FFmpeg development libraries not found." >&2
    echo "Install them with './lipip install video --sys-deps', or directly via your OS package manager:" >&2
    echo "  Ubuntu/Debian: sudo apt-get install -y libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libjpeg-dev" >&2
    echo "  macOS:         brew install ffmpeg jpeg-turbo" >&2
    echo "  Fedora:        sudo dnf install -y ffmpeg-free-devel libjpeg-turbo-devel" >&2
    echo "  Arch Linux:    sudo pacman -S --needed ffmpeg libjpeg-turbo" >&2
    exit 1
fi

if grep -q "^video:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_video.so ==="
    make video
fi
