#!/usr/bin/env bash
# scripts/setup_macos.sh — Install prerequisites and build LiTorch on macOS (Apple Silicon & Intel)
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is intended for macOS (Darwin)." >&2
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install from https://brew.sh and re-run." >&2
  exit 1
fi

echo "==> Installing Homebrew dependencies (libffi, readline, qt@6, ffmpeg, pkg-config)..."
brew install libffi readline qt@6 ffmpeg pkg-config

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

if ! python3 -c "import torch" >/dev/null 2>&1; then
  echo "==> PyTorch not found in active python3. Creating .venv and installing torch..."
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip torch numpy pillow pyarrow
fi

TORCH_PREFIX="$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
echo "==> Using TORCH_PREFIX=$TORCH_PREFIX"

make -j"$(sysctl -n hw.ncpu)" TORCH_PREFIX="$TORCH_PREFIX"

echo ""
echo "LiTorch built successfully on macOS!"
echo "  REPL : ./litorch"
echo "  IDE  : ./scripts/litorch-ide"
echo "  Tests: make test"
