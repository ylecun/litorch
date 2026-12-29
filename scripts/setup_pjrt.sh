#!/usr/bin/env bash
# scripts/setup_pjrt.sh — Install Prebuilt OpenXLA PJRT C-API Plugin(s) & Build liblitorch_pjrt.so
#
# Usage:
#   bash scripts/setup_pjrt.sh --cpu          # Install XLA CPU PJRT plugin (Linux x86_64/aarch64)
#   bash scripts/setup_pjrt.sh --cuda         # Install NVIDIA CUDA 12 PJRT plugin (Linux x86_64/aarch64)
#   bash scripts/setup_pjrt.sh --cuda13       # Install NVIDIA CUDA 13 PJRT plugin
#   bash scripts/setup_pjrt.sh --tpu          # Install Google Cloud TPU PJRT plugin (libtpu.so)
#   bash scripts/setup_pjrt.sh --rocm         # Install AMD ROCm PJRT plugin (Linux x86_64)
#   bash scripts/setup_pjrt.sh --mps          # Install Apple Silicon Metal PJRT plugin (macOS arm64)
#   bash scripts/setup_pjrt.sh --xpu          # Install Intel oneAPI XPU PJRT plugin (Linux x86_64)
#
# Zero Python at runtime and zero OpenXLA Bazel build required.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PJRT_LIB_DIR="$ROOT_DIR/.opt/pjrt/lib"
mkdir -p "$PJRT_LIB_DIR"

ARCH="$(uname -m)"
OS="$(uname -s)"
TARGETS=()

if [ $# -eq 0 ]; then
    if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
        TARGETS=("mps")
    elif [ "$OS" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_MAJ="$(python3 -c 'import torch; print((torch.version.cuda or "12").split(".")[0])' 2>/dev/null || echo 12)"
        if [ "$CUDA_MAJ" = "13" ]; then
            TARGETS=("cuda13")
        else
            TARGETS=("cuda12")
        fi
    else
        TARGETS=("cpu")
    fi
else
    for arg in "$@"; do
        case "$arg" in
            --cpu)    TARGETS+=("cpu") ;;
            --cuda|--cuda12) TARGETS+=("cuda12") ;;
            --cuda13) TARGETS+=("cuda13") ;;
            --tpu)    TARGETS+=("tpu") ;;
            --rocm)   TARGETS+=("rocm") ;;
            --mps)    TARGETS+=("mps") ;;
            --xpu)    TARGETS+=("xpu") ;;
            -h|--help)
                sed -n '2,12p' "$0"
                exit 0
                ;;
            *)
                echo "Unknown option: $arg" >&2
                exit 1
                ;;
        esac
    done
fi

# Fetch latest machine-moon/pjrt release tag (synced daily from OpenXLA/JAX releases)
# Buffer JSON first so `sed`/`head` never closes `curl` early with SIGPIPE under `set -o pipefail`.
if [ -z "${PJRT_RELEASE_TAG:-}" ]; then
    RELEASE_JSON="$(curl -fsSL https://api.github.com/repos/machine-moon/pjrt/releases/latest)"
    TAG="$(printf '%s\n' "$RELEASE_JSON" | sed -nE 's/.*"tag_name":[[:space:]]*"([^"]+)".*/\1/p' | head -n 1)"
else
    TAG="${PJRT_RELEASE_TAG}"
fi
BASE_URL="https://github.com/machine-moon/pjrt/releases/download/${TAG}"
echo "[pjrt] Using OpenXLA PJRT release: ${TAG}"

download_plugin() {
    local asset="$1"
    local dest="$2"
    echo "[pjrt] Downloading ${asset} -> ${dest} ..."
    curl -fSL "${BASE_URL}/${asset}" -o "${dest}"
    chmod +x "${dest}" || true
}

for tgt in "${TARGETS[@]}"; do
    case "$tgt" in
        cpu)
            if [ "$OS" = "Linux" ] && [ "$ARCH" = "x86_64" ]; then
                download_plugin "cpu__x86_64__xla_cpu_pjrt.so" "$PJRT_LIB_DIR/pjrt_c_api_cpu_plugin.so"
            elif [ "$OS" = "Linux" ] && [ "$ARCH" = "aarch64" ]; then
                download_plugin "cpu__aarch64__xla_cpu_pjrt.so" "$PJRT_LIB_DIR/pjrt_c_api_cpu_plugin.so"
            else
                echo "[pjrt] Unsupported OS/arch for CPU plugin: ${OS}/${ARCH}" >&2
                exit 1
            fi
            ;;
        cuda12)
            download_plugin "cuda__12__${ARCH}__xla_cuda_plugin.so" "$PJRT_LIB_DIR/pjrt_c_api_cuda_plugin.so"
            ;;
        cuda13)
            download_plugin "cuda__13__${ARCH}__xla_cuda_plugin.so" "$PJRT_LIB_DIR/pjrt_c_api_cuda_plugin.so"
            ;;
        tpu)
            download_plugin "tpu__x86_64__libtpu.so" "$PJRT_LIB_DIR/pjrt_c_api_tpu_plugin.so"
            ;;
        rocm)
            download_plugin "rocm__6__x86_64__xla_rocm_plugin.so" "$PJRT_LIB_DIR/pjrt_c_api_rocm_plugin.so"
            ;;
        mps)
            download_plugin "mps__arm64__libpjrt_plugin_mps.dylib" "$PJRT_LIB_DIR/pjrt_c_api_mps_plugin.dylib"
            download_plugin "mps__arm64__mlx.metallib" "$PJRT_LIB_DIR/mlx.metallib"
            ;;
        xpu)
            download_plugin "xpu__x86_64__xla_oneapi_plugin.so" "$PJRT_LIB_DIR/pjrt_c_api_xpu_plugin.so"
            ;;
    esac
done

echo "[pjrt] Building build/liblitorch_pjrt.so ..."
make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" pjrt

echo "[pjrt] Ready! Try: ./litorch tests/test_xla.scm"
