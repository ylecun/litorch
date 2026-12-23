#!/usr/bin/env bash
# Optional setup helper for Intel Core Ultra acceleration in LiTorch:
#   - Intel Arc GPU (XPU) training via PyTorch XPU (SYCL)
#   - Intel NPU / Arc GPU / CPU inference via OpenVINO C++ SDK
#
# Regular CPU users do NOT need to run this script: `make` works out of the box.
#
# Usage:
#   ./scripts/setup_intel_accel.sh --openvino      # Install optional OpenVINO C++ SDK into .opt/openvino & build liblitorch_ov.so
#   ./scripts/setup_intel_accel.sh --xpu           # Install optional PyTorch 2.7.1+xpu into .opt/torch-xpu & build litorch with USE_XPU=1
#   ./scripts/setup_intel_accel.sh --all           # Install & build both XPU and OpenVINO
#   ./scripts/setup_intel_accel.sh --cpu-only      # Rebuild litorch cleanly in portable CPU-only mode
#   ./scripts/setup_intel_accel.sh --drivers-info  # Print Linux driver status for Arc GPU (/dev/dri) & NPU (/dev/accel)

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

install_openvino() {
    echo "=== Installing optional OpenVINO C++ SDK into .opt/openvino ==="
    if [ -f ".opt/openvino/include/openvino/openvino.hpp" ] || \
       [ -f ".opt/openvino/runtime/include/openvino/openvino.hpp" ] || \
       [ -f "/opt/intel/openvino/runtime/include/openvino/openvino.hpp" ]; then
        echo "  OpenVINO C++ headers already present"
    else
        local arch uname_s distro_tag ov_ver ov_build ov_url tmp_tgz
        uname_s="$(uname -s)"
        arch="$(uname -m)"
        if [ "$uname_s" = "Darwin" ]; then
            echo "On macOS, install OpenVINO via Homebrew: brew install openvino" >&2
            exit 1
        fi
        if [ "$arch" != "x86_64" ]; then
            echo "Unsupported architecture '$arch' for automatic OpenVINO Linux archive download." >&2
            echo "Download the OpenVINO C++ runtime from https://docs.openvino.ai and set OPENVINO_PREFIX." >&2
            exit 1
        fi
        distro_tag="ubuntu24"
        if [ -r /etc/os-release ]; then
            case "$(. /etc/os-release && echo "${VERSION_ID:-}")" in
                26.*) distro_tag="ubuntu26" ;;
                24.*) distro_tag="ubuntu24" ;;
                22.*) distro_tag="ubuntu22" ;;
            esac
        fi
        ov_ver="${OPENVINO_VERSION:-2026.5.1}"
        ov_build="${OPENVINO_BUILD:-2026.5.1.23908.ab249a03430}"
        ov_url="${OPENVINO_URL:-https://storage.openvinotoolkit.org/repositories/openvino/packages/${ov_ver}/linux/openvino_toolkit_${distro_tag}_${ov_build}_x86_64.tgz}"
        mkdir -p "$ROOT_DIR/.opt/openvino"
        tmp_tgz="$(mktemp /tmp/openvino_XXXXXX.tgz)"
        echo "  Downloading $ov_url ..."
        if ! curl -fL "$ov_url" -o "$tmp_tgz"; then
            rm -f "$tmp_tgz"
            echo "Error: Failed to download OpenVINO archive ($ov_url)." >&2
            echo "Set OPENVINO_URL or install from https://docs.openvino.ai and pass OPENVINO_PREFIX=/path/to/runtime." >&2
            exit 1
        fi
        tar -xzf "$tmp_tgz" -C "$ROOT_DIR/.opt/openvino" --strip-components=1
        rm -f "$tmp_tgz"
        echo "  Installed OpenVINO C++ SDK into $ROOT_DIR/.opt/openvino"
    fi
    echo "=== Building build/liblitorch_ov.so ==="
    make openvino
}

install_xpu() {
    echo "=== Installing optional PyTorch 2.7.1+xpu into .opt/torch-xpu ==="
    if [ ! -d ".opt/torch-xpu" ]; then
        python3 -m venv "$ROOT_DIR/.opt/torch-xpu"
        "$ROOT_DIR/.opt/torch-xpu/bin/pip" install --no-deps --index-url https://download.pytorch.org/whl/xpu torch==2.7.1
        "$ROOT_DIR/.opt/torch-xpu/bin/pip" install --no-deps \
            intel-sycl-rt==2025.0.4 intel-cmplr-lib-rt==2025.0.4 intel-cmplr-lib-ur==2025.0.4 \
            intel-pti==0.10.1 umf==0.9.1 tcmlib==1.2.0 intel-openmp mkl
    else
        echo "  Already present at .opt/torch-xpu"
    fi
    echo "=== Rebuilding litorch with USE_XPU=1 ==="
    make clean
    make -j"$(nproc)" USE_XPU=1 all
    if [ -f ".opt/openvino/include/openvino/openvino.hpp" ] || \
       [ -f ".opt/openvino/runtime/include/openvino/openvino.hpp" ]; then
        make USE_XPU=1 openvino
    fi
}

drivers_info() {
    echo "=== Intel Accelerator Hardware & Userspace Driver Check ==="
    echo "Kernel devices:"
    ls -la /dev/dri/renderD* /dev/accel/accel* 2>/dev/null || true
    echo
    echo "Level Zero ICD drivers in /usr/lib/x86_64-linux-gnu/:"
    ls -la /usr/lib/x86_64-linux-gnu/libze* 2>/dev/null || true
    echo
    echo "Notes for Ubuntu Linux:"
    echo "  1. For Intel Arc GPU (PyTorch XPU & OpenVINO GPU):"
    echo "       sudo apt update && sudo apt install -y libze-intel-gpu1 intel-opencl-icd"
    echo "  2. For Intel Core Ultra NPU (OpenVINO NPU on /dev/accel/accel0):"
    echo "       Install Intel linux-npu-driver .deb packages from:"
    echo "       https://github.com/intel/linux-npu-driver/releases"
    echo "       (intel-driver-compiler-npu, intel-fw-npu, intel-level-zero-npu)"
}

case "${1:-}" in
    --openvino)     install_openvino ;;
    --xpu)          install_xpu ;;
    --all)          install_openvino; install_xpu ;;
    --cpu-only)     make clean && make -j"$(nproc)" USE_XPU=0 all ;;
    --drivers-info) drivers_info ;;
    *)
        echo "Usage: $0 [--openvino | --xpu | --all | --cpu-only | --drivers-info]"
        exit 1
        ;;
esac
