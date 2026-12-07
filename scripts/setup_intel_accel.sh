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
    if [ ! -f ".opt/openvino/include/openvino/openvino.hpp" ]; then
        conda create -y -p "$ROOT_DIR/.opt/openvino" -c conda-forge --override-channels \
            libopenvino libopenvino-dev \
            libopenvino-intel-cpu-plugin libopenvino-intel-gpu-plugin libopenvino-intel-npu-plugin \
            libopenvino-onnx-frontend libopenvino-ir-frontend
    else
        echo "  Already present at .opt/openvino"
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
    if [ -f ".opt/openvino/include/openvino/openvino.hpp" ]; then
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
