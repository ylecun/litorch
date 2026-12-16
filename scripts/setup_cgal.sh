#!/usr/bin/env bash
# Optional setup helper to install CGAL (cgal-cpp: header-only CGAL + Boost + GMP + MPFR + Eigen)
# into .opt/cgal and build LiTorch's CGAL extension (build/liblitorch_cgal.so).
#
# Usage:
#   bash scripts/setup_cgal.sh

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DEST="$ROOT_DIR/.opt/cgal"

if [ ! -f "$DEST/include/CGAL/version.h" ]; then
    echo "=== Installing CGAL (cgal-cpp + eigen + gmp + mpfr + boost) into $DEST ==="
    if command -v conda >/dev/null 2>&1; then
        conda create -y -p "$DEST" -c conda-forge --override-channels cgal-cpp eigen
    else
        echo "Error: conda not found. Install libcgal-dev, libeigen3-dev, libgmp-dev, libmpfr-dev and run: make cgal CGAL_PREFIX=/usr" >&2
        exit 1
    fi
    echo "=== Installed CGAL into $DEST ==="
else
    echo "=== CGAL already present at $DEST ==="
fi

if grep -q "^cgal:" Makefile 2>/dev/null; then
    echo "=== Building build/liblitorch_cgal.so ==="
    make cgal
fi
