#!/usr/bin/env bash
# scripts/setup_z3.sh — Install Microsoft Z3 shared library (libz3.so / libz3.dylib) locally into .opt/z3
set -euo pipefail
mkdir -p .opt/z3
python3 -m pip install --quiet --target .opt/z3 z3-solver
find .opt/z3 -name "libz3.*" | head -n 5
echo "Z3 installed into .opt/z3!"
