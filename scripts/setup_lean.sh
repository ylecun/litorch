#!/usr/bin/env bash
# scripts/setup_lean.sh — Install Lean 4 (via elan into .opt/elan) and build the
# native Lean 4 interactive tactic JSON-RPC server (`build/lean_tactic_server`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ELAN_DIR="${ROOT_DIR}/.opt/elan"
TOOLCHAIN="${LEAN_TOOLCHAIN:-stable}"

# 1. Locate or install Lean 4 via elan (self-contained inside .opt/elan)
if command -v lean >/dev/null 2>&1 && command -v lake >/dev/null 2>&1; then
    echo "[setup_lean] Using system Lean: $(lean --version)"
elif [ -x "${HOME}/.elan/bin/lean" ]; then
    export PATH="${HOME}/.elan/bin:${PATH}"
    echo "[setup_lean] Using ~/.elan Lean: $(lean --version)"
else
    export ELAN_HOME="${ELAN_DIR}"
    export PATH="${ELAN_DIR}/bin:${PATH}"
    if [ ! -x "${ELAN_DIR}/bin/elan" ]; then
        echo "[setup_lean] Installing elan + Lean 4 (${TOOLCHAIN}) into ${ELAN_DIR}..."
        mkdir -p "${ELAN_DIR}"
        curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
            | sh -s -- -y --no-modify-path --default-toolchain "${TOOLCHAIN}"
    fi
    echo "[setup_lean] Installed Lean: $(lean --version)"
fi

# 2. Build the native Lean 4 tactic JSON-RPC server via Lake
SRV_DIR="${ROOT_DIR}/.opt/lean_server"
mkdir -p "${SRV_DIR}" "${ROOT_DIR}/build"
cp "${SCRIPT_DIR}/lean_tactic_server.lean" "${SRV_DIR}/Main.lean"

cat > "${SRV_DIR}/lakefile.toml" <<'EOF'
name = "lean_tactic_server"
version = "0.1.0"
defaultTargets = ["lean_tactic_server"]

[[lean_exe]]
name = "lean_tactic_server"
root = "Main"
supportInterpreter = true
EOF

LEAN_VER="$(lean --version | sed -E 's/.*version ([0-9]+\.[0-9]+\.[0-9]+[^, ]*).*/\1/')"
echo "leanprover/lean4:v${LEAN_VER}" > "${SRV_DIR}/lean-toolchain"

echo "[setup_lean] Building native Lean 4 tactic server..."
(cd "${SRV_DIR}" && lake build)
cp "${SRV_DIR}/.lake/build/bin/lean_tactic_server" "${ROOT_DIR}/build/lean_tactic_server"
echo "[setup_lean] Built: ${ROOT_DIR}/build/lean_tactic_server"
