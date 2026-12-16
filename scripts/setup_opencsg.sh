#!/usr/bin/env bash
# scripts/setup_opencsg.sh — Build and install OpenCSG 1.8.2 into .opt/opencsg
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCSG_VER="1.8.2"
OPENCSG_TAG="opencsg-1-8-2-release"
PREFIX="${ROOT_DIR}/.opt/opencsg"
TMP_DIR="$(mktemp -d)"

trap 'rm -rf "$TMP_DIR"' EXIT

if [ -f "${PREFIX}/include/opencsg.h" ] && [ -f "${PREFIX}/lib/libopencsg.so" ]; then
  echo "[OpenCSG] Already installed at ${PREFIX}"
else
  echo "[OpenCSG] Downloading OpenCSG ${OPENCSG_VER} (${OPENCSG_TAG})..."
  curl -fsSL "https://github.com/floriankirsch/OpenCSG/archive/refs/tags/${OPENCSG_TAG}.tar.gz" \
    | tar -xz -C "${TMP_DIR}" --strip-components=1

  echo "[OpenCSG] Compiling libopencsg.so directly with g++..."
  mkdir -p "${PREFIX}/include" "${PREFIX}/lib" "${TMP_DIR}/obj"

  SRCS=(
    src/area.cpp
    src/batch.cpp
    src/channelManager.cpp
    src/context.cpp
    src/frameBufferObject.cpp
    src/frameBufferObjectExt.cpp
    src/glad/src/gl.cpp
    src/occlusionQuery.cpp
    src/opencsgRender.cpp
    src/openglHelper.cpp
    src/primitive.cpp
    src/primitiveHelper.cpp
    src/renderGoldfeather.cpp
    src/renderSCS.cpp
    src/scissorMemo.cpp
    src/settings.cpp
  )

  OBJS=()
  for s in "${SRCS[@]}"; do
    o="${TMP_DIR}/obj/$(basename "${s%.cpp}").o"
    OBJS+=("$o")
    g++ -O3 -fPIC -I"${TMP_DIR}/include" -I"${TMP_DIR}/src" -I"${TMP_DIR}/src/glad/include" \
      -c "${TMP_DIR}/${s}" -o "$o" &
  done
  wait

  g++ -shared -Wl,-soname,libopencsg.so.1 "${OBJS[@]}" -lGL -o "${PREFIX}/lib/libopencsg.so.${OPENCSG_VER}"
  ln -sf "libopencsg.so.${OPENCSG_VER}" "${PREFIX}/lib/libopencsg.so.1"
  ln -sf "libopencsg.so.1" "${PREFIX}/lib/libopencsg.so"
  cp "${TMP_DIR}/include/opencsg.h" "${PREFIX}/include/opencsg.h"
  echo "[OpenCSG] Installed into ${PREFIX}"
fi

echo "[OpenCSG] Building LiTorch OpenCSG extension (make opencsg)..."
make -C "${ROOT_DIR}" opencsg
echo "[OpenCSG] Done!"
