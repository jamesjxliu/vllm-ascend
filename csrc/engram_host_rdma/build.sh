#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build against a separate CPU-only MemFabric tree. Supply an RDMA-enabled
# libhcom.so at runtime. Do not substitute the NPU wheel's SMEM/HYBM DSOs.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: bash build.sh MEMFABRIC_CPU_BUILD OUTPUT_DIRECTORY" >&2
    exit 2
fi
build=$(realpath "$1")
cache="$build/CMakeCache.txt"
grep -qx 'XPU_TYPE:STRING=NONE' "$cache" || { echo 'Expected -DXPU_TYPE=NONE' >&2; exit 1; }
src=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$cache")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
out=$(realpath "$2")
cmake --build "$build" --target smem_static hybmm_static -j "${JOBS:-4}"
# Hide symbols from other MemFabric versions loaded by vLLM.
tmp=$(mktemp "$out/.engram-host.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"${CXX:-g++}" -shared -fPIC -std=c++17 -O2 -Wall -Wextra -pthread \
    -I "$src/src/smem/include/host" "$here/native.cpp" \
    -Wl,-z,defs,--exclude-libs,ALL,--start-group \
    "$build/src/smem/csrc/libmf_smem.a" "$build/src/hybm/csrc/libmf_hybm_core.a" \
    "$build/src/acc_links/csrc/libacc_tcp_net.a" -Wl,--end-group -ldl -lrt -o "$tmp"
chmod 755 "$tmp"
mv -f -- "$tmp" "$out/libengram_host_rdma.so"
