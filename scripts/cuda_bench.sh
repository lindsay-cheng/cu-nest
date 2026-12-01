#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ROOT}/build-cuda"
ARCH="${CUDA_ARCH:-75}"
cmake -S "${ROOT}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release -DCUNEST_BUILD_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES="${ARCH}"
cmake --build "${BUILD}" -j
mkdir -p "${ROOT}/bench_out"
"${BUILD}/cunest_test"
"${BUILD}/cunest_bench" scaling --epochs 1024 --csv "${ROOT}/bench_out/scaling.csv"
"${BUILD}/cunest_bench" kits --islands 16 --replicas 8 --epochs 16 --csv "${ROOT}/bench_out/kits.csv"
"${BUILD}/cunest_bench" esicup --islands 16 --replicas 8 --epochs 40 --csv "${ROOT}/bench_out/esicup.csv" --svg "${ROOT}/bench_out"
if command -v nsys >/dev/null 2>&1; then
  nsys profile -o "${ROOT}/bench_out/pt_shirts" --force-overwrite true "${BUILD}/cunest_bench" profile --instances shirts --islands 16 --replicas 8 --epochs 8
fi
if command -v ncu >/dev/null 2>&1; then
  ncu --kernel-name regex:pt_epoch_kernel --launch-count 1 --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis \
    -o "${ROOT}/bench_out/pt_epoch" -f "${BUILD}/cunest_bench" profile --instances shirts --islands 16 --replicas 8 --epochs 2
fi
