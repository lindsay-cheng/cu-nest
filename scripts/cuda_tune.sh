#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ROOT}/build-cuda"
ARCH="${CUDA_ARCH:-75}"
OUT="${ROOT}/bench_out/tune"
BENCH="${BUILD}/cunest_bench"
cmake -S "${ROOT}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release -DCUNEST_BUILD_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES="${ARCH}"
cmake --build "${BUILD}" -j
mkdir -p "${OUT}"
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv
"${BUILD}/cunest_test"
echo "=== scaling, default block ==="
"${BENCH}" scaling --epochs 256 --csv "${OUT}/scaling.csv"
echo "=== esicup gpu, auto chains ==="
"${BENCH}" esicup --backend cuda --islands auto --replicas 8 --epochs 40 --csv "${OUT}/esicup_auto.csv"
echo "=== esicup parity at auto chains ==="
"${BENCH}" esicup --backend both --islands auto --replicas 8 --epochs 10 --instances fu,jakobs1,albano,shirts
if command -v ncu >/dev/null 2>&1; then
  for INST in jakobs1 shirts; do
    echo "=== ncu pt_epoch_kernel, auto chains, ${INST} ==="
    ncu --kernel-name regex:pt_epoch_kernel --launch-count 1 \
      --section LaunchStats --section Occupancy --section SchedulerStats --section WarpStateStats \
      --section SourceCounters --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
      -o "${OUT}/pt_epoch_${INST}" -f "${BENCH}" profile --instances "${INST}" --islands auto --replicas 8 --epochs 2
    ncu --import "${OUT}/pt_epoch_${INST}.ncu-rep" --page details --print-units base
  done
fi
echo "CUNEST_TUNE_DONE"
