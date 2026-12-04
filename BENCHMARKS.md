# cu-nest benchmarks

Full benchmark tables, hardware specs, limits, and CLI options for `cunest_bench`.

## Definitions and constraints

- `evals/s`: one `eval` is a single `collides()` bitboard check inside `eval_candidate()` after column free-run pruning rejects blocked x positions. In the CUDA warp-cooperative search (`warp_eval`), only the logical y checks up to the first valid placement are counted, so CPU and GPU report identical `evals` counts.
- ESICUP rotation rules: `load_esicup_json()` enforces the allowed orientation angles listed in each ESICUP JSON file (`[0]` for `shapes0`; `[0, 180]` for `albano`, `blaz1`, `dagli`, `shapes1`, `shirts`, `swim`, `trousers`; `[0, 90, 180, 270]` for `fu`, `jakobs1`, `jakobs2`, `mao`, `marques`).
- Shared-memory limits: each CUDA block keeps the sheet bitboard and column free-run array in `__shared__` memory, capped at `cudaDevAttrMaxSharedMemoryPerBlockOptin - 256` (`65,280` bytes on Tesla T4). ESICUP runs cap the strip bitboard at 40 KB (160-cell height). Sheets that exceed the device SMEM limit fall back to the CPU backend in `make_engine()`, and `cunest_bench scaling` skips CUDA for oversized sheets.
- Deterministic runs: all tables below use a single fixed seed (`--seed 42`) so CPU and CUDA trajectories match bit for bit.
- GUI vs CLI throughput: on CPU, `cunest_app` dispatches 32 decodes per `run()` call (16 chains x 2 steps x 1 epoch) to keep interactive frame times low, while timed `cunest_bench esicup --seconds` dispatches 2,048 decodes per call (32 chains x 16 steps x 4 epochs), which amortizes per-call thread spawn and synchronization overhead.

## CLI modes

- `kits`: built-in kits with and without painted defects, exact-geometry verification, CPU vs CUDA best-energy parity.
- `esicup`: all 13 ESICUP irregular strip-packing instances (`data/esicup/`), reporting strip length, raster utilization (`cells %`), true polygon utilization before (`exact %`) and after (`compact %`) exact-geometry compaction, and overlap count. `--seconds S` sets a wall-clock budget per instance; `--svg DIR` writes packed layouts.
- `scaling`: identical batch-decode workload (same layouts, same orders) across sheet sizes and part counts, reporting ms/layout, layouts/s, evals/s, speedup, and exact energy/eval parity.
- `profile`: fixed parallel-tempering workload for Nsight Systems (`nsys`) and Nsight Compute (`ncu`).

Common flags: `--backend cpu|cuda|both`, `--islands N|auto`, `--replicas`, `--block 128|256|512`, `--steps`, `--epochs`, `--threads`, `--seed`, `--csv FILE`.

Helper scripts:
- `scripts/cuda_bench.sh`: headless CUDA build, full test suite, scaling/kits/ESICUP benchmarks, and `nsys`/`ncu` capture.
- `scripts/cuda_tune.sh`: scaling sweep, occupancy-sized ESICUP runs, CPU vs CUDA parity checks, and `ncu` occupancy/warp-state reports on `pt_epoch_kernel`. Set `CUDA_ARCH=89` for L4 or `CUDA_ARCH=80` for A100.

## 1. Tesla T4 (`sm_75`, Google Colab)

Hardware: Tesla T4 (`sm_75`, 15 GB), `nvcc` 13.0.88, GCC 13.3.0, built with `CUDA_ARCH=75 scripts/cuda_tune.sh` (zero warnings). The Apple M4 comparison uses the same codebase on a 10-thread MacBook Air; Colab's paired 2-vCPU Xeon @ 2.00 GHz (`-march=native`, AVX2 + AVX-512) is included as the same-host bit-exact parity baseline. All `cunest_test` checks pass, including bit-exact CPU vs CUDA parity on batch decode (128, 256, and 512 threads/block) and multi-epoch parallel tempering state.

![Tesla T4 Parallel Tempering and Scaling Benchmarks](assets/t4_benchmarks.png)
*Left: Tesla T4 parallel-tempering throughput across all 13 ESICUP instances, sorted by tuned `layouts/s`, comparing the initial 128-chain kernel against the tuned occupancy-sized kernel (40 epochs, bit-exact CPU-parity kernel, 0 overlaps). Right: identical-batch decode speedup over the 10-thread Apple M4 before and after the warp-cooperative y-search as the sheet bitboard grows from 4 KB to 32 KB of the T4's 64 KB shared memory per SM, with tuned T4 `evals/s` noted above each bar.*

### Identical batch-decode scaling (`cunest_bench scaling --epochs 256`)

256 layouts per case with identical part orders on all backends. This table isolates the warp-cooperative y-search (`initial T4` vs `tuned T4`). GPU timings measure kernel execution via CUDA events (excluding host-device copies), while CPU timings measure wall-clock execution across worker threads. As bitboard footprint grows from 4 KB to 32 KB, SMEM residency drops and T4 speedup over M4 narrows from 7.54x (`512x224`) to 4.16x (`1024x256`).

| sheet | parts | M4 10T ms/layout | Xeon 2T ms/layout | initial T4 ms/layout | tuned T4 ms/layout | T4 evals/s | vs M4 10T | vs Xeon 2T | parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 256x128 | 24 | 0.262 | 2.456 | 0.1245 | 0.0436 | 4.13B | 6.01x | 56.29x | exact |
| 384x224 | 36 | 1.889 | 12.029 | 0.8593 | 0.4089 | 1.60B | 4.62x | 29.42x | exact |
| 512x224 | 72 | 4.921 | 29.525 | 2.0438 | 0.6530 | 2.89B | 7.54x | 45.21x | exact |
| 768x256 | 144 | 13.711 | 78.260 | 8.5028 | 2.0732 | 2.80B | 6.61x | 37.75x | exact |
| 1024x256 | 144 | 25.435 | 133.794 | 25.6471 | 6.1096 | 1.47B | 4.16x | 21.90x | exact |

### ESICUP parallel tempering (`cunest_bench esicup --islands auto --replicas 8 --epochs 40`)

Chains (`islands x replicas`) are sized automatically via `cudaOccupancyMaxActiveBlocksPerMultiprocessor` so the population runs in one wave. Unlike the `scaling` table above, `gain vs initial` here reflects all three `ncu`-driven changes combined (warp-cooperative y-search, occupancy-sized chains, and `__launch_bounds__(128, 8)`) against the initial 128-chain T4 kernel. Every part is placed with 0 overlaps on all 13 instances.

| instance | parts | chains | cells % | compact % | T4 s | layouts/s | T4 evals/s | gain vs initial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `albano` | 24 | 160 | 86.29 | 83.73 | 3.54 | 28,955 | 3.11B | 1.20x |
| `blaz1` | 28 | 200 | 79.26 | 76.73 | 4.30 | 29,840 | 1.45B | 2.02x |
| `dagli` | 30 | 280 | 85.53 | 83.29 | 3.59 | 50,041 | 3.91B | 2.93x |
| `fu` | 12 | 320 | 88.32 | 86.35 | 2.39 | 85,687 | 2.11B | 3.37x |
| `jakobs1` | 25 | 320 | 85.38 | 81.65 | 1.85 | 110,823 | 4.31B | 2.26x |
| `jakobs2` | 25 | 320 | 78.79 | 72.17 | 2.56 | 80,006 | 3.76B | 2.46x |
| `mao` | 20 | 320 | 83.50 | 79.59 | 2.83 | 72,481 | 4.11B | 2.97x |
| `marques` | 24 | 320 | 88.75 | 85.39 | 2.77 | 74,033 | 5.17B | 2.48x |
| `shapes0` | 43 | 280 | 65.91 | 62.09 | 7.05 | 25,442 | 2.23B | 2.14x |
| `shapes1` | 43 | 280 | 70.59 | 66.49 | 6.33 | 28,373 | 2.57B | 2.09x |
| `shirts` | 99 | 200 | 87.57 | 84.87 | 7.70 | 16,652 | 9.70B | 1.28x |
| `swim` | 48 | 320 | 74.45 | 65.82 | 7.80 | 26,290 | 6.03B | 1.98x |
| `trousers` | 64 | 120 | 88.49 | 84.76 | 7.64 | 10,071 | 2.71B | 1.26x |

Median throughput gain over the initial 128-chain kernel is 2.14x. Compared against the initial 128-chain T4 run, compacted utilization is equal or higher on 12 of 13 instances; `swim` drops 1.5 points (from 67.30% to 65.82%), showing that widening chain count to fill SMs without extending per-chain search depth does not always improve solution quality. In 10-epoch matched-chain CPU vs CUDA parity checks on Colab, T4 matches Xeon's best energy exactly and runs 48.73x faster on `shirts`, 43.86x on `fu`, 35.36x on `jakobs1`, and 27.61x on `albano`.

## 2. Apple M4 MacBook Air (CPU-MT, 10 threads)

### ESICUP (`cunest_bench esicup --backend cpu --seconds 30`)

Strip height 160 cells, 32 chains, kerf 0. Every part is placed with 0 overlaps on all 13 instances. Because this run uses a fixed 30s budget with 32 deeper chains while the T4 run above uses 40 epochs (1.85s to 7.80s) with 120 to 320 shallower chains, M4 beats T4 in compacted utilization on 5 instances (`albano`, `jakobs2`, `mao`, `marques`, `swim`), ties on 2 (`fu`, `jakobs1`), and loses on 6 (mean 78.02% on M4 vs 77.92% on T4).

| instance | length | cells % | exact % | compact % | layouts/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `albano` | 10219.99 | 87.85 | 84.11 | 85.18 | 3,806 |
| `blaz1` | 28.38 | 79.83 | 75.94 | 76.11 | 3,808 |
| `dagli` | 61.88 | 84.97 | 80.28 | 81.74 | 4,021 |
| `fu` | 33.00 | 88.43 | 85.73 | 86.35 | 8,066 |
| `jakobs1` | 12.00 | 85.14 | 81.65 | 81.65 | 10,340 |
| `jakobs2` | 26.25 | 79.82 | 73.16 | 73.52 | 7,753 |
| `mao` | 1818.43 | 84.14 | 78.59 | 81.06 | 7,117 |
| `marques` | 80.00 | 89.60 | 84.36 | 86.46 | 6,983 |
| `shapes0` | 65.25 | 65.41 | 60.44 | 61.14 | 2,680 |
| `shapes1` | 61.25 | 69.78 | 65.13 | 65.13 | 2,581 |
| `shirts` | 63.75 | 87.23 | 84.37 | 84.70 | 1,401 |
| `swim` | 6654.35 | 74.79 | 65.93 | 66.48 | 2,150 |
| `trousers` | 257.00 | 89.09 | 84.28 | 84.75 | 1,610 |

9 of 13 instances land between 76% and 87% compacted utilization, while `shapes0`, `shapes1`, and `swim` remain below 70%. On `swim`, curved shapes lose roughly 9 points between `cells %` and `exact %` at the 160-cell raster cap. Across the 13 instances, `cu-nest`'s ~77.9% mean trails offline continuous-geometry separation solvers like `sparrow` (~84.8% mean) by 4 to 11 points per instance, a tradeoff of constructive bottom-left-fill on a shared-memory raster grid.

### Batch-decode scaling (`cunest_bench scaling --epochs 256`, CPU-MT 10 threads)

| sheet | parts | ms/layout | layouts/s | evals/s |
| --- | ---: | ---: | ---: | ---: |
| 256x128 | 24 | 0.262 | 3,814 | 687M |
| 384x224 | 36 | 1.889 | 529 | 346M |
| 512x224 | 72 | 4.921 | 203 | 383M |
| 768x256 | 144 | 13.711 | 73 | 424M |
| 1024x256 | 144 | 25.435 | 39 | 352M |
