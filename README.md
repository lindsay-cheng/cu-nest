# cu-nest

Cutting irregular shapes out of sheet metal, plywood, acrylic, or fabric wastes material unless parts are packed tightly without overlapping. `cu-nest` is a C++20 and CUDA bitboard nesting engine with a live SDL2 desktop viewer. Drop in an `.svg` of parts (or load an ESICUP benchmark), paint red defect keep-out zones on the sheet with your mouse, watch parts re-pack live with zero overlaps, and export a verified `.svg`.

The multi-threaded CPU and CUDA backends execute the same integer-only search kernel and produce bit-identical layouts, so the GPU backend is a deterministic drop-in accelerator.

![cu-nest live nesting viewer](assets/showcase.png)
*Live `cunest_app` captures (2-second runs on Apple M4 CPU, 10 threads). Top-left: 36 CNC brackets packed around painted red defect zones with 0 overlaps. Top-right and bottom: ESICUP `shirts` (99 parts), `trousers` (64 parts), and `albano` (24 parts), with the gold line marking packed strip length.*

## Quick start

Prerequisites: C++20 compiler, CMake 3.20+, SDL2 (for the GUI), and optional CUDA 12+ (`sm_75` or newer). The compute engine has zero external dependencies; `third_party/nanosvg` is vendored for SVG parsing.

### macOS (CPU-MT + SDL2)

```bash
brew install cmake ninja sdl2
cmake -B build -G Ninja
cmake --build build
./build/cunest_test
./build/cunest_app
```

### Linux or Windows with NVIDIA CUDA

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --config Release
./build/cunest_test
./build/cunest_bench scaling
```

### Interactive controls (`cunest_app`)

- `Left / Right Click + Drag`: paint or erase red defect keep-out zones (parts re-pack live)
- `1` to `3` / `4` to `9`: switch built-in CNC kits or ESICUP benchmarks (`shirts`, `albano`, `trousers`, `swim`, `jakobs1`, `shapes0`)
- Drag and drop any `.svg` or ESICUP `.json` onto the window; `[` / `]` resizes sheet height, `C` toggles CPU/CUDA, `Space` pauses, `R` resets defects and search, `E` compacts, verifies, and exports `packed_output.svg`

CLI: `cunest_app [file.svg | file.json | esicup_name] [--size WxH] [--defects] [--cuda] [--snapshot out.bmp --seconds S]`

## How it works

1. Conservative bitboard rasterization (`src/bitboard.cpp`, `src/svg_io.cpp`): parses `.svg` paths (curves, transforms, nested holes via `nanosvg`) and ESICUP JSON datasets (`data/esicup/`). Each rotated polygon is rasterized conservatively into a row-major `uint64_t` bitboard so disjoint bitboards guarantee disjoint polygons while leaving interior holes open for smaller parts.
2. Bit-exact CPU/GPU decoder (`include/cunest/kernel.hpp`, `src/engine_cpu.cpp`): one set of `__host__ __device__` functions decodes candidate part orders and rotations via bottom-left-fill inside a parallel-tempering search. It uses cross-word shift collision (`__popcll` / `std::popcount`), a per-column free-run filter that rejects blocked x positions before scanning y, checkpointed incremental decoding (resuming from double-buffered sheet snapshots every `ceil(n/12)` parts), and integer-only Metropolis and replica-exchange tests with fixed-point inverse temperatures plus a `-ln(u)` lookup table. Because no floating point enters the acceptance path, CPU (`std::thread` + `std::barrier`) and GPU agree bit for bit.
3. Exact-geometry verification and compaction (`src/geometry.cpp`): an independent polygon overlap oracle checks proper edge crossings, strict containment, and interior samples, then slides parts left and down in exact geometry until contact to recover raster slack.

## CUDA kernel design and profiling (`src/engine_cuda.cu`)

Each thread block owns one parallel-tempering chain, keeping the sheet bitboard and column free-run array in `__shared__` memory across an entire epoch (`pt_epoch_kernel` followed by `pt_swap_kernel` on one stream, with one host synchronization per `run()`). Because the sheet bitboard must fit in `__shared__` memory (capped at `65,280` bytes on a Tesla T4), oversized sheets automatically fall back to the CPU backend.

Four Nsight Compute (`ncu`) findings on a Tesla T4 (`sm_75`) shaped the final kernel:

- Occupancy-sized single-wave launches: at a fixed 128 chains, `pt_epoch_kernel` filled 0.64 waves across the T4's 40 SMs. Sizing chain counts from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (`--islands auto`) lifted achieved occupancy on `shirts` from 38.5% to 59.3% and IPC from 1.08 to 1.57.
- Two-phase warp-cooperative y-search: early-fitting lanes idled while one lane scanned a long column, leaving 11.6 of 32 threads active per warp. Testing 32 rows per step with `__ballot_sync` and `__shfl_sync` raised active threads per warp to 16.5 on `jakobs1` and 18.5 on `shirts`, driving 2.1x to 4.2x batch-decode speedups.
- 64-register launch-bounds cap: adding warp cooperation pushed register usage from 64 to 80 per thread, dropping residency from 8 to 6 blocks/SM on small sheets. `__launch_bounds__(128, 8)` returns it to 64 registers with 0 local memory spills, running `jakobs1` at 320 chains with 89.8% achieved occupancy and 1.79 IPC.
- Block-size tradeoff: sweeping 128, 256, and 512 threads/block showed 256 and 512 help batch decode on the largest sheets (up to 16%) but reduce resident tempering chains, so 128 remains the default (`--block` overrides it).

## Performance summary

Representative results across ESICUP strip-packing benchmarks (160-cell height, 0 overlaps verified in both bitboard and exact geometry, deterministic `--seed 42`). Each instance enforces the rotation angles specified in its ESICUP JSON file (0 deg only, 0/180 deg, or 90 deg steps). One `eval` is a single `collides()` bitboard check inside the bottom-left-fill scan after column free-run pruning; CPU and GPU count them identically.

Apple M4 ran 10 CPU threads for 30s (32 chains); Tesla T4 (`sm_75`) ran 40 epochs (1.85s to 7.80s) at occupancy-sized chain counts (120 to 320 chains). Because those runs use different budgets and chain widths, the throughput columns measure hardware speed while the utilization columns reflect each configuration's search budget.

| instance | parts | M4 compact % | T4 compact % | M4 10T layouts/s | T4 layouts/s | T4 evals/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fu` | 12 | 86.35 | 86.35 | 8,066 | 85,687 | 2.11B |
| `marques` | 24 | 86.46 | 85.39 | 6,983 | 74,033 | 5.17B |
| `shirts` | 99 | 84.70 | 84.87 | 1,401 | 16,652 | 9.70B |
| `trousers` | 64 | 84.75 | 84.76 | 1,610 | 10,071 | 2.71B |
| `albano` | 24 | 85.18 | 83.73 | 3,806 | 28,955 | 3.11B |
| `jakobs1` | 25 | 81.65 | 81.65 | 10,340 | 110,823 | 4.31B |
| `swim` | 48 | 66.48 | 65.82 | 2,150 | 26,290 | 6.03B |

On identical batch-decode workloads (`256x128` to `1024x256`), the Tesla T4 runs 4.2x to 7.5x faster than the 10-thread Apple M4 (up to 4.13B evals/s). Against Colab's paired 2-vCPU Xeon (used as a same-host bit-exact parity baseline), T4 runs 21.9x to 56.3x faster.

Across all 13 ESICUP benchmarks, mean compacted utilization is 77.92% on T4 (median 81.65%) and 78.02% on M4. Offline continuous-geometry separation solvers such as `sparrow` average roughly 84.8% on the same suite; constructive bottom-left-fill on a 160-cell raster grid trades roughly 5 to 7 points of packing density for live defect repacking and bit-exact CPU/GPU determinism.

See [BENCHMARKS.md](BENCHMARKS.md) for all 13 ESICUP tables, sheet-scaling sweeps, the T4 benchmark plots, and `cunest_bench` / `scripts/cuda_tune.sh` usage.

## Testing

`./build/cunest_test` checks bitboard collision and bottom-left-fill decoding against a naive `uint8_t` pixel oracle, conservative rasterizer coverage (including holes), checkpoint-resume equivalence, thread-count determinism, zero overlaps in exact geometry before and after compaction across all kits, defect scenarios, and ESICUP datasets, SVG round-trips, and bit-exact CPU vs CUDA parity when a GPU is present.
