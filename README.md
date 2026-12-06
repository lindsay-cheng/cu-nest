# cu-nest

![](assets/demo.gif)

![](assets/demo_brackets.gif)

Cutting irregular parts out of sheet metal, plywood, acrylic, or fabric wastes material unless the pieces are packed tightly without overlapping. When a sheet also has scratches, knots, or damaged areas, an operator has to route parts around those flaws on the fly. `cu-nest` is a C++20 and CUDA polygon nesting engine with a live SDL2 desktop viewer built for that loop: drop in an `.svg` of parts or load an [ESICUP](https://www.euro-online.org/websites/esicup/) nesting benchmark, paint red defect keep-out zones on the sheet with your mouse, watch parts re-pack live with zero overlaps, and export a verified `.svg`.

Both the multi-threaded CPU and CUDA backends execute the same integer-only search kernel and produce bit-identical layouts when given the same configuration, so any CUDA race, warp-reduction bug, or register-spill miscompile fails the test suite immediately. Across all 13 standard ESICUP strip-packing benchmarks, a Tesla T4 reaches 81.65% median utilization (77.92% mean, 0 overlaps) in 1.85 to 7.80 seconds, matching a 30-second 10-thread Apple M4 CPU run in a fraction of the time while reaching 9.70 billion collision checks per second and running 4.2x to 7.5x faster than the M4 on identical batch decodes.

![cu-nest live nesting viewer](assets/showcase.png)
*Live `cunest_app` captures (2-second runs on Apple M4 CPU, 10 threads). Top-left: 36 CNC brackets packed around painted red defect zones with 0 overlaps. Top-right and bottom: ESICUP `shirts` (99 parts), `trousers` (64 parts), and `albano` (24 parts), with the gold line marking packed strip length.*

## How it works

### Conservative bitboard rasterization

`src/svg_io.cpp` and `src/bitboard.cpp` parse `.svg` paths (curves, transforms, and nested holes through vendored `nanosvg`) as well as ESICUP JSON datasets in `data/esicup/`. Each allowed rotation of a polygon is rasterized conservatively into a row-major `uint64_t` bitboard so that disjoint bitboards guarantee disjoint polygons, while interior holes remain open for smaller parts to nest inside.

### Shared CPU and GPU bitboard search

A single set of `__host__ __device__` functions in `include/cunest/kernel.hpp` evaluates candidate part orderings and rotations using bottom-left-fill inside a parallel-tempering search. Each candidate placement tests for collisions with cross-word 64-bit shifts and early-exit bitwise AND checks. Before scanning rows in `y`, a per-column free-run filter rejects blocked `x` positions immediately. To avoid re-decoding an entire layout after a small swap, the engine keeps double-buffered sheet snapshots every `ceil(n/12)` parts and resumes from the nearest checkpoint before the mutated index. Metropolis and replica-exchange acceptance tests use integer-only fixed-point inverse temperatures and a `-ln(u)` lookup table, keeping floating point out of the search trajectory so CPU (`std::thread` and `std::barrier`) and GPU agree bit for bit.

### Exact-geometry verification and compaction

After the bitboard search finishes, `src/geometry.cpp` checks the layout in exact polygon geometry for edge crossings, strict containment, and defect hits, then slides parts left and down until physical contact to recover raster slack.

## CUDA kernel design and profiling

In `src/engine_cuda.cu`, each CUDA thread block owns one parallel-tempering chain and keeps its sheet bitboard and column free-run array inside `__shared__` memory across an entire epoch (`pt_epoch_kernel` followed by `pt_swap_kernel` on one stream, with one host synchronization per `run()`). Because the sheet must fit in `__shared__` memory (capped at `65,280` bytes on a Tesla T4), oversized sheets fall back to the CPU backend in `make_engine()`.

Four Nsight Compute (`ncu`) findings on a Tesla T4 (`sm_75`) lifted achieved occupancy from 38.5% to 89.8% and sped up batch decode by 2.1x to 4.2x:

At a fixed 128 chains, `pt_epoch_kernel` filled only 0.64 waves across the T4's 40 SMs. Sizing chain counts from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (`cunest_bench --islands auto`) lifted achieved occupancy on `shirts` from 38.5% to 59.3% and IPC from 1.08 to 1.57.

Early-fitting lanes sat idle while one lane scanned a long column, leaving 11.6 of 32 threads active per warp. Switching to a two-phase warp-cooperative y-search that tests 32 rows per step with `__ballot_sync` and `__shfl_sync` raised active threads per warp to 16.5 on `jakobs1` and 18.5 on `shirts`, driving the 2.1x to 4.2x batch-decode speedup.

Adding warp cooperation pushed register usage from 64 to 80 per thread and dropped residency from 8 to 6 blocks per SM on small sheets. Adding `__launch_bounds__(128, 8)` brought register usage back to 64 with 0 local memory spills, running `jakobs1` at 320 chains with 89.8% achieved occupancy and 1.79 IPC.

Sweeping 128, 256, and 512 threads per block showed that 256 and 512 help batch decode on the largest sheets by up to 16% while reducing resident tempering chains, so 128 stays the default (`cunest_bench --block` overrides it).

## Performance summary

Representative results across ESICUP strip-packing benchmarks (160-cell height, 0 overlaps verified in both bitboard and exact geometry, deterministic `--seed 42`). Each instance enforces the rotation angles specified in its ESICUP JSON file (0 deg only, 0/180 deg, or 90 deg steps). One `eval` is a single `collides()` bitboard check inside the bottom-left-fill scan after column free-run pruning; CPU and GPU count them identically.

Apple M4 ran 10 CPU threads for 30 seconds (32 chains); Tesla T4 (`sm_75`) ran 40 epochs (1.85s to 7.80s) at occupancy-sized chain counts (120 to 320 chains). `util %` is compacted true polygon area divided by packed strip area.

| instance | parts | M4 util % (30s) | T4 util % (1.9s to 7.8s) | M4 10T layouts/s | T4 layouts/s | T4 evals/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fu` | 12 | 86.35 | 86.35 | 8,066 | 85,687 | 2.11B |
| `marques` | 24 | 86.46 | 85.39 | 6,983 | 74,033 | 5.17B |
| `shirts` | 99 | 84.70 | 84.87 | 1,401 | 16,652 | 9.70B |
| `trousers` | 64 | 84.75 | 84.76 | 1,610 | 10,071 | 2.71B |
| `albano` | 24 | 85.18 | 83.73 | 3,806 | 28,955 | 3.11B |
| `jakobs1` | 25 | 81.65 | 81.65 | 10,340 | 110,823 | 4.31B |
| `swim` | 48 | 66.48 | 65.82 | 2,150 | 26,290 | 6.03B |

On identical batch-decode workloads (`256x128` to `1024x256`), the Tesla T4 runs 4.2x to 7.5x faster than the 10-thread Apple M4 (up to 4.13B evals/s) and 21.9x to 56.3x faster than Colab's paired 2-vCPU Xeon parity host.

## Tradeoffs and limits

Across all 13 ESICUP benchmarks, mean compacted utilization is 77.92% on T4 (median 81.65%) and 78.02% on M4. Offline continuous-geometry separation solvers such as [sparrow](https://github.com/JeroenGar/sparrow) average roughly 84.8% on the same suite. Constructive bottom-left-fill on a 160-cell raster grid trades 5 to 7 points of packing density for live defect repacking and fast bitboard collision checks.

Keeping the entire sheet in 64 KB of shared memory also sets a resolution ceiling. At 160 cells high, curved parts like `swim` lose about 9 points between raster utilization and exact polygon utilization, and scaling to high-resolution industrial sheets (such as 2048x1024) exceeds T4 shared memory and falls back to the CPU backend.

See [BENCHMARKS.md](BENCHMARKS.md) for all 13 ESICUP tables, sheet-scaling sweeps, the T4 benchmark plots, and `cunest_bench` / `scripts/cuda_tune.sh` usage.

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

- `Left / Right Click + Drag`: paint or erase red defect keep-out zones while parts re-pack live.
- `1` to `3` and `4` to `9`: switch built-in CNC kits or ESICUP benchmarks (`shirts`, `albano`, `trousers`, `swim`, `jakobs1`, `shapes0`).
- Drag and drop any `.svg` or ESICUP `.json` onto the window, and use `[` / `]` to resize sheet height.
- `C` toggles CPU/CUDA, `Space` pauses, `R` clears painted defects, and `E` compacts, verifies, and exports `packed_output.svg`.
- Live stats (utilization, placed parts, strip length, overlaps, layouts/s, evals/s, backend) print to the terminal on a single updating line, and status events such as exports print on their own lines.

CLI: `cunest_app [file.svg | file.json | esicup_name] [--size WxH] [--defects] [--cuda] [--snapshot out.bmp --seconds S]`

## Testing

`./build/cunest_test` verifies bitboard collision and bottom-left-fill decoding against a naive `uint8_t` pixel verifier, conservative rasterizer coverage including holes, checkpoint-resume equivalence, thread-count determinism, zero overlaps in exact geometry before and after compaction across all kits and ESICUP datasets, SVG round-trips, and bit-exact CPU vs CUDA parity when a GPU is present.
