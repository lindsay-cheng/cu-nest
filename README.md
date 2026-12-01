# cu-nest

Interactive C++20 and CUDA bitboard engine for 2D irregular polygon nesting (laser cutting, CNC sheet metal, garment layouts).

Parts are rasterized into conservative `uint64_t` bitboards, placed by a bottom left fill decoder, and the placement order and rotations are searched by multi island parallel tempering. The CPU and CUDA backends run the same algorithm on the same data and produce bit identical results, so the CUDA path is a drop in accelerator rather than an approximation.

## Architecture

- **Conservative rasterizer (`src/bitboard.cpp`)**: a cell is set when its open interior touches the polygon interior (edge band clipping plus center scanline, even odd over all rings so holes stay empty and small parts can nest inside them). Disjoint bitboards therefore imply disjoint true polygons. Optional kerf dilation, arbitrary or dataset defined rotations, duplicate rotations removed.
- **Shared decoder kernel (`include/cunest/kernel.hpp`)**: one set of `__host__ __device__` functions for collision (cross word shifts with `__popcll` / `std::popcount`), the placement key, a per column longest free run filter that rejects packed x positions in O(w) before any y scan, chunked lower bound pruning, move generation, and integer only Metropolis and replica exchange tests (fixed point inverse temperatures plus a `-ln(u)` table, no floating point in the accept path). Every decision is integer and order independent, which is what makes CPU and GPU agree bit for bit.
- **Checkpointed incremental decoding**: each chain keeps double buffered sheet snapshots every `ceil(n/12)` parts. A move at position `k` resumes from the last checkpoint before `k`; accepted moves flip ownership bits instead of copying.
- **CUDA engine (`src/engine_cuda.cu`)**: one thread block per tempering chain. The sheet bitboard and column run array live in `__shared__` memory for the whole rollout, 128 threads evaluate candidate `(rotation, x)` columns in parallel, `__shfl_xor_sync` warp reductions pick the minimum key, and the block stamps parts cooperatively. An epoch is one `pt_epoch_kernel` launch (all SA steps, no host involvement) followed by `pt_swap_kernel` for replica exchange. Epochs are queued back to back on one stream; the host synchronizes once per `run()` call. `decode_batch_kernel` decodes arbitrary batches of layouts for benchmarking and parity checks. NVTX ranges are emitted when the NVTX headers are present.
- **CPU engine (`src/engine_cpu.cpp`)**: the same chains spread over `std::thread` workers with a `std::barrier` whose completion step runs the replica swaps. Results do not depend on thread count.
- **Exact geometry (`src/geometry.cpp`)**: an independent polygon overlap oracle (proper edge crossings, strict containment, dense interior sampling) and a compaction pass that slides parts left and down in true geometry until contact, recovering raster slack.
- **Loaders (`src/svg_io.cpp`, `src/esicup_io.cpp`)**: real SVG through single header `nanosvg` (paths, cubic and arc curves, transforms, circles, ellipses, nested holes by containment) and ESICUP strip packing instances in JSON (bundled in `data/esicup`).
- **Live app (`src/app.cpp`)**: SDL2 drafting table with live defect painting and warm start repacking, built in kits and ESICUP sets, drag and drop, CPU and CUDA toggle with a side by side rate readout, and verified SVG export.

## Build and run

### macOS (CPU-MT + SDL2)

```bash
cmake -B build -G Ninja
cmake --build build
./build/cunest_test
./build/cunest_bench
./build/cunest_app
```

### Linux or Windows with CUDA 12+ (`sm_75` and newer)

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --config Release
./build/cunest_test
./build/cunest_bench scaling
```

On Colab or any CUDA box, `scripts/cuda_bench.sh` builds headless, runs the test suite (including CPU vs CUDA parity), the scaling, kit and ESICUP benchmarks, and captures `nsys` and `ncu` reports when those tools exist. Set `CUDA_ARCH=89` for an L4 or `CUDA_ARCH=80` for an A100.

## Benchmarks

`cunest_bench` modes:

- `kits`: built in kits with and without defects, exact geometry verification, CPU vs CUDA best energy parity.
- `esicup`: ESICUP instances, reports strip length, raster utilization, exact utilization before and after compaction, and overlap count. `--seconds S` gives a wall clock budget per instance, `--svg DIR` writes layouts.
- `scaling`: identical batch decode workload (same layouts, same orders) across sheet sizes and part counts, reporting ms per layout, layouts/s, evals/s, CUDA speedup, and whether energies and eval counts match exactly.
- `profile`: one fixed tempering workload for `nsys` / `ncu`.

All modes accept `--backend cpu|cuda|both`, `--islands`, `--replicas`, `--steps`, `--epochs`, `--threads`, `--seed`, `--csv FILE`.

### Measured results (Apple M4 MacBook Air, CPU-MT, 10 threads)

ESICUP, `cunest_bench esicup --backend cpu --seconds 30` (strip height 160 cells, 32 chains, kerf 0). `cells` is raster utilization, `exact` is true polygon area over true strip length, `compact` is after exact geometry compaction. Every part placed and 0 overlaps on all 13 instances, checked by both the bitboard and the exact polygon oracle.

| instance | length | cells % | exact % | compact % | layouts/s |
|---|---|---|---|---|---|
| albano | 10219.99 | 87.85 | 84.11 | 85.18 | 3806 |
| blaz1 | 28.38 | 79.83 | 75.94 | 76.11 | 3808 |
| dagli | 61.88 | 84.97 | 80.28 | 81.74 | 4021 |
| fu | 33.00 | 88.43 | 85.73 | 86.35 | 8066 |
| jakobs1 | 12.00 | 85.14 | 81.65 | 81.65 | 10340 |
| jakobs2 | 26.25 | 79.82 | 73.16 | 73.52 | 7753 |
| mao | 1818.43 | 84.14 | 78.59 | 81.06 | 7117 |
| marques | 80.00 | 89.60 | 84.36 | 86.46 | 6983 |
| shapes0 | 65.25 | 65.41 | 60.44 | 61.14 | 2680 |
| shapes1 | 61.25 | 69.78 | 65.13 | 65.13 | 2581 |
| shirts | 63.75 | 87.23 | 84.37 | 84.70 | 1401 |
| swim | 6654.35 | 74.79 | 65.93 | 66.48 | 2150 |
| trousers | 257.00 | 89.09 | 84.28 | 84.75 | 1610 |

Nine of thirteen instances land between 76% and 87% exact utilization. shapes0, shapes1 and swim stay below 70%; the best published results for those are roughly 69%, 74% and 75%, so they are hard instances even for state of the art geometric solvers, and swim also suffers most from the 160 cell raster (its curved parts lose about 9 points between `cells` and `exact`). Raising `--res` narrows that gap at the cost of throughput.

The built in kits use a 1 cell kerf, so their exact utilization (56% to 64% after compaction) deliberately includes cutting clearance; raster utilization is 70% to 76%.

Batch decode throughput on the same machine (`cunest_bench scaling --epochs 256`, CPU-MT 10 threads):

| sheet | parts | ms / layout | layouts/s | evals/s |
|---|---|---|---|---|
| 256x128 | 24 | 0.262 | 3814 | 687M |
| 384x224 | 36 | 1.889 | 529 | 346M |
| 512x224 | 72 | 4.921 | 203 | 383M |
| 768x256 | 144 | 13.711 | 73 | 424M |
| 1024x256 | 144 | 25.435 | 39 | 352M |

### Measured results (Tesla T4, Colab)

Tesla T4 (`sm_75`, 15 GB), driver 580.82.07, nvcc 13.0.88 with GCC 13.3.0, built by `CUDA_ARCH=75 scripts/cuda_bench.sh` with no compiler warnings. The CPU reference is the same build's CPU-MT engine (`-march=native`, AVX2 and AVX-512) on the 2 vCPU Xeon @ 2.00GHz that Colab pairs with the T4, so the speedups below are against that host, not against a desktop CPU. `cunest_test` passed all 15,989,958 checks on this machine, including bit exact CUDA vs CPU parity of batch decode and of the full parallel tempering state, and every benchmark case below reports exact parity.

Identical batch decode workload (`cunest_bench scaling`, 1024 layouts per case, same orders on both backends):

| sheet | parts | CPU ms / layout | T4 ms / layout | T4 evals/s | speedup | parity |
|---|---|---|---|---|---|---|
| 256x128 | 24 | 2.606 | 0.194 | 925M | 13.45x | exact |
| 384x224 | 36 | 11.912 | 0.591 | 1078M | 20.17x | exact |
| 512x224 | 72 | 31.673 | 1.566 | 1188M | 20.22x | exact |
| 768x256 | 144 | 83.686 | 7.397 | 806M | 11.31x | exact |
| 1024x256 | 144 | 144.144 | 23.569 | 383M | 6.12x | exact |

Throughput falls off on the two largest sheets, where the sheet bitboard alone takes 24 KB and 32 KB of the T4's 64 KB of shared memory per SM, which limits how many chains each SM keeps resident.

Full parallel tempering (`cunest_bench esicup`, 16 islands x 8 replicas x 40 epochs). Both backends finish with the same best energy, the same layout and 0 overlaps on all 13 instances:

| instance | parts | cells % | compact % | CPU s | T4 s | T4 evals/s | speedup |
|---|---|---|---|---|---|---|---|
| albano | 24 | 86.29 | 83.73 | 99.14 | 3.55 | 2.49B | 27.90x |
| blaz1 | 28 | 79.03 | 76.70 | 86.04 | 5.74 | 0.69B | 14.98x |
| dagli | 30 | 84.59 | 82.68 | 87.48 | 4.98 | 1.28B | 17.56x |
| fu | 12 | 88.32 | 86.35 | 49.12 | 3.38 | 0.60B | 14.52x |
| jakobs1 | 25 | 85.34 | 81.65 | 37.49 | 1.90 | 1.68B | 19.73x |
| jakobs2 | 25 | 78.79 | 72.17 | 53.53 | 2.71 | 1.43B | 19.79x |
| mao | 20 | 83.50 | 79.59 | 58.18 | 3.55 | 1.30B | 16.37x |
| marques | 24 | 88.75 | 85.39 | 51.06 | 2.93 | 1.94B | 17.43x |
| shapes0 | 43 | 65.16 | 60.45 | 139.83 | 7.11 | 1.01B | 19.66x |
| shapes1 | 43 | 69.78 | 65.13 | 130.42 | 6.26 | 1.19B | 20.82x |
| shirts | 99 | 87.57 | 84.87 | 296.73 | 6.71 | 7.22B | 44.25x |
| swim | 48 | 74.08 | 67.30 | 206.22 | 6.44 | 2.96B | 32.04x |
| trousers | 64 | 88.49 | 84.76 | 226.90 | 10.61 | 2.08B | 21.38x |

Built in kits (`cunest_bench kits`, 16 islands x 8 replicas x 16 epochs, with and without defects): 12.0x to 13.8x, 597M to 736M evals/s on the T4, identical best energies and 0 overlaps on every case.

`scripts/cuda_bench.sh` also captures an Nsight Systems trace of a 128 chain tempering run on shirts (8 epochs x 8 steps, 764.7 ms, 6.03B evals) and an Nsight Compute report on `pt_epoch_kernel`. Before running on hardware, the kernels were also checked with clang's NVPTX backend and under a host SIMT emulator against the same test suite.

## Testing

`cunest_test` checks:

- bitboard collision and overlap counts against a naive `uint8_t` pixel oracle (host and shared kernel paths)
- rasterizer coverage: every interior sample is covered, every set cell touches the polygon, holes stay empty
- the pruned, filtered, chunked bitboard decoder against a naive `uint8_t` bottom left fill oracle, placement for placement
- checkpoint resume against full decoding over random move sequences
- CPU engine state identical across thread counts and split `run()` calls
- zero overlaps (bitboard and exact geometry, before and after compaction) on every kit and random defect scenario and on all 13 ESICUP instances
- SVG curves, transforms, holes and export round trip
- when a CUDA device is present: batch decode energies, placements and eval counts, and the full parallel tempering state after several epochs, bit exact against the CPU engine

## Controls (`cunest_app`)

- `Left Click + Drag`: paint defect or keep out zone (parts repack around it live)
- `Right Click + Drag`: erase defect zone
- `1` / `2` / `3`: built in kits (CNC brackets, crystallography tiles, dense workshop)
- `4` to `9`: ESICUP shirts, albano, trousers, swim, jakobs1, shapes0
- Drop a `.svg` or ESICUP `.json` onto the window to load it
- `[` / `]`: shrink or grow sheet height
- `C`: toggle CPU-MT and CUDA backends
- `Space`: pause or resume
- `R`: clear defects
- `E`: compact, verify, and export to `packed_output.svg`

Command line: `cunest_app [file.svg | file.json | esicup_name] [--size WxH] [--defects] [--cuda] [--snapshot out.bmp --seconds S]`.

## Dependencies

Compute engine: C++20 standard library and CUDA runtime only. `third_party/nanosvg` (zlib license) for SVG parsing. SDL2 for the desktop app.
