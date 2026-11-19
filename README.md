# cu-nest

Interactive C++20 and CUDA bitboard engine for 2D irregular polygon nesting (laser cutting, CNC sheet metal, and garment layouts).

## Architecture

- **Bit-packed 2D collision engine (`src/bitboard.cpp`)**: Rasterizes arbitrary irregular polygons across discrete rotations with kerf dilation into row-major `uint64_t` bitboards (a `384x224` sheet fits in ~10.7 KB, inside GPU L1/shared memory). Cross-word shifts (`<<`, `>>`) and popcount checks replace edge-intersection math.
- **CUDA backend (`src/cuda_solver.cu`)**: Caches the sheet bitboard in `__shared__` memory once per block, evaluates candidate `(x, y, rot)` placements in parallel across threads, and reduces minimum placement cost via warp shuffles (`__shfl_down_sync`). Automatically enabled when `nvcc` is present.
- **Multi-threaded CPU oracle (`src/cpu_solver.cpp`)**: Multi-island Bottom-Left-Fill + Simulated Annealing using `std::popcount` and `std::thread`, serving both as the macOS interactive backend and the exact CPU reference for CUDA benchmarks.
- **Live 60 FPS desktop app (`src/app.cpp`)**: SDL2 viewport with a live defect brush (paint knots or holes on the sheet and watch parts re-pack around them), kit switcher, sheet-height resize, and `.svg` export.

## Build and Run

### macOS (CPU-MT + SDL2 GUI)

```bash
cmake -B build -G Ninja
cmake --build build
./build/cunest_test
./build/cunest_bench
./build/cunest_app
```

### Windows / Linux with NVIDIA CUDA

```bash
cmake -B build -DCUNEST_ENABLE_CUDA=ON
cmake --build build --config Release
./build/cunest_test
./build/cunest_bench
./build/cunest_app
```

## Controls (`cunest_app`)

- `Left Click + Drag`: Paint defect/keep-out zone on the sheet (triggers live re-pack)
- `Right Click + Drag`: Erase defect zone
- `1` / `2` / `3`: Switch part kits (CNC brackets, crystallography tiles, dense workshop kit)
- `[` / `]`: Shrink or expand sheet height live
- `Space`: Pause or resume optimization
- `R`: Clear defects and reset
- `E`: Export current layout to `packed_output.svg`
