#include "cunest/solver.hpp"
#include "cunest/bitboard.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace cunest {

namespace {

struct DeviceVariantMeta {
    int width;
    int height;
    int words_per_row;
    int word_offset;
};

__device__ __forceinline__ bool collides_smem_device(
    const uint64_t* __restrict__ s_sheet,
    int sheet_w,
    int sheet_h,
    int sheet_wpr,
    const uint64_t* __restrict__ part_words,
    int pw,
    int ph,
    int part_wpr,
    int ox,
    int oy) {
    if (ox < 0 || oy < 0 || ox + pw > sheet_w || oy + ph > sheet_h) {
        return true;
    }
    const int word_off = ox >> 6;
    const int bit_shift = ox & 63;
    const int inv_shift = 64 - bit_shift;

    if (bit_shift == 0) {
        for (int y = 0; y < ph; ++y) {
            const uint64_t* srow = s_sheet + (oy + y) * sheet_wpr + word_off;
            const uint64_t* prow = part_words + y * part_wpr;
            for (int w = 0; w < part_wpr; ++w) {
                if (srow[w] & prow[w]) {
                    return true;
                }
            }
        }
        return false;
    }

    for (int y = 0; y < ph; ++y) {
        const uint64_t* srow = s_sheet + (oy + y) * sheet_wpr + word_off;
        const uint64_t* prow = part_words + y * part_wpr;
        for (int w = 0; w < part_wpr; ++w) {
            const uint64_t v = prow[w];
            if (v == 0ULL) {
                continue;
            }
            if (srow[w] & (v << bit_shift)) {
                return true;
            }
            if (word_off + w + 1 < sheet_wpr) {
                if (srow[w + 1] & (v >> inv_shift)) {
                    return true;
                }
            }
        }
    }
    return false;
}

__global__ void find_best_placement_kernel(
    const uint64_t* __restrict__ d_sheet,
    int sheet_w,
    int sheet_h,
    int sheet_wpr,
    const uint64_t* __restrict__ d_all_part_words,
    const DeviceVariantMeta* __restrict__ d_meta,
    int num_variants,
    int cur_max_x,
    int x_step,
    int y_step,
    uint64_t* __restrict__ d_best_packed) {
    extern __shared__ uint64_t s_sheet[];
    const int sheet_words = sheet_wpr * sheet_h;
    for (int i = threadIdx.x; i < sheet_words; i += blockDim.x) {
        s_sheet[i] = d_sheet[i];
    }
    __syncthreads();

    const int rot = blockIdx.x;
    if (rot >= num_variants) {
        return;
    }
    const DeviceVariantMeta m = d_meta[rot];
    const uint64_t* pwords = d_all_part_words + m.word_offset;

    const int nx = (sheet_w >= m.width) ? ((sheet_w - m.width) / x_step + 1) : 0;
    const int ny = (sheet_h >= m.height) ? ((sheet_h - m.height) / y_step + 1) : 0;
    const int total = nx * ny;

    uint64_t local_best = 0xFFFFFFFFFFFFFFFFULL;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int ix = idx / ny;
        const int iy = idx % ny;
        const int x = ix * x_step;
        const int y = iy * y_step;
        if (!collides_smem_device(s_sheet, sheet_w, sheet_h, sheet_wpr, pwords, m.width, m.height, m.words_per_row, x, y)) {
            const int right = x + m.width;
            const uint32_t cost = static_cast<uint32_t>(max(cur_max_x, right) * 1024 + right * 8 + y);
            const uint32_t payload = (static_cast<uint32_t>(rot & 0x3F) << 24) |
                                     (static_cast<uint32_t>(x & 0xFFF) << 12) |
                                     static_cast<uint32_t>(y & 0xFFF);
            const uint64_t packed = (static_cast<uint64_t>(cost) << 32) | payload;
            if (packed < local_best) {
                local_best = packed;
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t other = __shfl_down_sync(0xFFFFFFFFU, local_best, offset);
        if (other < local_best) {
            local_best = other;
        }
    }

    if ((threadIdx.x & 31) == 0 && local_best != 0xFFFFFFFFFFFFFFFFULL) {
        atomicMin(reinterpret_cast<unsigned long long*>(d_best_packed),
                  static_cast<unsigned long long>(local_best));
    }
}

}

bool cuda_backend_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

NestResult solve_nesting_cuda(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    if (!cuda_backend_available()) {
        return solve_nesting_cpu(parts, defects, cfg);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int sheet_w = cfg.sheet_width;
    const int sheet_h = cfg.sheet_height;
    const int sheet_wpr = (sheet_w + 63) / 64;
    const size_t sheet_bytes = static_cast<size_t>(sheet_wpr) * sheet_h * sizeof(uint64_t);

    std::vector<uint64_t> flat_part_words;
    std::vector<std::vector<DeviceVariantMeta>> part_metas(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
        for (const auto& v : parts[i].variants) {
            DeviceVariantMeta m;
            m.width = v.width;
            m.height = v.height;
            m.words_per_row = v.mask.words_per_row;
            m.word_offset = static_cast<int>(flat_part_words.size());
            flat_part_words.insert(flat_part_words.end(), v.mask.words.begin(), v.mask.words.end());
            part_metas[i].push_back(m);
        }
    }

    uint64_t* d_sheet = nullptr;
    uint64_t* d_part_words = nullptr;
    DeviceVariantMeta* d_meta = nullptr;
    uint64_t* d_best = nullptr;

    cudaMalloc(&d_sheet, sheet_bytes);
    cudaMalloc(&d_part_words, flat_part_words.size() * sizeof(uint64_t));
    cudaMemcpy(d_part_words, flat_part_words.data(), flat_part_words.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
    size_t max_variants = 1;
    for (const auto& pm : part_metas) max_variants = std::max(max_variants, pm.size());
    cudaMalloc(&d_meta, max_variants * sizeof(DeviceVariantMeta));
    cudaMalloc(&d_best, sizeof(uint64_t));

    std::vector<int> order(parts.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return parts[a].area_cells > parts[b].area_cells;
    });

    Bitboard sheet;
    sheet.resize(sheet_w, sheet_h);
    if (defects.width == sheet_w && defects.height == sheet_h) {
        sheet.words = defects.words;
    }

    NestResult res;
    res.placements.resize(parts.size());
    res.stats.total_parts = static_cast<int>(parts.size());

    int placed_area = 0;
    int placed_count = 0;
    int max_x = 0;
    uint64_t evals = 0;

    for (int part_idx : order) {
        const auto& metas = part_metas[part_idx];
        cudaMemcpy(d_sheet, sheet.words.data(), sheet_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_meta, metas.data(), metas.size() * sizeof(DeviceVariantMeta), cudaMemcpyHostToDevice);
        const uint64_t init_best = 0xFFFFFFFFFFFFFFFFULL;
        cudaMemcpy(d_best, &init_best, sizeof(uint64_t), cudaMemcpyHostToDevice);

        find_best_placement_kernel<<<static_cast<int>(metas.size()), 256, sheet_bytes>>>(
            d_sheet, sheet_w, sheet_h, sheet_wpr, d_part_words, d_meta,
            static_cast<int>(metas.size()), max_x, cfg.x_step, cfg.y_step, d_best);

        uint64_t h_best = init_best;
        cudaMemcpy(&h_best, d_best, sizeof(uint64_t), cudaMemcpyDeviceToHost);

        for (const auto& m : metas) {
            if (sheet_w >= m.width && sheet_h >= m.height) {
                evals += static_cast<uint64_t>(((sheet_w - m.width) / cfg.x_step + 1) * ((sheet_h - m.height) / cfg.y_step + 1));
            }
        }

        Placement pl;
        pl.part_index = part_idx;
        if (h_best != init_best) {
            const uint32_t payload = static_cast<uint32_t>(h_best & 0xFFFFFFFFULL);
            const int rot = static_cast<int>((payload >> 24) & 0x3F);
            const int x = static_cast<int>((payload >> 12) & 0xFFF);
            const int y = static_cast<int>(payload & 0xFFF);
            pl.placed = true;
            pl.rotation_index = rot;
            pl.x = x;
            pl.y = y;
            const auto& chosen = parts[part_idx].variants[rot];
            stamp_bitboard(sheet, chosen.mask, x, y);
            placed_area += chosen.area_cells;
            max_x = std::max(max_x, x + chosen.width);
            ++placed_count;
        }
        res.placements[part_idx] = pl;
    }

    cudaFree(d_best);
    cudaFree(d_meta);
    cudaFree(d_part_words);
    cudaFree(d_sheet);

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.stats.placed_count = placed_count;
    res.stats.used_width = max_x;
    res.stats.overlap_cells = 0;
    const int usable_area = std::max(1, max_x * sheet_h);
    res.stats.utilization = static_cast<double>(placed_area) / static_cast<double>(usable_area);
    res.stats.full_sheet_utilization = static_cast<double>(placed_area) / static_cast<double>(std::max(1, sheet_w * sheet_h));
    res.stats.evals_total = evals;
    res.stats.elapsed_ms = ms;
    res.stats.evals_per_sec = (ms > 0.0) ? (static_cast<double>(evals) / (ms * 1e-3)) : 0.0;
    res.stats.iterations = 1;
    res.stats.backend = "CUDA";
    return res;
}

}
