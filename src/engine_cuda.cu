#include "cunest/engine.hpp"

#include <cuda_runtime.h>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define CUNEST_NVTX_PUSH(name) nvtxRangePushA(name)
#define CUNEST_NVTX_POP() nvtxRangePop()
#else
#define CUNEST_NVTX_PUSH(name) ((void)0)
#define CUNEST_NVTX_POP() ((void)0)
#endif

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace cunest {

namespace {

__constant__ uint32_t c_neglog[kern::kNegLogSize];

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* dev = nullptr;
    const size_t bytes = std::max<size_t>(1, host.size()) * sizeof(T);
    check(cudaMalloc(&dev, bytes), "cudaMalloc");
    if (!host.empty()) {
        check(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    return dev;
}

template <typename T>
void download(std::vector<T>& host, const T* dev, size_t count) {
    host.resize(count);
    if (count > 0) {
        check(cudaMemcpy(host.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }
}

size_t red_bytes(const FlatProblem& fp) {
    return 2 * static_cast<size_t>(fp.block / 32) * sizeof(uint64_t);
}

size_t chain_smem_bytes(const FlatProblem& fp) {
    return fp.sheet_words() * sizeof(uint64_t) + red_bytes(fp) +
           4 * static_cast<size_t>(fp.num_parts) * sizeof(int) + static_cast<size_t>(fp.sheet_w) * sizeof(uint16_t) +
           static_cast<size_t>(fp.num_ck + 1);
}

size_t batch_smem_bytes(const FlatProblem& fp) {
    return fp.sheet_words() * sizeof(uint64_t) + red_bytes(fp) +
           2 * static_cast<size_t>(fp.num_parts) * sizeof(int) + static_cast<size_t>(fp.sheet_w) * sizeof(uint16_t);
}

template <typename F>
void with_block(int block, F&& f) {
    if (block == kern::kMaxBlock) {
        f(std::integral_constant<int, kern::kMaxBlock>{});
    } else if (block == 2 * kern::kMinBlock) {
        f(std::integral_constant<int, 2 * kern::kMinBlock>{});
    } else {
        f(std::integral_constant<int, kern::kMinBlock>{});
    }
}

size_t device_smem_limit() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        return 0;
    }
    return static_cast<size_t>(optin) - 256;
}

__device__ __forceinline__ uint64_t warp_min(uint64_t v) {
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t other = static_cast<uint64_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), o));
        v = other < v ? other : v;
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_sum(uint64_t v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += static_cast<uint64_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), o));
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_eval(
    const kern::ProblemView& pv,
    const uint64_t* s_sheet,
    const uint16_t* s_maxrun,
    const kern::Choice& ch,
    int c,
    int total,
    uint64_t snap,
    int used,
    uint64_t& evals) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    kern::Probe p{0, 0, 0, 0ULL, 0ULL};
    uint64_t key = kern::kNoKey;
    int yi = 0;
    if (c < total && kern::probe_init(pv, s_maxrun, ch, c, snap, used, p)) {
        const kern::Variant& v = pv.variants[ch.v0 + p.r];
        const int lim = p.n < kern::kPrivateScan ? p.n : kern::kPrivateScan;
        for (; yi < lim; ++yi) {
            ++evals;
            if (!kern::collides(s_sheet, pv.sheet_wpr, v, pv.words, p.x, yi * pv.y_step)) {
                key = p.key0 + static_cast<uint64_t>(yi) * p.key_step;
                break;
            }
        }
    }
    unsigned pending = __ballot_sync(0xFFFFFFFFu, key == kern::kNoKey && yi < p.n);
    while (pending != 0u) {
        const int leader = __ffs(pending) - 1;
        pending &= pending - 1u;
        const int lr = __shfl_sync(0xFFFFFFFFu, p.r, leader);
        const int lx = __shfl_sync(0xFFFFFFFFu, p.x, leader);
        const int ln = __shfl_sync(0xFFFFFFFFu, p.n, leader);
        const int ly = __shfl_sync(0xFFFFFFFFu, yi, leader);
        const kern::Variant& v = pv.variants[ch.v0 + lr];
        int first = ln;
        for (int b = ly; b < ln; b += 32) {
            const int y = b + lane;
            const bool fit = y < ln && !kern::collides(s_sheet, pv.sheet_wpr, v, pv.words, lx, y * pv.y_step);
            const unsigned hits = __ballot_sync(0xFFFFFFFFu, fit);
            if (hits != 0u) {
                first = b + __ffs(hits) - 1;
                break;
            }
        }
        if (lane == leader) {
            if (first < ln) {
                evals += static_cast<uint64_t>(first - ly + 1);
                key = p.key0 + static_cast<uint64_t>(first) * p.key_step;
            } else {
                evals += static_cast<uint64_t>(ln - ly);
            }
        }
    }
    return key;
}

template <int B>
__device__ __forceinline__ uint64_t block_min(uint64_t v, uint64_t* red, int& parity) {
    constexpr int warps = B / 32;
    v = warp_min(v);
    uint64_t* buf = red + parity * warps;
    if ((threadIdx.x & 31) == 0) {
        buf[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    uint64_t m = buf[0];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        m = buf[w] < m ? buf[w] : m;
    }
    parity ^= 1;
    return m;
}

template <int B>
__device__ __forceinline__ uint64_t block_sum(uint64_t v, uint64_t* red, int& parity) {
    constexpr int warps = B / 32;
    v = warp_sum(v);
    uint64_t* buf = red + parity * warps;
    if ((threadIdx.x & 31) == 0) {
        buf[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    uint64_t s = 0;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        s += buf[w];
    }
    parity ^= 1;
    return s;
}

template <int B>
__device__ int64_t block_decode(
    const kern::ProblemView& pv,
    const int* order,
    const int* genes,
    int k0,
    const kern::CkStore* ck,
    const uint8_t* owner,
    uint64_t* s_sheet,
    uint16_t* s_maxrun,
    uint64_t* s_red,
    int& parity,
    uint64_t& evals,
    int4* out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int words = pv.sheet_wpr * pv.sheet_h;
    const int cols = pv.sheet_w;
    kern::Layout lay{0, 0, 0, 0ULL};
    int start = 0;
    const int c0 = ck != nullptr ? kern::resume_checkpoint(pv, k0) : 0;
    if (c0 > 0) {
        const size_t idx = kern::ck_slot(pv, owner[c0], c0);
        const uint64_t* src = ck->sheets + idx * static_cast<size_t>(words);
        const uint16_t* runs = ck->maxrun + idx * static_cast<size_t>(cols);
        for (int i = tid; i < words; i += B) {
            s_sheet[i] = src[i];
        }
        for (int i = tid; i < cols; i += B) {
            s_maxrun[i] = runs[i];
        }
        lay = ck->layouts[idx];
        start = c0 * pv.ck_every;
    } else {
        for (int i = tid; i < words; i += B) {
            s_sheet[i] = kern::ld(pv.defects + i);
        }
        for (int i = tid; i < cols; i += B) {
            s_maxrun[i] = kern::ld16(pv.defect_maxrun + i);
        }
    }
    __syncthreads();

    for (int k = start; k < pv.num_parts; ++k) {
        const int p = order[k];
        const kern::Choice ch = kern::choose(pv, p, genes[p]);
        const int total = ch.nx * ch.count;
        uint64_t best = kern::kNoKey;
        for (int base = 0; base < total; base += B) {
            if (kern::chunk_bound(pv, ch, lay.used, base) >= best) {
                break;
            }
            const uint64_t key = warp_eval(pv, s_sheet, s_maxrun, ch, base + tid, total, best, lay.used, evals);
            const uint64_t m = block_min<B>(key, s_red, parity);
            best = m < best ? m : best;
        }
        if (best != kern::kNoKey) {
            int lv = 0;
            int right = 0;
            int y = 0;
            kern::split_key(best, pv.sheet_w, pv.sheet_h, lv, right, y);
            const kern::Variant& v = pv.variants[ch.v0 + lv];
            const int x = right - v.w;
            const int wo = x >> 6;
            const int s = x & 63;
            const int span = s == 0 ? v.wpr : v.wpr + 1;
            const int cells = v.h * span;
            for (int i = tid; i < cells; i += B) {
                const int r = i / span;
                const int j = i - r * span;
                const uint64_t w = kern::stamp_word(v, pv.words, r, j, s);
                if (w != 0ULL) {
                    s_sheet[(y + r) * pv.sheet_wpr + wo + j] |= w;
                }
            }
            __syncthreads();
            for (int c = x + tid; c < right; c += B) {
                s_maxrun[c] = static_cast<uint16_t>(kern::column_free_run(s_sheet, pv.sheet_wpr, pv.sheet_h, c));
            }
            lay.used = right > lay.used ? right : lay.used;
            lay.placed += 1;
            lay.area += v.area;
            lay.area_right += static_cast<uint64_t>(v.area) * static_cast<uint64_t>(right);
            if (out != nullptr && tid == 0) {
                out[p] = make_int4(p, ch.v0 + lv - pv.var_begin[p], x, y);
            }
            __syncthreads();
        } else if (out != nullptr && tid == 0) {
            out[p] = make_int4(p, -1, 0, 0);
        }
        if (ck != nullptr && (k + 1) % pv.ck_every == 0) {
            const int c = (k + 1) / pv.ck_every;
            if (c <= pv.num_ck) {
                const size_t idx = kern::ck_slot(pv, 1 - owner[c], c);
                uint64_t* dst = ck->sheets + idx * static_cast<size_t>(words);
                uint16_t* runs = ck->maxrun + idx * static_cast<size_t>(cols);
                for (int i = tid; i < words; i += B) {
                    dst[i] = s_sheet[i];
                }
                for (int i = tid; i < cols; i += B) {
                    runs[i] = s_maxrun[i];
                }
                if (tid == 0) {
                    ck->layouts[idx] = lay;
                }
                __syncthreads();
            }
        }
    }
    return kern::layout_energy(lay, pv.num_parts, pv.sheet_w);
}

struct ChainArgs {
    kern::ProblemView pv;
    int* orders;
    int* genes;
    int64_t* energy;
    int* best_orders;
    int* best_genes;
    int64_t* best_energy;
    const int* slot_state;
    uint64_t* slot_rng;
    const int64_t* beta;
    uint64_t* slot_evals;
    uint64_t* slot_decodes;
    uint64_t* ck_sheets;
    uint16_t* ck_maxrun;
    kern::Layout* ck_layouts;
    uint8_t* owner;
    int steps;
};

template <int B>
__global__ void __launch_bounds__(B, kern::kChainThreadsPerSm / B) pt_epoch_kernel(ChainArgs a, int init) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int s_flag;
    const int n = a.pv.num_parts;
    const int words = a.pv.sheet_wpr * a.pv.sheet_h;
    const int owners = a.pv.num_ck + 1;
    uint64_t* s_sheet = reinterpret_cast<uint64_t*>(smem_raw);
    uint64_t* s_red = s_sheet + words;
    int* s_cur = reinterpret_cast<int*>(s_red + 2 * (B / 32));
    int* s_cur_g = s_cur + n;
    int* s_cand = s_cur_g + n;
    int* s_cand_g = s_cand + n;
    uint16_t* s_maxrun = reinterpret_cast<uint16_t*>(s_cand_g + n);
    uint8_t* s_owner = reinterpret_cast<uint8_t*>(s_maxrun + a.pv.sheet_w);

    const int tid = static_cast<int>(threadIdx.x);
    const int slot = static_cast<int>(blockIdx.x);
    const int state = a.slot_state[slot];
    const size_t off = static_cast<size_t>(state) * static_cast<size_t>(n);
    const size_t entries = 2 * static_cast<size_t>(owners);
    const kern::CkStore ck{
        a.ck_sheets + static_cast<size_t>(state) * entries * static_cast<size_t>(words),
        a.ck_maxrun + static_cast<size_t>(state) * entries * static_cast<size_t>(a.pv.sheet_w),
        a.ck_layouts + static_cast<size_t>(state) * entries,
    };
    uint8_t* g_owner = a.owner + static_cast<size_t>(state) * static_cast<size_t>(owners);

    for (int i = tid; i < n; i += B) {
        s_cur[i] = a.orders[off + i];
        s_cur_g[i] = a.genes[off + i];
    }
    for (int i = tid; i < owners; i += B) {
        s_owner[i] = g_owner[i];
    }
    __syncthreads();

    int parity = 0;
    uint64_t evals = 0;

    if (init) {
        const int64_t e = block_decode<B>(a.pv, s_cur, s_cur_g, 0, &ck, s_owner, s_sheet, s_maxrun, s_red, parity, evals, nullptr);
        if (tid == 0) {
            kern::commit_checkpoints(a.pv, 0, s_owner);
        }
        for (int i = tid; i < n; i += B) {
            a.best_orders[off + i] = s_cur[i];
            a.best_genes[off + i] = s_cur_g[i];
        }
        const uint64_t total = block_sum<B>(evals, s_red, parity);
        for (int i = tid; i < owners; i += B) {
            g_owner[i] = s_owner[i];
        }
        if (tid == 0) {
            a.energy[state] = e;
            a.best_energy[state] = e;
            a.slot_evals[slot] += total;
            a.slot_decodes[slot] += 1;
        }
        return;
    }

    kern::Rng rng{a.slot_rng[slot]};
    const int64_t beta = a.beta[slot];
    int64_t e = a.energy[state];
    int64_t best_e = a.best_energy[state];
    __shared__ int s_k0;

    for (int step = 0; step < a.steps; ++step) {
        for (int i = tid; i < n; i += B) {
            s_cand[i] = s_cur[i];
            s_cand_g[i] = s_cur_g[i];
        }
        __syncthreads();
        if (tid == 0) {
            s_k0 = kern::mutate(s_cand, s_cand_g, n, a.pv.var_count, rng);
        }
        __syncthreads();
        const int k0 = s_k0;
        const int64_t ec = block_decode<B>(a.pv, s_cand, s_cand_g, k0, &ck, s_owner, s_sheet, s_maxrun, s_red, parity, evals, nullptr);
        if (tid == 0) {
            const uint32_t u = c_neglog[rng.neglog_index()];
            s_flag = kern::accept_move(ec - e, beta, u) ? 1 : 0;
            if (s_flag) {
                kern::commit_checkpoints(a.pv, k0, s_owner);
            }
        }
        __syncthreads();
        if (s_flag) {
            e = ec;
            for (int i = tid; i < n; i += B) {
                s_cur[i] = s_cand[i];
                s_cur_g[i] = s_cand_g[i];
            }
            if (ec < best_e) {
                best_e = ec;
                for (int i = tid; i < n; i += B) {
                    a.best_orders[off + i] = s_cand[i];
                    a.best_genes[off + i] = s_cand_g[i];
                }
                if (tid == 0) {
                    a.best_energy[state] = ec;
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < n; i += B) {
        a.orders[off + i] = s_cur[i];
        a.genes[off + i] = s_cur_g[i];
    }
    for (int i = tid; i < owners; i += B) {
        g_owner[i] = s_owner[i];
    }
    const uint64_t total = block_sum<B>(evals, s_red, parity);
    if (tid == 0) {
        a.energy[state] = e;
        a.slot_rng[slot] = rng.s;
        a.slot_evals[slot] += total;
        a.slot_decodes[slot] += static_cast<uint64_t>(a.steps);
    }
}

__global__ void pt_swap_kernel(
    int islands,
    int replicas,
    uint64_t epoch,
    int* slot_state,
    const int64_t* energy,
    const int64_t* beta,
    uint64_t* island_rng,
    uint64_t* tried,
    uint64_t* accepted) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < islands) {
        kern::swap_island(i, replicas, epoch, slot_state, energy, beta, island_rng, c_neglog, tried, accepted);
    }
}

template <int B>
__global__ void __launch_bounds__(B) decode_batch_kernel(
    kern::ProblemView pv,
    const int* orders,
    const int* genes,
    int count,
    int64_t* energies,
    int4* placements,
    uint64_t* block_evals) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int n = pv.num_parts;
    const int words = pv.sheet_wpr * pv.sheet_h;
    uint64_t* s_sheet = reinterpret_cast<uint64_t*>(smem_raw);
    uint64_t* s_red = s_sheet + words;
    int* s_order = reinterpret_cast<int*>(s_red + 2 * (B / 32));
    int* s_genes = s_order + n;
    uint16_t* s_maxrun = reinterpret_cast<uint16_t*>(s_genes + n);
    const int tid = static_cast<int>(threadIdx.x);
    int parity = 0;
    uint64_t evals = 0;
    for (int b = static_cast<int>(blockIdx.x); b < count; b += static_cast<int>(gridDim.x)) {
        const size_t off = static_cast<size_t>(b) * static_cast<size_t>(n);
        for (int i = tid; i < n; i += B) {
            s_order[i] = orders[off + i];
            s_genes[i] = genes[off + i];
        }
        __syncthreads();
        const int64_t e = block_decode<B>(pv, s_order, s_genes, 0, nullptr, nullptr, s_sheet, s_maxrun, s_red, parity, evals,
                                       placements != nullptr ? placements + off : nullptr);
        if (tid == 0) {
            energies[b] = e;
        }
        __syncthreads();
    }
    const uint64_t total = block_sum<B>(evals, s_red, parity);
    if (tid == 0) {
        block_evals[blockIdx.x] = total;
    }
}

struct DeviceProblem {
    int32_t* var_begin = nullptr;
    int32_t* var_count = nullptr;
    int32_t* part_min_w = nullptr;
    int32_t* part_nx = nullptr;
    kern::Variant* variants = nullptr;
    uint64_t* words = nullptr;
    uint64_t* defects = nullptr;
    uint16_t* colrun = nullptr;
    uint16_t* defect_maxrun = nullptr;
    kern::ProblemView view{};

    explicit DeviceProblem(const FlatProblem& fp) {
        var_begin = upload(fp.var_begin);
        var_count = upload(fp.var_count);
        part_min_w = upload(fp.part_min_w);
        part_nx = upload(fp.part_nx);
        variants = upload(fp.variants);
        words = upload(fp.words);
        defects = upload(fp.defects);
        colrun = upload(fp.colrun);
        defect_maxrun = upload(fp.defect_maxrun);
        view = fp.view();
        view.var_begin = var_begin;
        view.var_count = var_count;
        view.part_min_w = part_min_w;
        view.part_nx = part_nx;
        view.variants = variants;
        view.words = words;
        view.defects = defects;
        view.colrun = colrun;
        view.defect_maxrun = defect_maxrun;
    }

    void update_defects(const FlatProblem& fp) {
        check(cudaMemcpy(defects, fp.defects.data(), fp.defects.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "defects upload");
        check(cudaMemcpy(defect_maxrun, fp.defect_maxrun.data(), fp.defect_maxrun.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "maxrun upload");
    }

    DeviceProblem(const DeviceProblem&) = delete;
    DeviceProblem& operator=(const DeviceProblem&) = delete;

    ~DeviceProblem() {
        cudaFree(var_begin);
        cudaFree(var_count);
        cudaFree(part_min_w);
        cudaFree(part_nx);
        cudaFree(variants);
        cudaFree(words);
        cudaFree(defects);
        cudaFree(colrun);
        cudaFree(defect_maxrun);
    }
};

void upload_neglog() {
    const auto& nl = neglog_table();
    check(cudaMemcpyToSymbol(c_neglog, nl.data(), nl.size() * sizeof(uint32_t)), "cudaMemcpyToSymbol");
}

void configure_smem(const void* kernel, size_t bytes) {
    if (bytes > 48 * 1024) {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)), "cudaFuncSetAttribute");
    }
}

class CudaEngine final : public Engine {
public:
    CudaEngine(const FlatProblem& fp, const EngineConfig& cfg)
        : fp_(fp), dp_(fp_), st_(make_initial_state(fp_, cfg)) {
        steps_ = std::max(1, cfg.steps_per_epoch);
        smem_ = chain_smem_bytes(fp_);
        with_block(fp_.block, [&](auto bc) {
            configure_smem(reinterpret_cast<const void*>(pt_epoch_kernel<decltype(bc)::value>), smem_);
        });
        upload_neglog();
        check(cudaStreamCreate(&stream_), "cudaStreamCreate");
        const size_t s = static_cast<size_t>(st_.slots);
        d_orders_ = upload(st_.orders);
        d_genes_ = upload(st_.genes);
        d_energy_ = upload(st_.energy);
        d_best_orders_ = upload(st_.best_orders);
        d_best_genes_ = upload(st_.best_genes);
        d_best_energy_ = upload(st_.best_energy);
        d_slot_state_ = upload(st_.slot_state);
        d_slot_rng_ = upload(st_.slot_rng);
        d_island_rng_ = upload(st_.island_rng);
        d_beta_ = upload(st_.beta);
        d_slot_evals_ = upload(std::vector<uint64_t>(s, 0));
        d_slot_decodes_ = upload(std::vector<uint64_t>(s, 0));
        d_tried_ = upload(std::vector<uint64_t>(static_cast<size_t>(st_.islands), 0));
        d_accepted_ = upload(std::vector<uint64_t>(static_cast<size_t>(st_.islands), 0));
        const size_t entries = fp_.ck_entries() * s;
        check(cudaMalloc(&d_ck_sheets_, std::max<size_t>(1, entries * fp_.sheet_words()) * sizeof(uint64_t)), "cudaMalloc ck sheets");
        check(cudaMalloc(&d_ck_maxrun_, std::max<size_t>(1, entries * static_cast<size_t>(fp_.sheet_w)) * sizeof(uint16_t)), "cudaMalloc ck runs");
        check(cudaMalloc(&d_ck_layouts_, std::max<size_t>(1, entries) * sizeof(kern::Layout)), "cudaMalloc ck layouts");
        d_owner_ = upload(st_.owner);
        launch_epoch(1);
        check(cudaStreamSynchronize(stream_), "init sync");
        pull_energies();
    }

    CudaEngine(const CudaEngine&) = delete;
    CudaEngine& operator=(const CudaEngine&) = delete;

    ~CudaEngine() override {
        cudaStreamDestroy(stream_);
        cudaFree(d_orders_);
        cudaFree(d_genes_);
        cudaFree(d_energy_);
        cudaFree(d_best_orders_);
        cudaFree(d_best_genes_);
        cudaFree(d_best_energy_);
        cudaFree(d_slot_state_);
        cudaFree(d_slot_rng_);
        cudaFree(d_island_rng_);
        cudaFree(d_beta_);
        cudaFree(d_slot_evals_);
        cudaFree(d_slot_decodes_);
        cudaFree(d_tried_);
        cudaFree(d_accepted_);
        cudaFree(d_ck_sheets_);
        cudaFree(d_ck_maxrun_);
        cudaFree(d_ck_layouts_);
        cudaFree(d_owner_);
    }

    void run(int epochs) override {
        if (epochs <= 0) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        CUNEST_NVTX_PUSH("pt_run");
        const int swap_threads = 32;
        const int swap_blocks = (st_.islands + swap_threads - 1) / swap_threads;
        for (int e = 0; e < epochs; ++e) {
            launch_epoch(0);
            pt_swap_kernel<<<swap_blocks, swap_threads, 0, stream_>>>(
                st_.islands, st_.replicas, epoch_, d_slot_state_, d_energy_, d_beta_, d_island_rng_, d_tried_, d_accepted_);
            ++epoch_;
        }
        check(cudaGetLastError(), "kernel launch");
        check(cudaStreamSynchronize(stream_), "run sync");
        CUNEST_NVTX_POP();
        elapsed_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        pull_energies();
    }

    void set_defects(const std::vector<uint64_t>& defects) override {
        if (defects.size() != fp_.defects.size()) {
            return;
        }
        fp_.set_defects(defects);
        dp_.update_defects(fp_);
        launch_epoch(1);
        check(cudaStreamSynchronize(stream_), "reinit sync");
        pull_energies();
    }

    int64_t best_energy() const override {
        return st_.best_energy[static_cast<size_t>(best_index())];
    }

    void best_state(std::vector<int>& order, std::vector<int>& genes) const override {
        const size_t n = static_cast<size_t>(st_.num_parts);
        const size_t b = static_cast<size_t>(best_index());
        download(order, d_best_orders_ + b * n, n);
        download(genes, d_best_genes_ + b * n, n);
    }

    EngineState snapshot() const override {
        EngineState s = st_;
        const size_t n = static_cast<size_t>(st_.num_parts) * static_cast<size_t>(st_.slots);
        const size_t slots = static_cast<size_t>(st_.slots);
        download(s.orders, d_orders_, n);
        download(s.genes, d_genes_, n);
        download(s.best_orders, d_best_orders_, n);
        download(s.best_genes, d_best_genes_, n);
        download(s.energy, d_energy_, slots);
        download(s.best_energy, d_best_energy_, slots);
        download(s.slot_state, d_slot_state_, slots);
        download(s.slot_rng, d_slot_rng_, slots);
        download(s.island_rng, d_island_rng_, static_cast<size_t>(st_.islands));
        download(s.owner, d_owner_, st_.owner.size());
        return s;
    }

    EngineCounters counters() const override {
        EngineCounters c;
        std::vector<uint64_t> ev;
        std::vector<uint64_t> dc;
        std::vector<uint64_t> tr;
        std::vector<uint64_t> ac;
        download(ev, d_slot_evals_, static_cast<size_t>(st_.slots));
        download(dc, d_slot_decodes_, static_cast<size_t>(st_.slots));
        download(tr, d_tried_, static_cast<size_t>(st_.islands));
        download(ac, d_accepted_, static_cast<size_t>(st_.islands));
        for (size_t i = 0; i < ev.size(); ++i) {
            c.evals += ev[i];
            c.decodes += dc[i];
        }
        for (size_t i = 0; i < tr.size(); ++i) {
            c.swaps_tried += tr[i];
            c.swaps_accepted += ac[i];
        }
        c.epochs = epoch_;
        c.elapsed_ms = elapsed_ms_;
        return c;
    }

    std::string name() const override {
        return "CUDA " + cuda_device_name();
    }

private:
    void launch_epoch(int init) {
        ChainArgs a;
        a.pv = dp_.view;
        a.orders = d_orders_;
        a.genes = d_genes_;
        a.energy = d_energy_;
        a.best_orders = d_best_orders_;
        a.best_genes = d_best_genes_;
        a.best_energy = d_best_energy_;
        a.slot_state = d_slot_state_;
        a.slot_rng = d_slot_rng_;
        a.beta = d_beta_;
        a.slot_evals = d_slot_evals_;
        a.slot_decodes = d_slot_decodes_;
        a.ck_sheets = d_ck_sheets_;
        a.ck_maxrun = d_ck_maxrun_;
        a.ck_layouts = d_ck_layouts_;
        a.owner = d_owner_;
        a.steps = steps_;
        with_block(fp_.block, [&](auto bc) {
            constexpr int B = decltype(bc)::value;
            pt_epoch_kernel<B><<<st_.slots, B, smem_, stream_>>>(a, init);
        });
    }

    void pull_energies() {
        download(st_.best_energy, d_best_energy_, static_cast<size_t>(st_.slots));
    }

    int best_index() const {
        int b = 0;
        for (int i = 1; i < st_.slots; ++i) {
            if (st_.best_energy[static_cast<size_t>(i)] < st_.best_energy[static_cast<size_t>(b)]) {
                b = i;
            }
        }
        return b;
    }

    FlatProblem fp_;
    DeviceProblem dp_;
    EngineState st_;
    int steps_ = 1;
    size_t smem_ = 0;
    uint64_t epoch_ = 0;
    double elapsed_ms_ = 0.0;
    cudaStream_t stream_ = nullptr;
    int* d_orders_ = nullptr;
    int* d_genes_ = nullptr;
    int64_t* d_energy_ = nullptr;
    int* d_best_orders_ = nullptr;
    int* d_best_genes_ = nullptr;
    int64_t* d_best_energy_ = nullptr;
    int* d_slot_state_ = nullptr;
    uint64_t* d_slot_rng_ = nullptr;
    uint64_t* d_island_rng_ = nullptr;
    int64_t* d_beta_ = nullptr;
    uint64_t* d_slot_evals_ = nullptr;
    uint64_t* d_slot_decodes_ = nullptr;
    uint64_t* d_tried_ = nullptr;
    uint64_t* d_accepted_ = nullptr;
    uint64_t* d_ck_sheets_ = nullptr;
    uint16_t* d_ck_maxrun_ = nullptr;
    kern::Layout* d_ck_layouts_ = nullptr;
    uint8_t* d_owner_ = nullptr;
};

}

bool cuda_backend_available() {
    static const bool ok = [] {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }();
    return ok;
}

std::string cuda_device_name() {
    if (!cuda_backend_available()) {
        return "none";
    }
    static const std::string name = [] {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            return std::string("unknown");
        }
        return std::string(prop.name) + " sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    }();
    return name;
}

bool cuda_problem_fits(const FlatProblem& fp) {
    return cuda_backend_available() && kern::valid_block(fp.block) && chain_smem_bytes(fp) <= device_smem_limit();
}

int cuda_resident_chains(const FlatProblem& fp) {
    if (!cuda_problem_fits(fp)) {
        return 0;
    }
    int dev = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        return 0;
    }
    const size_t smem = chain_smem_bytes(fp);
    int per_sm = 0;
    try {
        with_block(fp.block, [&](auto bc) {
            constexpr int B = decltype(bc)::value;
            configure_smem(reinterpret_cast<const void*>(pt_epoch_kernel<B>), smem);
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, pt_epoch_kernel<B>, B, smem), "occupancy query");
        });
    } catch (const std::exception&) {
        return 0;
    }
    return per_sm * sms;
}

std::unique_ptr<Engine> make_cuda_engine(const FlatProblem& fp, const EngineConfig& cfg) {
    if (!cuda_problem_fits(fp)) {
        return nullptr;
    }
    try {
        return std::make_unique<CudaEngine>(fp, cfg);
    } catch (const std::exception&) {
        return nullptr;
    }
}

BatchDecode decode_batch_cuda(
    const FlatProblem& fp,
    const std::vector<int>& orders,
    const std::vector<int>& genes,
    int count,
    bool keep_placements) {
    BatchDecode out;
    if (!cuda_problem_fits(fp) || count <= 0) {
        return out;
    }
    const size_t n = static_cast<size_t>(fp.num_parts);
    DeviceProblem dp(fp);
    int* d_orders = upload(orders);
    int* d_genes = upload(genes);
    int64_t* d_energy = upload(std::vector<int64_t>(static_cast<size_t>(count), 0));
    int4* d_place = nullptr;
    if (keep_placements) {
        check(cudaMalloc(&d_place, std::max<size_t>(1, static_cast<size_t>(count) * n) * sizeof(int4)), "cudaMalloc placements");
    }
    const int grid = std::min(count, 65535);
    uint64_t* d_evals = upload(std::vector<uint64_t>(static_cast<size_t>(grid), 0));
    const size_t smem = batch_smem_bytes(fp);
    with_block(fp.block, [&](auto bc) {
        configure_smem(reinterpret_cast<const void*>(decode_batch_kernel<decltype(bc)::value>), smem);
    });

    cudaEvent_t e0;
    cudaEvent_t e1;
    check(cudaEventCreate(&e0), "event");
    check(cudaEventCreate(&e1), "event");
    CUNEST_NVTX_PUSH("decode_batch");
    check(cudaEventRecord(e0), "event record");
    with_block(fp.block, [&](auto bc) {
        constexpr int B = decltype(bc)::value;
        decode_batch_kernel<B><<<grid, B, smem>>>(dp.view, d_orders, d_genes, count, d_energy, d_place, d_evals);
    });
    check(cudaGetLastError(), "decode_batch launch");
    check(cudaEventRecord(e1), "event record");
    check(cudaEventSynchronize(e1), "event sync");
    CUNEST_NVTX_POP();
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, e0, e1), "event elapsed");
    out.elapsed_ms = static_cast<double>(ms);

    download(out.energies, d_energy, static_cast<size_t>(count));
    std::vector<uint64_t> ev;
    download(ev, d_evals, static_cast<size_t>(grid));
    for (uint64_t v : ev) {
        out.evals += v;
    }
    if (keep_placements) {
        std::vector<int4> raw;
        download(raw, d_place, static_cast<size_t>(count) * n);
        out.placements.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const int4 r = raw[i];
            out.placements[i] = r.y < 0 ? Placement{r.x, 0, 0, 0, false, 0.0, 0.0}
                                         : Placement{r.x, r.y, r.z, r.w, true, static_cast<double>(r.z), static_cast<double>(r.w)};
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_orders);
    cudaFree(d_genes);
    cudaFree(d_energy);
    cudaFree(d_place);
    cudaFree(d_evals);
    return out;
}

}
