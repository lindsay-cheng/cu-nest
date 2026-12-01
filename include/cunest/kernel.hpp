#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define CUNEST_HD __host__ __device__ __forceinline__
#else
#define CUNEST_HD inline
#endif

#if !defined(__CUDA_ARCH__)
#include <bit>
#endif

namespace cunest::kern {

constexpr int kMinBlock = 128;
constexpr int kMaxBlock = 512;
constexpr int kMaxWarps = kMaxBlock / 32;
constexpr int kChainThreadsPerSm = 1024;
constexpr int kPrivateScan = 4;
constexpr uint64_t kNoKey = ~0ULL;
constexpr int64_t kUnplacedPenalty = int64_t(1) << 36;
constexpr int64_t kWidthUnit = 4096;
constexpr int kNegLogBits = 10;
constexpr int kNegLogSize = 1 << kNegLogBits;
constexpr int kFixedShift = 24;
constexpr int64_t kDeltaClamp = int64_t(1) << 31;
constexpr int kMaxSheetDim = 4095;
constexpr int kMaxVariants = 255;

struct Variant {
    int32_t w;
    int32_t h;
    int32_t wpr;
    int32_t word_off;
    int32_t area;
    int32_t nx;
    int32_t ny;
    int32_t colrun_off;
};

struct ProblemView {
    int sheet_w;
    int sheet_h;
    int sheet_wpr;
    int num_parts;
    int x_step;
    int y_step;
    const int32_t* var_begin;
    const int32_t* var_count;
    const int32_t* part_min_w;
    const int32_t* part_nx;
    const Variant* variants;
    const uint64_t* words;
    const uint64_t* defects;
    const uint16_t* colrun;
    const uint16_t* defect_maxrun;
    int ck_every;
    int num_ck;
    int block;
};

struct Choice {
    int v0;
    int count;
    int nx;
    int min_w;
};

struct Layout {
    int used;
    int placed;
    int64_t area;
    uint64_t area_right;
};

struct CkStore {
    uint64_t* sheets;
    uint16_t* maxrun;
    Layout* layouts;
};

CUNEST_HD int popc(uint64_t v) {
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(v));
#else
    return std::popcount(v);
#endif
}

CUNEST_HD uint64_t ld(const uint64_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__ldg(reinterpret_cast<const unsigned long long*>(p)));
#else
    return *p;
#endif
}

CUNEST_HD uint16_t ld16(const uint16_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint16_t>(__ldg(reinterpret_cast<const unsigned short*>(p)));
#else
    return *p;
#endif
}

CUNEST_HD size_t ck_slot(const ProblemView& pv, int buf, int c) {
    return static_cast<size_t>(buf) * static_cast<size_t>(pv.num_ck + 1) + static_cast<size_t>(c);
}

CUNEST_HD int resume_checkpoint(const ProblemView& pv, int k0) {
    const int c = k0 / pv.ck_every;
    return c < pv.num_ck ? c : pv.num_ck;
}

CUNEST_HD void commit_checkpoints(const ProblemView& pv, int k0, uint8_t* owner) {
    for (int c = resume_checkpoint(pv, k0) + 1; c <= pv.num_ck; ++c) {
        owner[c] = static_cast<uint8_t>(1 - owner[c]);
    }
}

CUNEST_HD int column_free_run(const uint64_t* sheet, int sheet_wpr, int sheet_h, int col) {
    const int w = col >> 6;
    const uint64_t bit = 1ULL << (col & 63);
    int best = 0;
    int run = 0;
    for (int y = 0; y < sheet_h; ++y) {
        if (sheet[y * sheet_wpr + w] & bit) {
            run = 0;
        } else {
            ++run;
            best = run > best ? run : best;
        }
    }
    return best;
}

CUNEST_HD bool columns_fit(const uint16_t* maxrun, const uint16_t* colrun, int x, int w) {
    for (int c = 0; c < w; ++c) {
        if (maxrun[x + c] < ld16(colrun + c)) {
            return false;
        }
    }
    return true;
}

CUNEST_HD bool valid_block(int block) {
    return block == kMinBlock || block == 2 * kMinBlock || block == kMaxBlock;
}

CUNEST_HD Choice choose(const ProblemView& pv, int part, int gene) {
    const int vb = pv.var_begin[part];
    if (gene < 0) {
        return {vb, pv.var_count[part], pv.part_nx[part], pv.part_min_w[part]};
    }
    const Variant& v = pv.variants[vb + gene];
    return {vb + gene, 1, v.nx, v.w};
}

CUNEST_HD bool collides(const uint64_t* sheet, int sheet_wpr, const Variant& v, const uint64_t* words, int x, int y) {
    const int wo = x >> 6;
    const int s = x & 63;
    const uint64_t* part = words + v.word_off;
    if (s == 0) {
        for (int r = 0; r < v.h; ++r) {
            const uint64_t* srow = sheet + (y + r) * sheet_wpr + wo;
            const uint64_t* prow = part + r * v.wpr;
            for (int w = 0; w < v.wpr; ++w) {
                if (srow[w] & ld(prow + w)) {
                    return true;
                }
            }
        }
        return false;
    }
    const int inv = 64 - s;
    for (int r = 0; r < v.h; ++r) {
        const uint64_t* srow = sheet + (y + r) * sheet_wpr + wo;
        const uint64_t* prow = part + r * v.wpr;
        uint64_t carry = 0;
        for (int w = 0; w < v.wpr; ++w) {
            const uint64_t p = ld(prow + w);
            if (srow[w] & ((p << s) | carry)) {
                return true;
            }
            carry = p >> inv;
        }
        if (carry != 0ULL && (carry & srow[v.wpr]) != 0ULL) {
            return true;
        }
    }
    return false;
}

CUNEST_HD int overlap_cells(const uint64_t* sheet, int sheet_wpr, const Variant& v, const uint64_t* words, int x, int y) {
    const int wo = x >> 6;
    const int s = x & 63;
    const uint64_t* part = words + v.word_off;
    int total = 0;
    for (int r = 0; r < v.h; ++r) {
        const uint64_t* srow = sheet + (y + r) * sheet_wpr + wo;
        const uint64_t* prow = part + r * v.wpr;
        uint64_t carry = 0;
        for (int w = 0; w < v.wpr; ++w) {
            const uint64_t p = ld(prow + w);
            const uint64_t shifted = s == 0 ? p : ((p << s) | carry);
            total += popc(srow[w] & shifted);
            carry = s == 0 ? 0 : (p >> (64 - s));
        }
        if (carry) {
            total += popc(srow[v.wpr] & carry);
        }
    }
    return total;
}

CUNEST_HD uint64_t stamp_word(const Variant& v, const uint64_t* words, int r, int j, int s) {
    const uint64_t* prow = words + v.word_off + r * v.wpr;
    const uint64_t cur = j < v.wpr ? ld(prow + j) : 0ULL;
    if (s == 0) {
        return cur;
    }
    const uint64_t prev = j > 0 ? ld(prow + j - 1) : 0ULL;
    return (cur << s) | (prev >> (64 - s));
}

CUNEST_HD uint64_t make_key(int used, int right, int y, int local_var, int sheet_w, int sheet_h) {
    const uint64_t nu = static_cast<uint64_t>(used > right ? used : right);
    const uint64_t wp = static_cast<uint64_t>(sheet_w) + 1ULL;
    const uint64_t hp = static_cast<uint64_t>(sheet_h) + 1ULL;
    const uint64_t cost = (nu * wp + static_cast<uint64_t>(right)) * hp + static_cast<uint64_t>(y);
    return (cost << 8) | static_cast<uint64_t>(local_var);
}

CUNEST_HD void split_key(uint64_t key, int sheet_w, int sheet_h, int& local_var, int& right, int& y) {
    local_var = static_cast<int>(key & 0xFFULL);
    uint64_t cost = key >> 8;
    const uint64_t hp = static_cast<uint64_t>(sheet_h) + 1ULL;
    const uint64_t wp = static_cast<uint64_t>(sheet_w) + 1ULL;
    y = static_cast<int>(cost % hp);
    cost /= hp;
    right = static_cast<int>(cost % wp);
}

CUNEST_HD uint64_t chunk_bound(const ProblemView& pv, const Choice& ch, int used, int base) {
    const int x0 = (base / ch.count) * pv.x_step;
    return make_key(used, x0 + ch.min_w, 0, 0, pv.sheet_w, pv.sheet_h);
}

struct Probe {
    int r;
    int x;
    int n;
    uint64_t key0;
    uint64_t key_step;
};

CUNEST_HD bool probe_init(
    const ProblemView& pv,
    const uint16_t* maxrun,
    const Choice& ch,
    int c,
    uint64_t snap,
    int used,
    Probe& p) {
    p.r = c % ch.count;
    const int xi = c / ch.count;
    const Variant& v = pv.variants[ch.v0 + p.r];
    if (xi >= v.nx) {
        return false;
    }
    p.x = xi * pv.x_step;
    p.key0 = make_key(used, p.x + v.w, 0, p.r, pv.sheet_w, pv.sheet_h);
    if (p.key0 >= snap) {
        return false;
    }
    if (!columns_fit(maxrun, pv.colrun + v.colrun_off, p.x, v.w)) {
        return false;
    }
    p.key_step = static_cast<uint64_t>(pv.y_step) << 8;
    const uint64_t span = snap - p.key0;
    const uint64_t below = span / p.key_step + (span % p.key_step != 0ULL ? 1ULL : 0ULL);
    p.n = below < static_cast<uint64_t>(v.ny) ? static_cast<int>(below) : v.ny;
    return p.n > 0;
}

CUNEST_HD uint64_t eval_candidate(
    const ProblemView& pv,
    const uint64_t* sheet,
    const uint16_t* maxrun,
    const Choice& ch,
    int c,
    uint64_t snap,
    int used,
    uint64_t& evals) {
    Probe p;
    if (!probe_init(pv, maxrun, ch, c, snap, used, p)) {
        return kNoKey;
    }
    const Variant& v = pv.variants[ch.v0 + p.r];
    for (int yi = 0; yi < p.n; ++yi) {
        ++evals;
        if (!collides(sheet, pv.sheet_wpr, v, pv.words, p.x, yi * pv.y_step)) {
            return p.key0 + static_cast<uint64_t>(yi) * p.key_step;
        }
    }
    return kNoKey;
}

CUNEST_HD int64_t layout_energy(const Layout& l, int num_parts, int sheet_w) {
    int64_t e = static_cast<int64_t>(num_parts - l.placed) * kUnplacedPenalty + static_cast<int64_t>(l.used) * kWidthUnit;
    if (l.area > 0) {
        e += static_cast<int64_t>((l.area_right * static_cast<uint64_t>(kWidthUnit - 1)) /
                                  (static_cast<uint64_t>(l.area) * static_cast<uint64_t>(sheet_w)));
    }
    return e;
}

struct Rng {
    uint64_t s;

    CUNEST_HD uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    CUNEST_HD uint32_t below(uint32_t n) {
        return static_cast<uint32_t>(((next() >> 32) * static_cast<uint64_t>(n)) >> 32);
    }

    CUNEST_HD uint32_t neglog_index() {
        return static_cast<uint32_t>(next() >> (64 - kNegLogBits));
    }
};

CUNEST_HD int mutate(int* order, int* genes, int n, const int32_t* var_count, Rng& rng) {
    const uint32_t m = rng.below(100);
    if (m < 12 || n < 2) {
        const int k = static_cast<int>(rng.below(static_cast<uint32_t>(n)));
        const int p = order[k];
        const int vc = var_count[p];
        if (vc > 1) {
            const int cur = genes[p] + 1;
            const int nxt = (cur + 1 + static_cast<int>(rng.below(static_cast<uint32_t>(vc)))) % (vc + 1);
            genes[p] = nxt - 1;
            return k;
        }
        if (n < 2) {
            return n;
        }
    }
    const int i = static_cast<int>(rng.below(static_cast<uint32_t>(n)));
    if (m < 50) {
        const int j = (i + 1 + static_cast<int>(rng.below(static_cast<uint32_t>(n - 1)))) % n;
        const int t = order[i];
        order[i] = order[j];
        order[j] = t;
        return i < j ? i : j;
    }
    if (m < 76) {
        const int j = (i + 1 + static_cast<int>(rng.below(static_cast<uint32_t>(n - 1)))) % n;
        const int t = order[i];
        if (i < j) {
            for (int k = i; k < j; ++k) {
                order[k] = order[k + 1];
            }
        } else {
            for (int k = i; k > j; --k) {
                order[k] = order[k - 1];
            }
        }
        order[j] = t;
        return i < j ? i : j;
    }
    if (m < 88) {
        const int span = n / 4 > 1 ? n / 4 : 1;
        const int lo = i < n - 1 ? i : n - 2;
        const int room = n - 1 - lo;
        const int len = 1 + static_cast<int>(rng.below(static_cast<uint32_t>(span < room ? span : room)));
        int a = lo;
        int b = lo + len;
        while (a < b) {
            const int t = order[a];
            order[a] = order[b];
            order[b] = t;
            ++a;
            --b;
        }
        return lo;
    }
    const int a = i < n - 1 ? i : n - 2;
    const int t = order[a];
    order[a] = order[a + 1];
    order[a + 1] = t;
    return a;
}

CUNEST_HD bool accept_move(int64_t delta, int64_t beta, uint32_t neglog) {
    if (delta <= 0) {
        return true;
    }
    if (delta >= kDeltaClamp) {
        return false;
    }
    return delta * beta < static_cast<int64_t>(neglog);
}

CUNEST_HD bool accept_swap(int64_t beta_a, int64_t beta_b, int64_t e_a, int64_t e_b, uint32_t neglog) {
    int64_t de = e_a - e_b;
    if (de > kDeltaClamp) {
        de = kDeltaClamp;
    }
    if (de < -kDeltaClamp) {
        de = -kDeltaClamp;
    }
    const int64_t d = (beta_a - beta_b) * de;
    if (d >= 0) {
        return true;
    }
    return -d < static_cast<int64_t>(neglog);
}

CUNEST_HD void swap_island(
    int island,
    int replicas,
    uint64_t epoch,
    int* slot_state,
    const int64_t* energy,
    const int64_t* beta,
    uint64_t* island_rng,
    const uint32_t* neglog,
    uint64_t* tried,
    uint64_t* accepted) {
    Rng rng{island_rng[island]};
    for (int r = static_cast<int>(epoch & 1ULL); r + 1 < replicas; r += 2) {
        const int a = island * replicas + r;
        const int b = a + 1;
        const int sa = slot_state[a];
        const int sb = slot_state[b];
        const uint32_t u = neglog[rng.neglog_index()];
        ++tried[island];
        if (accept_swap(beta[a], beta[b], energy[sa], energy[sb], u)) {
            slot_state[a] = sb;
            slot_state[b] = sa;
            ++accepted[island];
        }
    }
    island_rng[island] = rng.s;
}

}
