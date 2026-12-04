#include "cunest/engine.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace cunest {

kern::ProblemView FlatProblem::view() const {
    return {
        sheet_w,
        sheet_h,
        sheet_wpr,
        num_parts,
        x_step,
        y_step,
        var_begin.data(),
        var_count.data(),
        part_min_w.data(),
        part_nx.data(),
        variants.data(),
        words.data(),
        defects.data(),
        colrun.data(),
        defect_maxrun.data(),
        ck_every,
        num_ck,
        block,
    };
}

void FlatProblem::set_defects(const std::vector<uint64_t>& words_in) {
    defects.assign(sheet_words(), 0ULL);
    if (words_in.size() == defects.size()) {
        defects = words_in;
    }
    defect_maxrun.assign(static_cast<size_t>(sheet_w), 0);
    for (int x = 0; x < sheet_w; ++x) {
        defect_maxrun[static_cast<size_t>(x)] = static_cast<uint16_t>(kern::column_free_run(defects.data(), sheet_wpr, sheet_h, x));
    }
}

FlatProblem flatten_problem(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    int x_step,
    int y_step) {
    if (sheet_w < 1 || sheet_h < 1 || sheet_w > kern::kMaxSheetDim || sheet_h > kern::kMaxSheetDim) {
        throw std::invalid_argument("sheet dimensions out of range");
    }
    FlatProblem fp;
    fp.sheet_w = sheet_w;
    fp.sheet_h = sheet_h;
    fp.sheet_wpr = (sheet_w + 63) / 64;
    fp.num_parts = static_cast<int>(parts.size());
    fp.x_step = std::max(1, x_step);
    fp.y_step = std::max(1, y_step);
    fp.set_defects(defects.width == sheet_w && defects.height == sheet_h ? defects.words : std::vector<uint64_t>{});

    for (const auto& part : parts) {
        if (part.variants.empty() || part.variants.size() > static_cast<size_t>(kern::kMaxVariants)) {
            throw std::invalid_argument("part variant count out of range");
        }
        fp.var_begin.push_back(static_cast<int32_t>(fp.variants.size()));
        fp.var_count.push_back(static_cast<int32_t>(part.variants.size()));
        fp.part_area.push_back(part.area_cells);
        int min_w = kern::kMaxSheetDim + 1;
        int max_nx = 0;
        for (const auto& var : part.variants) {
            kern::Variant v{};
            v.w = var.width;
            v.h = var.height;
            v.wpr = var.mask.words_per_row;
            v.word_off = static_cast<int32_t>(fp.words.size());
            v.area = var.area_cells;
            v.nx = sheet_w >= v.w ? (sheet_w - v.w) / fp.x_step + 1 : 0;
            v.ny = sheet_h >= v.h ? (sheet_h - v.h) / fp.y_step + 1 : 0;
            if (v.ny == 0) {
                v.nx = 0;
            }
            v.colrun_off = static_cast<int32_t>(fp.colrun.size());
            for (int c = 0; c < v.w; ++c) {
                int best = 0;
                int run = 0;
                for (int y = 0; y < v.h; ++y) {
                    if (var.mask.get(c, y)) {
                        ++run;
                        best = std::max(best, run);
                    } else {
                        run = 0;
                    }
                }
                fp.colrun.push_back(static_cast<uint16_t>(best));
            }
            fp.words.insert(fp.words.end(), var.mask.words.begin(), var.mask.words.end());
            fp.variants.push_back(v);
            min_w = std::min(min_w, v.w);
            max_nx = std::max(max_nx, v.nx);
        }
        fp.part_min_w.push_back(min_w);
        fp.part_nx.push_back(max_nx);
    }
    if (fp.words.empty()) {
        fp.words.push_back(0ULL);
    }
    if (fp.colrun.empty()) {
        fp.colrun.push_back(0);
    }
    fp.ck_every = std::max(1, (fp.num_parts + 11) / 12);
    fp.num_ck = fp.num_parts > 0 ? (fp.num_parts - 1) / fp.ck_every : 0;
    if (fp.variants.empty()) {
        fp.variants.push_back(kern::Variant{});
        fp.var_begin.push_back(0);
        fp.var_count.push_back(0);
        fp.part_min_w.push_back(0);
        fp.part_nx.push_back(0);
    }
    return fp;
}

int resolve_threads(int requested) {
    if (requested > 0) {
        return requested;
    }
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

const std::vector<uint32_t>& neglog_table() {
    static const std::vector<uint32_t> table = [] {
        std::vector<uint32_t> t(kern::kNegLogSize);
        const double scale = static_cast<double>(int64_t(1) << kern::kFixedShift);
        for (int i = 0; i < kern::kNegLogSize; ++i) {
            const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(kern::kNegLogSize);
            t[static_cast<size_t>(i)] = static_cast<uint32_t>(std::llround(-std::log(u) * scale));
        }
        return t;
    }();
    return table;
}

std::vector<int64_t> beta_ladder(const EngineConfig& cfg) {
    const int islands = std::max(1, cfg.islands);
    const int replicas = std::max(1, cfg.replicas);
    std::vector<int64_t> beta(static_cast<size_t>(islands * replicas));
    const double hot = std::max(cfg.t_hot, 1e-3);
    const double cold = std::max(std::min(cfg.t_cold, hot), 1e-3);
    for (int i = 0; i < islands; ++i) {
        for (int r = 0; r < replicas; ++r) {
            const double frac = replicas > 1 ? static_cast<double>(r) / static_cast<double>(replicas - 1) : 0.0;
            const double t = cold * std::pow(hot / cold, frac) * static_cast<double>(kern::kWidthUnit);
            const double b = static_cast<double>(int64_t(1) << kern::kFixedShift) / t;
            beta[static_cast<size_t>(i * replicas + r)] = std::max<int64_t>(1, std::llround(b));
        }
    }
    return beta;
}

std::vector<int> initial_order(const FlatProblem& fp) {
    std::vector<int> order(static_cast<size_t>(fp.num_parts));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return fp.part_area[static_cast<size_t>(a)] > fp.part_area[static_cast<size_t>(b)];
    });
    return order;
}

EngineState make_initial_state(const FlatProblem& fp, const EngineConfig& cfg) {
    EngineState st;
    st.num_parts = fp.num_parts;
    st.islands = std::max(1, cfg.islands);
    st.replicas = std::max(1, cfg.replicas);
    st.slots = st.islands * st.replicas;
    const size_t n = static_cast<size_t>(fp.num_parts);
    const size_t s = static_cast<size_t>(st.slots);
    const std::vector<int> base = initial_order(fp);
    st.orders.resize(n * s);
    st.genes.assign(n * s, -1);
    st.energy.assign(s, 0);
    st.best_energy.assign(s, 0);
    st.slot_state.resize(s);
    st.slot_rng.resize(s);
    st.island_rng.resize(static_cast<size_t>(st.islands));
    for (size_t i = 0; i < s; ++i) {
        std::copy(base.begin(), base.end(), st.orders.begin() + static_cast<ptrdiff_t>(i * n));
        kern::Rng rng{cfg.seed * 0x2545f4914f6cdd1dULL + 0x51ed27ULL * (i + 1)};
        if (i > 0 && n > 1) {
            const int swaps = 1 + static_cast<int>(i % 8);
            int* o = st.orders.data() + i * n;
            for (int k = 0; k < swaps; ++k) {
                const uint32_t a = rng.below(static_cast<uint32_t>(n));
                const uint32_t b = rng.below(static_cast<uint32_t>(n));
                std::swap(o[a], o[b]);
            }
        }
        st.slot_state[i] = static_cast<int>(i);
        st.slot_rng[i] = rng.next() ^ (cfg.seed + 0x9e3779b97f4a7c15ULL * (i + 7));
    }
    for (int i = 0; i < st.islands; ++i) {
        kern::Rng rng{cfg.seed ^ (0xa0761d6478bd642fULL * static_cast<uint64_t>(i + 1))};
        st.island_rng[static_cast<size_t>(i)] = rng.next();
    }
    st.best_orders = st.orders;
    st.best_genes = st.genes;
    st.beta = beta_ladder(cfg);
    st.owner.assign(s * static_cast<size_t>(fp.num_ck + 1), 0);
    return st;
}

int64_t decode_layout(
    const kern::ProblemView& pv,
    const int* order,
    const int* genes,
    int k0,
    const kern::CkStore* ck,
    const uint8_t* owner,
    uint64_t* sheet,
    uint16_t* maxrun,
    Placement* out,
    uint64_t& evals) {
    const size_t words = static_cast<size_t>(pv.sheet_wpr) * static_cast<size_t>(pv.sheet_h);
    const size_t cols = static_cast<size_t>(pv.sheet_w);
    kern::Layout lay{0, 0, 0, 0ULL};
    int start = 0;
    const int c0 = ck != nullptr ? kern::resume_checkpoint(pv, k0) : 0;
    if (c0 > 0) {
        const size_t idx = kern::ck_slot(pv, owner[c0], c0);
        std::copy_n(ck->sheets + idx * words, words, sheet);
        std::copy_n(ck->maxrun + idx * cols, cols, maxrun);
        lay = ck->layouts[idx];
        start = c0 * pv.ck_every;
    } else {
        std::copy_n(pv.defects, words, sheet);
        std::copy_n(pv.defect_maxrun, cols, maxrun);
    }

    for (int k = start; k < pv.num_parts; ++k) {
        const int p = order[k];
        const kern::Choice ch = kern::choose(pv, p, genes[p]);
        const int total = ch.nx * ch.count;
        uint64_t best = kern::kNoKey;
        for (int base = 0; base < total; base += pv.block) {
            if (kern::chunk_bound(pv, ch, lay.used, base) >= best) {
                break;
            }
            const uint64_t snap = best;
            const int end = std::min(total, base + pv.block);
            for (int c = base; c < end; ++c) {
                const uint64_t key = kern::eval_candidate(pv, sheet, maxrun, ch, c, snap, lay.used, evals);
                best = std::min(best, key);
            }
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
            for (int r = 0; r < v.h; ++r) {
                uint64_t* srow = sheet + static_cast<size_t>(y + r) * static_cast<size_t>(pv.sheet_wpr) + static_cast<size_t>(wo);
                for (int j = 0; j < span; ++j) {
                    const uint64_t w = kern::stamp_word(v, pv.words, r, j, s);
                    if (w != 0ULL) {
                        srow[j] |= w;
                    }
                }
            }
            for (int c = x; c < right; ++c) {
                maxrun[c] = static_cast<uint16_t>(kern::column_free_run(sheet, pv.sheet_wpr, pv.sheet_h, c));
            }
            lay.used = std::max(lay.used, right);
            lay.placed += 1;
            lay.area += v.area;
            lay.area_right += static_cast<uint64_t>(v.area) * static_cast<uint64_t>(right);
            if (out) {
                out[p] = Placement{p, ch.v0 + lv - pv.var_begin[p], x, y, true, static_cast<double>(x), static_cast<double>(y)};
            }
        } else if (out) {
            out[p] = Placement{p, 0, 0, 0, false, 0.0, 0.0};
        }
        if (ck != nullptr && (k + 1) % pv.ck_every == 0) {
            const int c = (k + 1) / pv.ck_every;
            if (c <= pv.num_ck) {
                const size_t idx = kern::ck_slot(pv, 1 - owner[c], c);
                std::copy_n(sheet, words, ck->sheets + idx * words);
                std::copy_n(maxrun, cols, ck->maxrun + idx * cols);
                ck->layouts[idx] = lay;
            }
        }
    }
    return kern::layout_energy(lay, pv.num_parts, pv.sheet_w);
}

NestResult decode_result(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const std::vector<int>& order,
    const std::vector<int>& genes) {
    NestResult res;
    res.placements.resize(static_cast<size_t>(fp.num_parts));
    std::vector<uint64_t> sheet(fp.sheet_words());
    std::vector<uint16_t> maxrun(static_cast<size_t>(fp.sheet_w));
    uint64_t evals = 0;
    const kern::ProblemView pv = fp.view();
    res.stats.energy = decode_layout(pv, order.data(), genes.data(), 0, nullptr, nullptr, sheet.data(), maxrun.data(), res.placements.data(), evals);
    res.stats.total_parts = fp.num_parts;

    int used = 0;
    int64_t area_cells = 0;
    double area_exact = 0.0;
    double exact_len = 0.0;
    for (const auto& pl : res.placements) {
        if (!pl.placed) {
            continue;
        }
        const auto& var = parts[static_cast<size_t>(pl.part_index)].variants[static_cast<size_t>(pl.rotation_index)];
        used = std::max(used, pl.x + var.width);
        area_cells += var.area_cells;
        area_exact += parts[static_cast<size_t>(pl.part_index)].area_exact;
        for (const auto& vtx : var.rotated_vertices) {
            exact_len = std::max(exact_len, pl.fx + static_cast<double>(vtx.x));
        }
        res.stats.placed_count += 1;
    }

    int defect_in_used = 0;
    int defect_total = 0;
    for (int y = 0; y < fp.sheet_h; ++y) {
        for (int x = 0; x < fp.sheet_w; ++x) {
            const uint64_t w = fp.defects[static_cast<size_t>(y) * fp.sheet_wpr + static_cast<size_t>(x >> 6)];
            if ((w >> (x & 63)) & 1ULL) {
                ++defect_total;
                if (x < used) {
                    ++defect_in_used;
                }
            }
        }
    }

    res.stats.used_width = used;
    const double used_area = std::max(1.0, static_cast<double>(used) * fp.sheet_h - defect_in_used);
    const double full_area = std::max(1.0, static_cast<double>(fp.sheet_w) * fp.sheet_h - defect_total);
    res.stats.utilization = static_cast<double>(area_cells) / used_area;
    res.stats.full_sheet_utilization = static_cast<double>(area_cells) / full_area;
    res.stats.exact_length = exact_len;
    if (exact_len > 0.0) {
        res.stats.exact_utilization = area_exact / std::max(1.0, exact_len * fp.sheet_h - defect_in_used);
    }
    res.stats.evals_total = evals;
    res.stats.decodes_total = 1;
    return res;
}

namespace {

template <typename Fn>
void parallel_for(int count, int threads, Fn&& fn) {
    const int t = std::max(1, std::min(threads, count));
    if (t == 1) {
        for (int i = 0; i < count; ++i) {
            fn(0, i);
        }
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(t));
    for (int w = 0; w < t; ++w) {
        pool.emplace_back([&, w]() {
            for (;;) {
                const int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) {
                    break;
                }
                fn(w, i);
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
}

class CpuEngine final : public Engine {
public:
    CpuEngine(const FlatProblem& fp, const EngineConfig& cfg)
        : fp_(fp), cfg_(cfg), st_(make_initial_state(fp_, cfg_)), threads_(resolve_threads(cfg.threads)) {
        steps_ = std::max(1, cfg.steps_per_epoch);
        const size_t s = static_cast<size_t>(st_.slots);
        slot_evals_.assign(s, 0);
        slot_decodes_.assign(s, 0);
        tried_.assign(static_cast<size_t>(st_.islands), 0);
        accepted_.assign(static_cast<size_t>(st_.islands), 0);
        scratch_.resize(static_cast<size_t>(threads_));
        const size_t entries = fp_.ck_entries() * s;
        ck_sheets_.assign(entries * fp_.sheet_words(), 0ULL);
        ck_maxrun_.assign(entries * static_cast<size_t>(fp_.sheet_w), 0);
        ck_layouts_.assign(entries, kern::Layout{0, 0, 0, 0ULL});
        initialize();
    }

    void run(int epochs) override {
        if (epochs <= 0) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int t = std::max(1, std::min(threads_, st_.slots));
        std::atomic<int> next{0};
        auto on_epoch = [this, &next]() noexcept {
            const auto& nl = neglog_table();
            for (int i = 0; i < st_.islands; ++i) {
                kern::swap_island(
                    i, st_.replicas, epoch_, st_.slot_state.data(), st_.energy.data(), st_.beta.data(),
                    st_.island_rng.data(), nl.data(), tried_.data(), accepted_.data());
            }
            ++epoch_;
            next.store(0, std::memory_order_relaxed);
        };
        std::barrier sync(t, on_epoch);
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(t));
        for (int w = 0; w < t; ++w) {
            pool.emplace_back([&, w]() {
                for (int e = 0; e < epochs; ++e) {
                    for (;;) {
                        const int slot = next.fetch_add(1, std::memory_order_relaxed);
                        if (slot >= st_.slots) {
                            break;
                        }
                        run_slot(slot, scratch_[static_cast<size_t>(w)]);
                    }
                    sync.arrive_and_wait();
                }
            });
        }
        for (auto& th : pool) {
            th.join();
        }
        elapsed_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void set_defects(const std::vector<uint64_t>& defects) override {
        if (defects.size() == fp_.defects.size()) {
            fp_.set_defects(defects);
        }
        initialize();
    }

    int64_t best_energy() const override {
        return st_.best_energy[static_cast<size_t>(best_index())];
    }

    void best_state(std::vector<int>& order, std::vector<int>& genes) const override {
        const size_t n = static_cast<size_t>(st_.num_parts);
        const size_t b = static_cast<size_t>(best_index());
        order.assign(st_.best_orders.begin() + static_cast<ptrdiff_t>(b * n), st_.best_orders.begin() + static_cast<ptrdiff_t>((b + 1) * n));
        genes.assign(st_.best_genes.begin() + static_cast<ptrdiff_t>(b * n), st_.best_genes.begin() + static_cast<ptrdiff_t>((b + 1) * n));
    }

    EngineState snapshot() const override {
        return st_;
    }

    EngineCounters counters() const override {
        EngineCounters c;
        for (size_t i = 0; i < slot_evals_.size(); ++i) {
            c.evals += slot_evals_[i];
            c.decodes += slot_decodes_[i];
        }
        for (size_t i = 0; i < tried_.size(); ++i) {
            c.swaps_tried += tried_[i];
            c.swaps_accepted += accepted_[i];
        }
        c.epochs = epoch_;
        c.elapsed_ms = elapsed_ms_;
        return c;
    }

    std::string name() const override {
        return "CPU-MT " + std::to_string(threads_) + "T";
    }

private:
    struct Scratch {
        std::vector<uint64_t> sheet;
        std::vector<uint16_t> maxrun;
        std::vector<int> order;
        std::vector<int> genes;
    };

    int best_index() const {
        int b = 0;
        for (int i = 1; i < st_.slots; ++i) {
            if (st_.best_energy[static_cast<size_t>(i)] < st_.best_energy[static_cast<size_t>(b)]) {
                b = i;
            }
        }
        return b;
    }

    void ensure(Scratch& sc) const {
        if (sc.sheet.size() != fp_.sheet_words()) {
            sc.sheet.assign(fp_.sheet_words(), 0ULL);
            sc.maxrun.assign(static_cast<size_t>(fp_.sheet_w), 0);
        }
        sc.order.resize(static_cast<size_t>(st_.num_parts));
        sc.genes.resize(static_cast<size_t>(st_.num_parts));
    }

    kern::CkStore store_of(size_t state) {
        const size_t base = state * fp_.ck_entries();
        return {
            ck_sheets_.data() + base * fp_.sheet_words(),
            ck_maxrun_.data() + base * static_cast<size_t>(fp_.sheet_w),
            ck_layouts_.data() + base,
        };
    }

    uint8_t* owner_of(size_t state) {
        return st_.owner.data() + state * static_cast<size_t>(fp_.num_ck + 1);
    }

    void initialize() {
        const kern::ProblemView pv = fp_.view();
        const size_t n = static_cast<size_t>(st_.num_parts);
        parallel_for(st_.slots, threads_, [&](int w, int slot) {
            Scratch& sc = scratch_[static_cast<size_t>(w)];
            ensure(sc);
            const size_t state = static_cast<size_t>(st_.slot_state[static_cast<size_t>(slot)]);
            const kern::CkStore ck = store_of(state);
            uint8_t* owner = owner_of(state);
            uint64_t evals = 0;
            const int64_t e = decode_layout(pv, st_.orders.data() + state * n, st_.genes.data() + state * n, 0, &ck, owner,
                                            sc.sheet.data(), sc.maxrun.data(), nullptr, evals);
            kern::commit_checkpoints(pv, 0, owner);
            st_.energy[state] = e;
            st_.best_energy[state] = e;
            std::copy_n(st_.orders.begin() + static_cast<ptrdiff_t>(state * n), n, st_.best_orders.begin() + static_cast<ptrdiff_t>(state * n));
            std::copy_n(st_.genes.begin() + static_cast<ptrdiff_t>(state * n), n, st_.best_genes.begin() + static_cast<ptrdiff_t>(state * n));
            slot_evals_[static_cast<size_t>(slot)] += evals;
            slot_decodes_[static_cast<size_t>(slot)] += 1;
        });
    }

    void run_slot(int slot, Scratch& sc) {
        ensure(sc);
        const kern::ProblemView pv = fp_.view();
        const auto& nl = neglog_table();
        const size_t n = static_cast<size_t>(st_.num_parts);
        const size_t state = static_cast<size_t>(st_.slot_state[static_cast<size_t>(slot)]);
        const int64_t beta = st_.beta[static_cast<size_t>(slot)];
        const kern::CkStore ck = store_of(state);
        uint8_t* owner = owner_of(state);
        kern::Rng rng{st_.slot_rng[static_cast<size_t>(slot)]};
        int* cur = st_.orders.data() + state * n;
        int* cur_g = st_.genes.data() + state * n;
        int64_t e = st_.energy[state];
        uint64_t evals = 0;
        for (int step = 0; step < steps_; ++step) {
            std::copy_n(cur, n, sc.order.data());
            std::copy_n(cur_g, n, sc.genes.data());
            const int k0 = kern::mutate(sc.order.data(), sc.genes.data(), st_.num_parts, pv.var_count, rng);
            const int64_t ec = decode_layout(pv, sc.order.data(), sc.genes.data(), k0, &ck, owner, sc.sheet.data(), sc.maxrun.data(), nullptr, evals);
            const uint32_t u = nl[rng.neglog_index()];
            if (kern::accept_move(ec - e, beta, u)) {
                kern::commit_checkpoints(pv, k0, owner);
                std::copy_n(sc.order.data(), n, cur);
                std::copy_n(sc.genes.data(), n, cur_g);
                e = ec;
                if (e < st_.best_energy[state]) {
                    st_.best_energy[state] = e;
                    std::copy_n(cur, n, st_.best_orders.data() + state * n);
                    std::copy_n(cur_g, n, st_.best_genes.data() + state * n);
                }
            }
        }
        st_.energy[state] = e;
        st_.slot_rng[static_cast<size_t>(slot)] = rng.s;
        slot_evals_[static_cast<size_t>(slot)] += evals;
        slot_decodes_[static_cast<size_t>(slot)] += static_cast<uint64_t>(steps_);
    }

    FlatProblem fp_;
    EngineConfig cfg_;
    EngineState st_;
    int threads_ = 1;
    int steps_ = 1;
    uint64_t epoch_ = 0;
    double elapsed_ms_ = 0.0;
    std::vector<uint64_t> slot_evals_;
    std::vector<uint64_t> slot_decodes_;
    std::vector<uint64_t> tried_;
    std::vector<uint64_t> accepted_;
    std::vector<Scratch> scratch_;
    std::vector<uint64_t> ck_sheets_;
    std::vector<uint16_t> ck_maxrun_;
    std::vector<kern::Layout> ck_layouts_;
};

}

std::unique_ptr<Engine> make_cpu_engine(const FlatProblem& fp, const EngineConfig& cfg) {
    return std::make_unique<CpuEngine>(fp, cfg);
}

NestResult finish_result(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const Engine& engine) {
    std::vector<int> order;
    std::vector<int> genes;
    engine.best_state(order, genes);
    NestResult res = decode_result(fp, parts, order, genes);
    const EngineCounters c = engine.counters();
    res.stats.backend = engine.name();
    res.stats.evals_total = c.evals;
    res.stats.decodes_total = c.decodes;
    res.stats.iterations = c.decodes;
    res.stats.elapsed_ms = c.elapsed_ms;
    const double sec = c.elapsed_ms * 1e-3;
    res.stats.evals_per_sec = sec > 0.0 ? static_cast<double>(c.evals) / sec : 0.0;
    res.stats.decodes_per_sec = sec > 0.0 ? static_cast<double>(c.decodes) / sec : 0.0;
    return res;
}

std::unique_ptr<Engine> make_engine(const FlatProblem& fp, const EngineConfig& cfg, Backend backend) {
    if (backend == Backend::Cuda && cuda_backend_available() && cuda_problem_fits(fp)) {
        if (auto e = make_cuda_engine(fp, cfg)) {
            return e;
        }
    }
    return make_cpu_engine(fp, cfg);
}

BatchDecode decode_batch_cpu(
    const FlatProblem& fp,
    const std::vector<int>& orders,
    const std::vector<int>& genes,
    int count,
    int threads,
    bool keep_placements) {
    BatchDecode out;
    const size_t n = static_cast<size_t>(fp.num_parts);
    out.energies.assign(static_cast<size_t>(count), 0);
    if (keep_placements) {
        out.placements.resize(static_cast<size_t>(count) * n);
    }
    const int t = resolve_threads(threads);
    std::vector<std::vector<uint64_t>> sheets(static_cast<size_t>(t), std::vector<uint64_t>(fp.sheet_words()));
    std::vector<std::vector<uint16_t>> runs(static_cast<size_t>(t), std::vector<uint16_t>(static_cast<size_t>(fp.sheet_w)));
    std::vector<uint64_t> evals(static_cast<size_t>(count), 0);
    const kern::ProblemView pv = fp.view();
    const auto t0 = std::chrono::steady_clock::now();
    parallel_for(count, t, [&](int w, int i) {
        const size_t off = static_cast<size_t>(i) * n;
        out.energies[static_cast<size_t>(i)] = decode_layout(
            pv, orders.data() + off, genes.data() + off, 0, nullptr, nullptr, sheets[static_cast<size_t>(w)].data(),
            runs[static_cast<size_t>(w)].data(),
            keep_placements ? out.placements.data() + off : nullptr, evals[static_cast<size_t>(i)]);
    });
    out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (uint64_t e : evals) {
        out.evals += e;
    }
    return out;
}

#ifndef CUNEST_HAS_CUDA
bool cuda_backend_available() {
    return false;
}

std::string cuda_device_name() {
    return "none";
}

bool cuda_problem_fits(const FlatProblem&) {
    return false;
}

int cuda_resident_chains(const FlatProblem&) {
    return 0;
}

std::unique_ptr<Engine> make_cuda_engine(const FlatProblem&, const EngineConfig&) {
    return nullptr;
}

BatchDecode decode_batch_cuda(
    const FlatProblem&,
    const std::vector<int>&,
    const std::vector<int>&,
    int,
    bool) {
    return {};
}
#endif

}
