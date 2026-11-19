#include "cunest/solver.hpp"
#include "cunest/bitboard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <thread>

namespace cunest {

namespace {

double objective_score(const NestResult& res, int sheet_w) {
    const int unplaced = res.stats.total_parts - res.stats.placed_count;
    return static_cast<double>(unplaced) * static_cast<double>(sheet_w * 4) +
           static_cast<double>(res.stats.used_width) -
           res.stats.utilization * 10.0;
}

}

NestResult evaluate_order_blf_cpu(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const std::vector<int>& order,
    int sheet_w,
    int sheet_h,
    int x_step,
    int y_step,
    uint64_t& evals_out) {
    NestResult res;
    res.placements.resize(parts.size());
    res.stats.total_parts = static_cast<int>(parts.size());

    Bitboard sheet;
    sheet.resize(sheet_w, sheet_h);
    if (defects.width == sheet_w && defects.height == sheet_h) {
        sheet.words = defects.words;
    }

    int placed_area = 0;
    int placed_count = 0;
    int max_x = 0;
    uint64_t evals = 0;

    for (int part_idx : order) {
        const auto& part = parts[part_idx];
        int best_cost = std::numeric_limits<int>::max();
        int best_x = -1;
        int best_y = -1;
        int best_rot = 0;

        for (size_t r = 0; r < part.variants.size(); ++r) {
            const auto& var = part.variants[r];
            if (var.width > sheet_w || var.height > sheet_h) {
                continue;
            }
            const int x_lim = sheet_w - var.width;
            const int y_lim = sheet_h - var.height;

            for (int x = 0; x <= x_lim; x += x_step) {
                const int right_edge = x + var.width;
                const int base_cost = std::max(max_x, right_edge) * 1024 + right_edge * 8;
                if (base_cost >= best_cost) {
                    break;
                }
                for (int y = 0; y <= y_lim; y += y_step) {
                    ++evals;
                    if (!collides_bitboard(sheet, var.mask, x, y)) {
                        const int cost = base_cost + y;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_x = x;
                            best_y = y;
                            best_rot = static_cast<int>(r);
                        }
                        break;
                    }
                }
            }
        }

        Placement pl;
        pl.part_index = part_idx;
        if (best_x >= 0) {
            pl.placed = true;
            pl.x = best_x;
            pl.y = best_y;
            pl.rotation_index = best_rot;
            const auto& chosen = part.variants[best_rot];
            stamp_bitboard(sheet, chosen.mask, best_x, best_y);
            placed_area += chosen.area_cells;
            max_x = std::max(max_x, best_x + chosen.width);
            ++placed_count;
        }
        res.placements[part_idx] = pl;
    }

    evals_out += evals;
    res.stats.placed_count = placed_count;
    res.stats.used_width = max_x;
    res.stats.overlap_cells = 0;

    int defect_in_used = 0;
    if (defects.width == sheet_w && defects.height == sheet_h && max_x > 0) {
        for (int y = 0; y < sheet_h; ++y) {
            for (int x = 0; x < max_x; ++x) {
                if (defects.get(x, y)) {
                    ++defect_in_used;
                }
            }
        }
    }

    const int usable_used_area = std::max(1, max_x * sheet_h - defect_in_used);
    const int usable_full_area = std::max(1, sheet_w * sheet_h - popcount_bitboard(defects));
    res.stats.utilization = static_cast<double>(placed_area) / static_cast<double>(usable_used_area);
    res.stats.full_sheet_utilization = static_cast<double>(placed_area) / static_cast<double>(usable_full_area);
    return res;
}

NestResult solve_nesting_cpu(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int> base_order(parts.size());
    std::iota(base_order.begin(), base_order.end(), 0);
    std::sort(base_order.begin(), base_order.end(), [&](int a, int b) {
        return parts[a].area_cells > parts[b].area_cells;
    });

    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int islands = std::max(1, std::min(cfg.num_islands, hw));
    const int iters_per_island = std::max(1, cfg.iterations / islands);

    std::vector<NestResult> island_best(static_cast<size_t>(islands));
    std::vector<uint64_t> island_evals(static_cast<size_t>(islands), 0);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(islands));

    for (int tid = 0; tid < islands; ++tid) {
        threads.emplace_back([&, tid]() {
            std::mt19937_64 rng(cfg.seed + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL);
            std::vector<int> cur_order = base_order;
            if (tid > 0 && cur_order.size() > 2) {
                const int shuffles = std::min<int>(static_cast<int>(cur_order.size()) / 3, 2 + tid);
                for (int s = 0; s < shuffles; ++s) {
                    const size_t i = rng() % cur_order.size();
                    const size_t j = rng() % cur_order.size();
                    std::swap(cur_order[i], cur_order[j]);
                }
            }

            uint64_t evals = 0;
            NestResult cur = evaluate_order_blf_cpu(
                parts, defects, cur_order, cfg.sheet_width, cfg.sheet_height, cfg.x_step, cfg.y_step, evals);
            double cur_score = objective_score(cur, cfg.sheet_width);
            NestResult best = cur;
            double best_score = cur_score;

            const double t_start = 18.0;
            const double t_end = 0.25;
            std::uniform_real_distribution<double> u01(0.0, 1.0);

            for (int it = 1; it < iters_per_island; ++it) {
                std::vector<int> cand_order = cur_order;
                if (cand_order.size() >= 2) {
                    const size_t i = rng() % cand_order.size();
                    const size_t j = rng() % cand_order.size();
                    if ((rng() & 3ULL) == 0ULL && i < j) {
                        std::reverse(cand_order.begin() + static_cast<ptrdiff_t>(i),
                                     cand_order.begin() + static_cast<ptrdiff_t>(j) + 1);
                    } else {
                        std::swap(cand_order[i], cand_order[j]);
                    }
                }

                NestResult cand = evaluate_order_blf_cpu(
                    parts, defects, cand_order, cfg.sheet_width, cfg.sheet_height, cfg.x_step, cfg.y_step, evals);
                const double cand_score = objective_score(cand, cfg.sheet_width);
                const double frac = static_cast<double>(it) / static_cast<double>(std::max(1, iters_per_island - 1));
                const double temp = t_start * std::pow(t_end / t_start, frac);

                if (cand_score < cur_score || u01(rng) < std::exp((cur_score - cand_score) / temp)) {
                    cur_order = std::move(cand_order);
                    cur = std::move(cand);
                    cur_score = cand_score;
                    if (cur_score < best_score) {
                        best = cur;
                        best_score = cur_score;
                    }
                }
            }

            island_best[tid] = std::move(best);
            island_evals[tid] = evals;
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    NestResult best = island_best[0];
    double best_score = objective_score(best, cfg.sheet_width);
    uint64_t total_evals = 0;
    for (int tid = 0; tid < islands; ++tid) {
        total_evals += island_evals[tid];
        const double s = objective_score(island_best[tid], cfg.sheet_width);
        if (s < best_score) {
            best_score = s;
            best = island_best[tid];
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    best.stats.evals_total = total_evals;
    best.stats.elapsed_ms = ms;
    best.stats.evals_per_sec = (ms > 0.0) ? (static_cast<double>(total_evals) / (ms * 1e-3)) : 0.0;
    best.stats.iterations = static_cast<uint64_t>(islands * iters_per_island);
    best.stats.backend = "CPU-MT (" + std::to_string(islands) + "T)";
    return best;
}

#ifndef CUNEST_HAS_CUDA
bool cuda_backend_available() {
    return false;
}

NestResult solve_nesting_cuda(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    return solve_nesting_cpu(parts, defects, cfg);
}
#endif

NestResult solve_nesting(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    if (cfg.use_cuda && cuda_backend_available()) {
        return solve_nesting_cuda(parts, defects, cfg);
    }
    return solve_nesting_cpu(parts, defects, cfg);
}

}
