#include "cunest/bitboard.hpp"
#include "cunest/solver.hpp"
#include "cunest/svg_io.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int verify_zero_overlaps(
    const std::vector<cunest::PreparedPart>& parts,
    const cunest::Bitboard& defects,
    const cunest::NestResult& res,
    int sw,
    int sh) {
    cunest::Bitboard check;
    check.resize(sw, sh);
    if (defects.width == sw && defects.height == sh) {
        check.words = defects.words;
    }
    int overlaps = 0;
    for (const auto& pl : res.placements) {
        if (!pl.placed) continue;
        const auto& mask = parts[pl.part_index].variants[pl.rotation_index].mask;
        overlaps += cunest::overlap_count_bitboard(check, mask, pl.x, pl.y);
        cunest::stamp_bitboard(check, mask, pl.x, pl.y);
    }
    return overlaps;
}

}

int main() {
    struct KitSpec {
        const char* name;
        std::vector<cunest::Polygon> polys;
    };

    std::vector<KitSpec> kits = {
        {"cnc_brackets", cunest::make_kit_cnc_brackets()},
        {"crystallography", cunest::make_kit_crystallography()},
        {"workshop_dense", cunest::make_kit_workshop_dense()},
    };

    cunest::SolverConfig cfg;
    cfg.sheet_width = 384;
    cfg.sheet_height = 224;
    cfg.x_step = 2;
    cfg.y_step = 2;
    cfg.num_islands = 8;
    cfg.iterations = 64;
    cfg.seed = 42ULL;

    for (const auto& k : kits) {
        auto prep = cunest::prepare_parts(k.polys, 16, 1.0f, 1);
        cunest::Bitboard no_defects;
        no_defects.resize(cfg.sheet_width, cfg.sheet_height);

        auto res = cunest::solve_nesting(prep, no_defects, cfg);
        const int ov = verify_zero_overlaps(prep, no_defects, res, cfg.sheet_width, cfg.sheet_height);
        std::printf(
            "[%-16s clean ] backend=%-12s placed=%2d/%2d util=%5.1f%% used_w=%3d/%3d evals=%.2fM (%.2fM/s) time=%6.1fms overlaps=%d\n",
            k.name,
            res.stats.backend.c_str(),
            res.stats.placed_count,
            res.stats.total_parts,
            res.stats.utilization * 100.0,
            res.stats.used_width,
            cfg.sheet_width,
            res.stats.evals_total / 1e6,
            res.stats.evals_per_sec / 1e6,
            res.stats.elapsed_ms,
            ov);

        if (std::string(k.name) == "cnc_brackets") {
            cunest::export_packed_svg("preview_clean.svg", k.polys, prep, res, no_defects, cfg.sheet_width, cfg.sheet_height, 1.0f);
            cunest::write_ppm_snapshot("preview_clean.ppm", k.polys, prep, res, no_defects, cfg.sheet_width, cfg.sheet_height, 960, 560);

            cunest::Bitboard with_defects;
            with_defects.resize(cfg.sheet_width, cfg.sheet_height);
            cunest::paint_circle(with_defects, 110, 110, 26, true);
            cunest::paint_circle(with_defects, 220, 75, 22, true);
            auto res_def = cunest::solve_nesting(prep, with_defects, cfg);
            const int ov_def = verify_zero_overlaps(prep, with_defects, res_def, cfg.sheet_width, cfg.sheet_height);
            std::printf(
                "[%-16s defect] backend=%-12s placed=%2d/%2d util=%5.1f%% used_w=%3d/%3d evals=%.2fM (%.2fM/s) time=%6.1fms overlaps=%d\n",
                k.name,
                res_def.stats.backend.c_str(),
                res_def.stats.placed_count,
                res_def.stats.total_parts,
                res_def.stats.utilization * 100.0,
                res_def.stats.used_width,
                cfg.sheet_width,
                res_def.stats.evals_total / 1e6,
                res_def.stats.evals_per_sec / 1e6,
                res_def.stats.elapsed_ms,
                ov_def);
            cunest::write_ppm_snapshot("preview_defect.ppm", k.polys, prep, res_def, with_defects, cfg.sheet_width, cfg.sheet_height, 960, 560);
        }
    }

    return 0;
}
