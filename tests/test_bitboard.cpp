#include "cunest/bitboard.hpp"
#include "cunest/solver.hpp"
#include "cunest/svg_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_bitboard_matches_naive_oracle() {
    std::mt19937 rng(1337);
    const int sw = 192;
    const int sh = 96;
    cunest::Bitboard sheet;
    sheet.resize(sw, sh);

    for (int i = 0; i < 400; ++i) {
        sheet.set(static_cast<int>(rng() % sw), static_cast<int>(rng() % sh));
    }
    cunest::paint_circle(sheet, 63, 40, 9, true);
    cunest::paint_circle(sheet, 128, 55, 7, true);

    auto polys = cunest::make_kit_cnc_brackets();
    auto var = cunest::rasterize_polygon(polys[0], 3, 0.7f, 1.0f, 1);

    auto sheet_bytes = cunest::bitboard_to_bytes(sheet);
    auto part_bytes = cunest::bitboard_to_bytes(var.mask);

    for (int oy = 0; oy <= sh - var.height; oy += 5) {
        for (int ox = 0; ox <= sw - var.width; ++ox) {
            const bool fast = cunest::collides_bitboard(sheet, var.mask, ox, oy);
            const bool ref = cunest::collides_naive_bytes(sheet_bytes, sw, sh, part_bytes, var.width, var.height, ox, oy);
            check(fast == ref, "collides_bitboard mismatch against naive byte oracle");
            const int ov = cunest::overlap_count_bitboard(sheet, var.mask, ox, oy);
            check((ov > 0) == ref, "overlap_count_bitboard mismatch against naive byte oracle");
        }
    }
}

void test_stamp_and_defect_avoidance() {
    auto polys = cunest::make_kit_cnc_brackets();
    auto prep = cunest::prepare_parts(polys, 8, 1.0f, 1);

    cunest::Bitboard defects;
    defects.resize(384, 224);
    cunest::paint_circle(defects, 90, 100, 24, true);
    cunest::paint_circle(defects, 200, 80, 18, true);

    cunest::SolverConfig cfg;
    cfg.sheet_width = 384;
    cfg.sheet_height = 224;
    cfg.x_step = 2;
    cfg.y_step = 2;
    cfg.num_islands = 4;
    cfg.iterations = 12;
    cfg.seed = 7ULL;

    auto res = cunest::solve_nesting_cpu(prep, defects, cfg);
    check(res.stats.placed_count > 20, "expected most parts to be placed");

    cunest::Bitboard check_board;
    check_board.resize(cfg.sheet_width, cfg.sheet_height);
    check_board.words = defects.words;

    for (const auto& pl : res.placements) {
        if (!pl.placed) continue;
        const auto& mask = prep[pl.part_index].variants[pl.rotation_index].mask;
        check(!cunest::collides_bitboard(check_board, mask, pl.x, pl.y), "placed part overlapped defect or another part");
        cunest::stamp_bitboard(check_board, mask, pl.x, pl.y);
    }
}

void test_svg_roundtrip() {
    auto polys = cunest::make_kit_cnc_brackets();
    auto prep = cunest::prepare_parts(polys, 4, 1.0f, 1);
    cunest::Bitboard defects;
    defects.resize(384, 224);

    cunest::SolverConfig cfg;
    cfg.iterations = 4;
    cfg.num_islands = 2;
    auto res = cunest::solve_nesting_cpu(prep, defects, cfg);

    const std::string tmp_svg = "test_roundtrip.svg";
    check(cunest::export_packed_svg(tmp_svg, polys, prep, res, defects, 384, 224, 1.0f), "export_packed_svg failed");
    auto reloaded = cunest::load_polygons_from_svg(tmp_svg);
    check(static_cast<int>(reloaded.size()) == res.stats.placed_count, "reloaded svg polygon count mismatch");
    std::remove(tmp_svg.c_str());
}

}

int main() {
    test_bitboard_matches_naive_oracle();
    test_stamp_and_defect_avoidance();
    test_svg_roundtrip();
    std::printf("ALL BITBOARD AND SOLVER TESTS PASSED\n");
    return 0;
}
