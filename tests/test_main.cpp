#include "cunest/bitboard.hpp"
#include "cunest/engine.hpp"
#include "cunest/esicup.hpp"
#include "cunest/geometry.hpp"
#include "cunest/kits.hpp"
#include "cunest/solver.hpp"
#include "cunest/svg_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace cunest;

int g_checks = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

struct ByteSheet {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> cells;

    uint8_t at(int x, int y) const { return cells[static_cast<size_t>(y) * w + x]; }
    uint8_t& at(int x, int y) { return cells[static_cast<size_t>(y) * w + x]; }
};

ByteSheet bytes_of(const Bitboard& b) {
    return {b.width, b.height, bitboard_to_bytes(b)};
}

bool naive_collides(const ByteSheet& sheet, const ByteSheet& part, int ox, int oy) {
    if (ox < 0 || oy < 0 || ox + part.w > sheet.w || oy + part.h > sheet.h) {
        return true;
    }
    for (int y = 0; y < part.h; ++y) {
        for (int x = 0; x < part.w; ++x) {
            if (part.at(x, y) && sheet.at(ox + x, oy + y)) {
                return true;
            }
        }
    }
    return false;
}

int naive_overlap(const ByteSheet& sheet, const ByteSheet& part, int ox, int oy) {
    int n = 0;
    for (int y = 0; y < part.h; ++y) {
        for (int x = 0; x < part.w; ++x) {
            n += (part.at(x, y) && sheet.at(ox + x, oy + y)) ? 1 : 0;
        }
    }
    return n;
}

Bitboard random_sheet(std::mt19937& rng, int w, int h, int dots) {
    Bitboard b;
    b.resize(w, h);
    for (int i = 0; i < dots; ++i) {
        b.set(static_cast<int>(rng() % static_cast<unsigned>(w)), static_cast<int>(rng() % static_cast<unsigned>(h)));
    }
    paint_circle(b, w / 3, h / 2, 9, true);
    paint_circle(b, 2 * w / 3, h / 3, 7, true);
    return b;
}

void test_collision_matches_oracle() {
    std::mt19937 rng(1337);
    const auto polys = make_kit_crystallography();
    for (int trial = 0; trial < 4; ++trial) {
        const Bitboard sheet = random_sheet(rng, 200 + trial * 37, 96, 500);
        const ByteSheet sb = bytes_of(sheet);
        const PartVariant var = rasterize_polygon(polys[static_cast<size_t>(trial * 7) % polys.size()], 0, 0.3f + trial, 1.0f, trial % 2);
        const ByteSheet pb = bytes_of(var.mask);
        std::vector<PreparedPart> one(1);
        one[0].variants.push_back(var);
        one[0].area_cells = var.area_cells;
        const FlatProblem fp = flatten_problem(one, sheet, sheet.width, sheet.height, 1, 1);
        const kern::ProblemView pv = fp.view();
        for (int oy = 0; oy + var.height <= sheet.height; oy += 3) {
            for (int ox = 0; ox + var.width <= sheet.width; ++ox) {
                const bool ref = naive_collides(sb, pb, ox, oy);
                check(collides_bitboard(sheet, var.mask, ox, oy) == ref, "collides_bitboard vs uint8 oracle");
                check(kern::collides(fp.defects.data(), pv.sheet_wpr, fp.variants[0], fp.words.data(), ox, oy) == ref,
                      "kernel collides vs uint8 oracle");
                const int ov = naive_overlap(sb, pb, ox, oy);
                check(overlap_count_bitboard(sheet, var.mask, ox, oy) == ov, "overlap_count_bitboard vs uint8 oracle");
                check(kern::overlap_cells(fp.defects.data(), pv.sheet_wpr, fp.variants[0], fp.words.data(), ox, oy) == ov,
                      "kernel overlap_cells vs uint8 oracle");
            }
        }
    }
}

void test_rasterizer_is_conservative_and_tight() {
    std::vector<Polygon> polys = make_kit_cnc_brackets();
    const auto crystal = make_kit_crystallography();
    polys.insert(polys.end(), crystal.begin(), crystal.end());
    Polygon holed;
    holed.vertices = {{0, 0}, {30, 0}, {30, 20}, {0, 20}};
    holed.holes.push_back({{8, 5}, {22, 5}, {22, 15}, {8, 15}});
    polys.push_back(holed);
    for (size_t i = 0; i < polys.size(); i += 3) {
        for (int r = 0; r < 5; ++r) {
            const float angle = 0.37f * static_cast<float>(r);
            const PartVariant v = rasterize_polygon(polys[i], r, angle, 1.3f, 0);
            const PlacedShape s = place_shape(v, 0.0, 0.0);
            for (double y = 0.05; y < v.height; y += 0.1) {
                for (double x = 0.05; x < v.width; x += 0.1) {
                    if (point_in_shape(s, x, y) && boundary_distance(s, x, y) > 1e-3) {
                        check(v.mask.get(static_cast<int>(x), static_cast<int>(y)), "interior point not covered by raster");
                    }
                }
            }
            for (int cy = 0; cy < v.height; ++cy) {
                for (int cx = 0; cx < v.width; ++cx) {
                    if (!v.mask.get(cx, cy)) {
                        continue;
                    }
                    const PlacedShape cell = box_shape(cx - 1e-3, cy - 1e-3, cx + 1 + 1e-3, cy + 1 + 1e-3);
                    bool touches = point_in_shape(s, cx + 0.5, cy + 0.5);
                    for (double y = cy; !touches && y <= cy + 1.0; y += 0.125) {
                        for (double x = cx; !touches && x <= cx + 1.0; x += 0.125) {
                            touches = point_in_shape(s, x, y) || boundary_distance(s, x, y) < 2e-3;
                        }
                    }
                    if (!touches) {
                        for (const auto& ring : s.rings) {
                            for (const auto& p : ring) {
                                touches = touches || point_in_shape(cell, p.x, p.y);
                            }
                        }
                    }
                    check(touches, "raster cell set without touching the polygon");
                }
            }
            if (polys[i].holes.empty() == false) {
                check(!v.mask.get(v.width / 2, v.height / 2), "hole interior should stay empty");
            }
        }
    }
}

struct NaiveResult {
    std::vector<Placement> placements;
    int64_t energy = 0;
};

NaiveResult naive_decode(const FlatProblem& fp, const std::vector<PreparedPart>& parts, const std::vector<int>& order, const std::vector<int>& genes) {
    ByteSheet sheet{fp.sheet_w, fp.sheet_h, std::vector<uint8_t>(static_cast<size_t>(fp.sheet_w) * fp.sheet_h)};
    for (int y = 0; y < fp.sheet_h; ++y) {
        for (int x = 0; x < fp.sheet_w; ++x) {
            sheet.at(x, y) = static_cast<uint8_t>((fp.defects[static_cast<size_t>(y) * fp.sheet_wpr + (x >> 6)] >> (x & 63)) & 1ULL);
        }
    }
    NaiveResult out;
    out.placements.resize(parts.size());
    kern::Layout lay{0, 0, 0, 0ULL};
    for (int p : order) {
        const int g = genes[static_cast<size_t>(p)];
        const int r0 = g < 0 ? 0 : g;
        const int r1 = g < 0 ? static_cast<int>(parts[static_cast<size_t>(p)].variants.size()) : g + 1;
        uint64_t best = kern::kNoKey;
        int bx = 0;
        int by = 0;
        int br = 0;
        for (int r = r0; r < r1; ++r) {
            const auto& var = parts[static_cast<size_t>(p)].variants[static_cast<size_t>(r)];
            const ByteSheet pb = bytes_of(var.mask);
            for (int x = 0; x + var.width <= fp.sheet_w; x += fp.x_step) {
                for (int y = 0; y + var.height <= fp.sheet_h; y += fp.y_step) {
                    if (!naive_collides(sheet, pb, x, y)) {
                        const uint64_t key = kern::make_key(lay.used, x + var.width, y, r - r0, fp.sheet_w, fp.sheet_h);
                        if (key < best) {
                            best = key;
                            bx = x;
                            by = y;
                            br = r;
                        }
                        break;
                    }
                }
            }
        }
        if (best == kern::kNoKey) {
            out.placements[static_cast<size_t>(p)] = Placement{p, 0, 0, 0, false, 0.0, 0.0};
            continue;
        }
        const auto& var = parts[static_cast<size_t>(p)].variants[static_cast<size_t>(br)];
        for (int y = 0; y < var.height; ++y) {
            for (int x = 0; x < var.width; ++x) {
                if (var.mask.get(x, y)) {
                    sheet.at(bx + x, by + y) = 1;
                }
            }
        }
        lay.used = std::max(lay.used, bx + var.width);
        lay.placed += 1;
        lay.area += var.area_cells;
        lay.area_right += static_cast<uint64_t>(var.area_cells) * static_cast<uint64_t>(bx + var.width);
        out.placements[static_cast<size_t>(p)] = Placement{p, br, bx, by, true, static_cast<double>(bx), static_cast<double>(by)};
    }
    out.energy = kern::layout_energy(lay, fp.num_parts, fp.sheet_w);
    return out;
}

void same_placements(const std::vector<Placement>& a, const std::vector<Placement>& b, const std::string& what) {
    check(a.size() == b.size(), what + ": placement count");
    for (size_t i = 0; i < a.size(); ++i) {
        check(a[i].placed == b[i].placed, what + ": placed flag");
        if (a[i].placed) {
            check(a[i].rotation_index == b[i].rotation_index && a[i].x == b[i].x && a[i].y == b[i].y, what + ": placement");
        }
    }
}

void random_orders(const FlatProblem& fp, int count, uint64_t seed, std::vector<int>& orders, std::vector<int>& genes) {
    const size_t n = static_cast<size_t>(fp.num_parts);
    orders.assign(static_cast<size_t>(count) * n, 0);
    genes.assign(static_cast<size_t>(count) * n, -1);
    const std::vector<int> base = initial_order(fp);
    kern::Rng rng{seed};
    for (int b = 0; b < count; ++b) {
        std::copy(base.begin(), base.end(), orders.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b) * n));
        for (int k = 0; k < 3 * b; ++k) {
            kern::mutate(orders.data() + static_cast<size_t>(b) * n, genes.data() + static_cast<size_t>(b) * n, fp.num_parts, fp.var_count.data(), rng);
        }
    }
}

void test_decoder_matches_naive_oracle() {
    const auto polys = make_kit_workshop_dense();
    std::vector<Polygon> subset(polys.begin(), polys.begin() + 26);
    const auto prep = prepare_parts(subset, 6, 0.8f, 1);
    Bitboard defects;
    defects.resize(200, 96);
    paint_circle(defects, 60, 40, 12, true);
    paint_circle(defects, 130, 70, 9, true);
    for (int step = 1; step <= 2; ++step) {
        const FlatProblem fp = flatten_problem(prep, defects, 200, 96, step, step);
        std::vector<int> orders;
        std::vector<int> genes;
        random_orders(fp, 6, 99 + static_cast<uint64_t>(step), orders, genes);
        const size_t n = static_cast<size_t>(fp.num_parts);
        std::vector<uint64_t> sheet(fp.sheet_words());
        std::vector<uint16_t> runs(static_cast<size_t>(fp.sheet_w));
        for (int b = 0; b < 6; ++b) {
            const std::vector<int> ord(orders.begin() + static_cast<ptrdiff_t>(b * n), orders.begin() + static_cast<ptrdiff_t>((b + 1) * n));
            const std::vector<int> gen(genes.begin() + static_cast<ptrdiff_t>(b * n), genes.begin() + static_cast<ptrdiff_t>((b + 1) * n));
            const NaiveResult ref = naive_decode(fp, prep, ord, gen);
            for (int block : {kern::kMinBlock, 2 * kern::kMinBlock, kern::kMaxBlock}) {
                FlatProblem fb = fp;
                fb.block = block;
                std::vector<Placement> got(n);
                uint64_t evals = 0;
                const int64_t e = decode_layout(fb.view(), ord.data(), gen.data(), 0, nullptr, nullptr, sheet.data(), runs.data(), got.data(), evals);
                check(e == ref.energy, "bitboard decoder energy matches uint8 oracle at every block size");
                same_placements(got, ref.placements, "bitboard decoder vs uint8 oracle at every block size");
            }
        }
    }
}

void test_checkpoint_resume_matches_full_decode() {
    const auto prep = prepare_parts(make_kit_cnc_brackets(), 8, 1.0f, 1);
    Bitboard defects;
    defects.resize(384, 224);
    paint_circle(defects, 150, 100, 20, true);
    const FlatProblem fp = flatten_problem(prep, defects, 384, 224, 1, 1);
    const kern::ProblemView pv = fp.view();
    const size_t n = static_cast<size_t>(fp.num_parts);
    check(fp.num_ck > 0, "problem should have checkpoints");
    std::vector<uint64_t> ck_sheets(fp.ck_entries() * fp.sheet_words());
    std::vector<uint16_t> ck_runs(fp.ck_entries() * static_cast<size_t>(fp.sheet_w));
    std::vector<kern::Layout> ck_lay(fp.ck_entries());
    const kern::CkStore ck{ck_sheets.data(), ck_runs.data(), ck_lay.data()};
    std::vector<uint8_t> owner(static_cast<size_t>(fp.num_ck + 1), 0);
    std::vector<uint64_t> sheet(fp.sheet_words());
    std::vector<uint16_t> runs(static_cast<size_t>(fp.sheet_w));
    std::vector<int> cur = initial_order(fp);
    std::vector<int> cur_g(n, -1);
    uint64_t evals = 0;
    decode_layout(pv, cur.data(), cur_g.data(), 0, &ck, owner.data(), sheet.data(), runs.data(), nullptr, evals);
    kern::commit_checkpoints(pv, 0, owner.data());
    kern::Rng rng{2024};
    for (int it = 0; it < 40; ++it) {
        std::vector<int> cand = cur;
        std::vector<int> cand_g = cur_g;
        const int k0 = kern::mutate(cand.data(), cand_g.data(), fp.num_parts, pv.var_count, rng);
        std::vector<Placement> a(n);
        std::vector<Placement> b(n);
        const int64_t inc = decode_layout(pv, cand.data(), cand_g.data(), k0, &ck, owner.data(), sheet.data(), runs.data(), a.data(), evals);
        const int64_t full = decode_layout(pv, cand.data(), cand_g.data(), 0, nullptr, nullptr, sheet.data(), runs.data(), b.data(), evals);
        check(inc == full, "checkpoint resume energy equals full decode");
        for (size_t i = 0; i < n; ++i) {
            const int pos = static_cast<int>(std::find(cand.begin(), cand.end(), static_cast<int>(i)) - cand.begin());
            if (pos >= kern::resume_checkpoint(pv, k0) * pv.ck_every) {
                check(a[i].placed == b[i].placed && a[i].x == b[i].x && a[i].y == b[i].y, "resumed placements equal full decode");
            }
        }
        if ((rng.next() & 1ULL) == 0ULL) {
            kern::commit_checkpoints(pv, k0, owner.data());
            cur = cand;
            cur_g = cand_g;
        }
    }
}

bool same_state(const EngineState& a, const EngineState& b) {
    return a.orders == b.orders && a.genes == b.genes && a.energy == b.energy && a.best_orders == b.best_orders &&
           a.best_genes == b.best_genes && a.best_energy == b.best_energy && a.slot_state == b.slot_state &&
           a.slot_rng == b.slot_rng && a.island_rng == b.island_rng && a.owner == b.owner;
}

void test_engine_is_deterministic_across_thread_counts() {
    const auto prep = prepare_parts(make_kit_crystallography(), 8, 0.9f, 1);
    Bitboard defects;
    defects.resize(320, 192);
    paint_circle(defects, 100, 90, 18, true);
    const FlatProblem fp = flatten_problem(prep, defects, 320, 192, 1, 1);
    EngineConfig cfg;
    cfg.islands = 2;
    cfg.replicas = 4;
    cfg.steps_per_epoch = 3;
    cfg.seed = 77;
    cfg.threads = 1;
    auto a = make_cpu_engine(fp, cfg);
    cfg.threads = 7;
    auto b = make_cpu_engine(fp, cfg);
    a->run(3);
    b->run(2);
    b->run(1);
    check(same_state(a->snapshot(), b->snapshot()), "cpu engine state independent of thread count and run splitting");
    check(a->counters().evals == b->counters().evals, "cpu engine eval counts independent of threads");
    std::vector<int> order;
    std::vector<int> genes;
    a->best_state(order, genes);
    const NestResult res = decode_result(fp, prep, order, genes);
    check(res.stats.energy == a->best_energy(), "best energy reproduces from a cold decode");
}

int verify_all(const std::vector<PreparedPart>& prep, NestResult& res, const Bitboard& defects, int w, int h, bool compact) {
    GeometryReport g = verify_layout(prep, res, defects, w, h, 1e-3);
    int bad = g.overlapping_pairs + g.out_of_sheet + g.defect_hits + g.bitboard_overlap_cells;
    if (compact) {
        compact_layout(prep, res, defects, w, h, 2, 2e-3);
        g = verify_layout(prep, res, defects, w, h, 1e-3);
        bad += g.overlapping_pairs + g.out_of_sheet + g.defect_hits;
    }
    return bad;
}

void test_kits_and_defects_have_zero_overlaps() {
    const std::vector<std::vector<Polygon>> kits = {make_kit_cnc_brackets(), make_kit_crystallography(), make_kit_workshop_dense()};
    std::mt19937 rng(5);
    for (size_t k = 0; k < kits.size(); ++k) {
        const auto prep = prepare_parts(kits[k], 16, 1.0f, 1);
        for (int scenario = 0; scenario < 3; ++scenario) {
            Bitboard defects;
            defects.resize(384, 224);
            for (int d = 0; d < scenario * 3; ++d) {
                paint_circle(defects, static_cast<int>(rng() % 384), static_cast<int>(rng() % 224), 6 + static_cast<int>(rng() % 20), true);
            }
            SolverConfig cfg;
            cfg.islands = 2;
            cfg.replicas = 4;
            cfg.epochs = 2;
            cfg.steps_per_epoch = 2;
            cfg.seed = 11 + scenario;
            cfg.use_cuda = false;
            NestResult res = solve_nesting(prep, defects, cfg);
            check(res.stats.placed_count > res.stats.total_parts / 2, "kit should place most parts");
            check(verify_all(prep, res, defects, 384, 224, true) == 0, "kit layout has zero overlaps (bitboard + exact geometry)");
        }
    }
}

void test_esicup_instances() {
    struct Expect {
        const char* name;
        int parts;
        double height;
    };
    const std::vector<Expect> expect = {
        {"albano", 24, 4900.0}, {"blaz1", 28, 15.0015}, {"dagli", 30, 60.0}, {"fu", 12, 38.0038},
        {"jakobs1", 25, 40.004}, {"jakobs2", 25, 70.007}, {"mao", 20, 2550.0}, {"marques", 24, 104.0},
        {"shapes0", 43, 40.004}, {"shapes1", 43, 40.004}, {"shirts", 99, 40.0}, {"swim", 48, 5752.0},
        {"trousers", 64, 79.0},
    };
    for (const auto& e : expect) {
        const Instance inst = load_esicup_json(esicup_path(e.name));
        check(static_cast<int>(inst.parts.size()) == e.parts, std::string("esicup part count ") + e.name);
        check(std::abs(inst.strip_height - e.height) < 1e-6, std::string("esicup strip height ") + e.name);
        check(inst.total_area > 0.0, std::string("esicup area ") + e.name);
        const StripPlan plan = plan_strip(inst, 96, 1.8, 40 * 1024);
        const auto prep = prepare_parts(inst.parts, 1, plan.scale, 0);
        Bitboard defects;
        defects.resize(plan.sheet_w, plan.sheet_h);
        SolverConfig cfg;
        cfg.sheet_width = plan.sheet_w;
        cfg.sheet_height = plan.sheet_h;
        cfg.islands = 1;
        cfg.replicas = 4;
        cfg.epochs = 1;
        cfg.steps_per_epoch = 2;
        cfg.use_cuda = false;
        NestResult res = solve_nesting(prep, defects, cfg);
        check(res.stats.placed_count == e.parts, std::string("esicup all parts placed ") + e.name);
        check(verify_all(prep, res, defects, plan.sheet_w, plan.sheet_h, true) == 0, std::string("esicup zero overlaps ") + e.name);
    }
}

void test_svg_loading_and_roundtrip() {
    const std::string asset = std::string(CUNEST_TEST_ASSETS) + "/curves.svg";
    const auto polys = load_polygons_from_svg(asset);
    check(polys.size() == 6, "curves.svg should yield 6 parts, got " + std::to_string(polys.size()));
    std::vector<double> areas;
    int holes = 0;
    for (const auto& p : polys) {
        areas.push_back(polygon_area(p));
        holes += static_cast<int>(p.holes.size());
    }
    std::sort(areas.begin(), areas.end());
    check(holes == 1, "curves.svg should contain one hole");
    auto near = [&](double target, double tol) {
        return std::any_of(areas.begin(), areas.end(), [&](double a) { return std::abs(a - target) <= tol * target; });
    };
    const double px = 96.0 / 96.0;
    check(near(3.14159265 * 40 * 40 * px, 0.01), "circle area");
    check(near(3.14159265 * 50 * 25 * px, 0.01), "ellipse area");
    check(near(80.0 * 40.0 * px, 0.005), "rotated rect area");
    check(near((80.0 * 60.0 - 40.0 * 28.0) * px, 0.005), "scaled path with hole area");
    check(near(0.5 * 3.14159265 * 30 * 30 * px, 0.01), "arc half disc area");

    const auto prep = prepare_parts(make_kit_cnc_brackets(), 4, 1.0f, 1);
    Bitboard defects;
    defects.resize(384, 224);
    paint_circle(defects, 200, 100, 15, true);
    SolverConfig cfg;
    cfg.islands = 1;
    cfg.replicas = 2;
    cfg.epochs = 1;
    cfg.steps_per_epoch = 1;
    cfg.use_cuda = false;
    NestResult res = solve_nesting(prep, defects, cfg);
    compact_layout(prep, res, defects, 384, 224, 1, 2e-3);
    const std::string tmp = "cunest_roundtrip_test.svg";
    check(export_packed_svg(tmp, make_kit_cnc_brackets(), prep, res, defects, 384, 224, 1.0f), "svg export");
    const auto back = load_polygons_from_svg(tmp);
    check(static_cast<int>(back.size()) == res.stats.placed_count, "svg roundtrip part count");
    double a0 = 0.0;
    double a1 = 0.0;
    for (const auto& p : back) {
        a1 += polygon_area(p);
    }
    for (const auto& pl : res.placements) {
        if (pl.placed) {
            a0 += prep[static_cast<size_t>(pl.part_index)].area_exact;
        }
    }
    const double unit = 96.0 / 25.4;
    check(std::abs(a1 / (unit * unit) - a0) < 1e-3 * a0, "svg roundtrip preserves exact area");
    std::remove(tmp.c_str());
}

void test_cuda_parity() {
    if (!cuda_backend_available()) {
        std::printf("  cuda parity: skipped (no device)\n");
        return;
    }
    struct Case {
        std::vector<Polygon> polys;
        int rot;
        int w;
        int h;
        bool defects;
    };
    std::vector<Case> cases;
    cases.push_back({make_kit_cnc_brackets(), 8, 384, 224, true});
    std::vector<Polygon> small = make_kit_crystallography();
    small.resize(18);
    cases.push_back({small, 4, 200, 128, false});
    for (const auto& c : cases) {
        const auto prep = prepare_parts(c.polys, c.rot, 1.0f, 1);
        Bitboard defects;
        defects.resize(c.w, c.h);
        if (c.defects) {
            paint_circle(defects, c.w / 3, c.h / 2, 20, true);
            paint_circle(defects, 2 * c.w / 3, c.h / 4, 14, true);
        }
        FlatProblem fp = flatten_problem(prep, defects, c.w, c.h, 1, 1);
        check(cuda_problem_fits(fp), "parity case fits shared memory");
        check(cuda_resident_chains(fp) > 0, "occupancy query reports resident chains");
        std::vector<int> orders;
        std::vector<int> genes;
        random_orders(fp, 12, 5, orders, genes);
        std::vector<int64_t> ref_energies;
        for (int block : {kern::kMinBlock, 2 * kern::kMinBlock, kern::kMaxBlock}) {
            FlatProblem fb = fp;
            fb.block = block;
            const BatchDecode cpu = decode_batch_cpu(fb, orders, genes, 12, 4, true);
            const BatchDecode gpu = decode_batch_cuda(fb, orders, genes, 12, true);
            check(cpu.energies == gpu.energies, "cuda batch decode energies bit-exact vs cpu at every block size");
            check(cpu.evals == gpu.evals, "cuda batch decode eval counts identical to cpu at every block size");
            same_placements(cpu.placements, gpu.placements, "cuda batch decode placements at every block size");
            if (ref_energies.empty()) {
                ref_energies = cpu.energies;
            }
            check(cpu.energies == ref_energies, "block size never changes decoded energies");
        }
        if (&c == &cases.back()) {
            fp.block = kern::kMaxBlock;
        }

        EngineConfig cfg;
        cfg.islands = 2;
        cfg.replicas = 4;
        cfg.steps_per_epoch = 3;
        cfg.seed = 9;
        auto ce = make_cpu_engine(fp, cfg);
        auto ge = make_cuda_engine(fp, cfg);
        check(ge != nullptr, "cuda engine constructs");
        check(same_state(ce->snapshot(), ge->snapshot()), "cuda engine initial state matches cpu");
        ce->run(3);
        ge->run(3);
        check(same_state(ce->snapshot(), ge->snapshot()), "cuda parallel tempering state bit-exact vs cpu after 3 epochs");
        const EngineCounters cc = ce->counters();
        const EngineCounters gc = ge->counters();
        check(cc.evals == gc.evals && cc.decodes == gc.decodes, "cuda engine counters identical to cpu");
        check(cc.swaps_tried == gc.swaps_tried && cc.swaps_accepted == gc.swaps_accepted, "replica swap statistics identical");
        ge->set_defects(fp.defects);
        ce->set_defects(fp.defects);
        check(same_state(ce->snapshot(), ge->snapshot()), "cuda engine re-seed after defect edit matches cpu");
    }
}

void run(const char* name, const std::function<void()>& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  %-48s ok  %8.1f ms\n", name, ms);
}

}

int main() {
    std::printf("cu-nest tests | cuda: %s\n", cuda_backend_available() ? cuda_device_name().c_str() : "not available");
    run("bitboard collision vs uint8 oracle", test_collision_matches_oracle);
    run("conservative rasterizer coverage", test_rasterizer_is_conservative_and_tight);
    run("decoder vs naive uint8 BLF oracle", test_decoder_matches_naive_oracle);
    run("checkpoint resume vs full decode", test_checkpoint_resume_matches_full_decode);
    run("engine determinism across threads", test_engine_is_deterministic_across_thread_counts);
    run("kits and defects zero overlaps", test_kits_and_defects_have_zero_overlaps);
    run("esicup load and zero overlaps", test_esicup_instances);
    run("svg curves, transforms, holes, roundtrip", test_svg_loading_and_roundtrip);
    run("cuda parity vs cpu", test_cuda_parity);
    std::printf("ALL TESTS PASSED (%d checks)\n", g_checks);
    return 0;
}
