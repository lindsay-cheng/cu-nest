#include "cunest/bitboard.hpp"
#include "cunest/solver.hpp"
#include "cunest/svg_io.hpp"

#include <SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kWinW = 1280;
constexpr int kWinH = 820;
constexpr int kSheetW = 384;
constexpr int kMinSheetH = 144;
constexpr int kMaxSheetH = 256;
constexpr int kNumRotations = 16;
constexpr int kKerfCells = 1;
constexpr float kScale = 1.0f;

const uint8_t* glyph5x7(char ch) {
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    static const uint8_t kSpace[7] = {0, 0, 0, 0, 0, 0, 0};
    static const uint8_t kDigits[10][7] = {
        {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},
        {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
        {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F},
        {0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E},
        {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},
        {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
        {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
        {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},
        {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},
    };
    static const uint8_t kAlpha[26][7] = {
        {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
        {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E},
        {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E},
        {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C},
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F},
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10},
        {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F},
        {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
        {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E},
        {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C},
        {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},
        {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F},
        {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11},
        {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11},
        {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
        {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10},
        {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D},
        {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11},
        {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},
        {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
        {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
        {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04},
        {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11},
        {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11},
        {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04},
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F},
    };
    static const uint8_t kColon[7] = {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00};
    static const uint8_t kDot[7] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06};
    static const uint8_t kSlash[7] = {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
    static const uint8_t kPercent[7] = {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03};
    static const uint8_t kDash[7] = {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
    static const uint8_t kPipe[7] = {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
    static const uint8_t kLBrack[7] = {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E};
    static const uint8_t kRBrack[7] = {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E};
    static const uint8_t kLParen[7] = {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02};
    static const uint8_t kRParen[7] = {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08};

    if (ch >= '0' && ch <= '9') return kDigits[ch - '0'];
    if (ch >= 'A' && ch <= 'Z') return kAlpha[ch - 'A'];
    if (ch == ':') return kColon;
    if (ch == '.') return kDot;
    if (ch == '/') return kSlash;
    if (ch == '%') return kPercent;
    if (ch == '-') return kDash;
    if (ch == '|') return kPipe;
    if (ch == '[') return kLBrack;
    if (ch == ']') return kRBrack;
    if (ch == '(') return kLParen;
    if (ch == ')') return kRParen;
    return kSpace;
}

void draw_text(SDL_Renderer* ren, int x, int y, int scale, const std::string& text, SDL_Color col) {
    SDL_SetRenderDrawColor(ren, col.r, col.g, col.b, col.a);
    int cx = x;
    for (char ch : text) {
        const uint8_t* g = glyph5x7(ch);
        for (int row = 0; row < 7; ++row) {
            for (int bit = 0; bit < 5; ++bit) {
                if ((g[row] >> (4 - bit)) & 1U) {
                    SDL_Rect r{cx + bit * scale, y + row * scale, scale, scale};
                    SDL_RenderFillRect(ren, &r);
                }
            }
        }
        cx += 6 * scale;
    }
}

struct SharedState {
    std::mutex mtx;
    std::vector<cunest::Polygon> polys;
    std::vector<cunest::PreparedPart> prepared;
    cunest::Bitboard defects;
    cunest::NestResult best;
    int sheet_h = 224;
    int kit_id = 1;
    std::string status_msg = "READY";
    uint64_t generation = 1;
};

void load_kit(SharedState& st, int kit_id, const std::string& custom_svg) {
    std::lock_guard<std::mutex> lock(st.mtx);
    st.kit_id = kit_id;
    if (!custom_svg.empty() && kit_id == 0) {
        st.polys = cunest::load_polygons_from_svg(custom_svg);
        if (st.polys.empty()) {
            st.polys = cunest::make_kit_cnc_brackets();
        }
    } else if (kit_id == 1) {
        st.polys = cunest::make_kit_cnc_brackets();
    } else if (kit_id == 2) {
        st.polys = cunest::make_kit_crystallography();
    } else {
        st.polys = cunest::make_kit_workshop_dense();
    }
    st.prepared = cunest::prepare_parts(st.polys, kNumRotations, kScale, kKerfCells);
    st.defects.resize(kSheetW, st.sheet_h);
    st.best = {};
    st.best.stats.total_parts = static_cast<int>(st.polys.size());
    st.generation++;
}

}

int main(int argc, char** argv) {
    std::string custom_svg;
    if (argc > 1) {
        custom_svg = argv[1];
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* win = SDL_CreateWindow(
        "cu-nest | Interactive Bitboard Polygon Nester",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        kWinW,
        kWinH,
        SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!win) {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    SDL_Renderer* ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) {
        ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE);
    }

    SharedState st;
    load_kit(st, custom_svg.empty() ? 1 : 0, custom_svg);

    std::atomic<bool> running{true};
    std::atomic<bool> paused{false};

    std::thread worker([&]() {
        uint64_t seed_counter = 1;
        uint64_t seen_gen = 0;
        double best_obj = 1e18;
        uint64_t total_iters = 0;
        uint64_t total_evals = 0;
        auto gen_start = std::chrono::steady_clock::now();

        while (running.load()) {
            if (paused.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }

            std::vector<cunest::PreparedPart> parts_copy;
            cunest::Bitboard defects_copy;
            int sh = 224;
            uint64_t cur_gen = 0;
            {
                std::lock_guard<std::mutex> lock(st.mtx);
                cur_gen = st.generation;
                parts_copy = st.prepared;
                defects_copy = st.defects;
                sh = st.sheet_h;
            }

            if (cur_gen != seen_gen) {
                seen_gen = cur_gen;
                best_obj = 1e18;
                total_iters = 0;
                total_evals = 0;
                gen_start = std::chrono::steady_clock::now();
            }

            cunest::SolverConfig cfg;
            cfg.sheet_width = kSheetW;
            cfg.sheet_height = sh;
            cfg.x_step = 2;
            cfg.y_step = 2;
            cfg.num_islands = 4;
            cfg.iterations = 8;
            cfg.seed = 1000ULL + seed_counter++ * 7919ULL;

            cunest::NestResult cand = cunest::solve_nesting(parts_copy, defects_copy, cfg);
            total_iters += cand.stats.iterations;
            total_evals += cand.stats.evals_total;

            const double cand_obj =
                static_cast<double>(cand.stats.total_parts - cand.stats.placed_count) * static_cast<double>(kSheetW * 4) +
                static_cast<double>(cand.stats.used_width) - cand.stats.utilization * 10.0;

            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - gen_start).count();

            std::lock_guard<std::mutex> lock(st.mtx);
            if (st.generation == cur_gen) {
                if (cand_obj < best_obj) {
                    best_obj = cand_obj;
                    st.best = cand;
                }
                st.best.stats.iterations = total_iters;
                st.best.stats.evals_total = total_evals;
                st.best.stats.evals_per_sec = (sec > 1e-4) ? (static_cast<double>(total_evals) / sec) : cand.stats.evals_per_sec;
            }
        }
    });

    SDL_Texture* sheet_tex = SDL_CreateTexture(
        ren, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, kSheetW, kMaxSheetH);
    std::vector<uint32_t> pixels(static_cast<size_t>(kSheetW) * kMaxSheetH, 0xFF1A1D22);

    bool painting = false;
    bool erasing = false;
    int brush_radius = 12;

    auto screen_to_sheet = [&](int mx, int my, const SDL_Rect& dst, int sh, int& sx, int& sy) -> bool {
        if (mx < dst.x || my < dst.y || mx >= dst.x + dst.w || my >= dst.y + dst.h) {
            return false;
        }
        sx = (mx - dst.x) * kSheetW / dst.w;
        sy = (my - dst.y) * sh / dst.h;
        return true;
    };

    while (running.load()) {
        int out_w = kWinW;
        int out_h = kWinH;
        SDL_GetRendererOutputSize(ren, &out_w, &out_h);
        const float dpi = static_cast<float>(out_w) / static_cast<float>(kWinW);

        int cur_sh = 224;
        {
            std::lock_guard<std::mutex> lock(st.mtx);
            cur_sh = st.sheet_h;
        }

        const int top_bar = static_cast<int>(68 * dpi);
        const int bot_bar = static_cast<int>(44 * dpi);
        const int pad = static_cast<int>(28 * dpi);
        const int avail_w = out_w - 2 * pad;
        const int avail_h = out_h - top_bar - bot_bar - 2 * pad;
        const float scale_x = static_cast<float>(avail_w) / static_cast<float>(kSheetW);
        const float scale_y = static_cast<float>(avail_h) / static_cast<float>(cur_sh);
        const float view_s = std::min(scale_x, scale_y);
        SDL_Rect dst;
        dst.w = static_cast<int>(kSheetW * view_s);
        dst.h = static_cast<int>(cur_sh * view_s);
        dst.x = (out_w - dst.w) / 2;
        dst.y = top_bar + pad + (avail_h - dst.h) / 2;

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) {
                running.store(false);
            } else if (ev.type == SDL_KEYDOWN) {
                const SDL_Keycode key = ev.key.keysym.sym;
                if (key == SDLK_ESCAPE || key == SDLK_q) {
                    running.store(false);
                } else if (key == SDLK_SPACE) {
                    paused.store(!paused.load());
                } else if (key == SDLK_1) {
                    load_kit(st, 1, custom_svg);
                } else if (key == SDLK_2) {
                    load_kit(st, 2, custom_svg);
                } else if (key == SDLK_3) {
                    load_kit(st, 3, custom_svg);
                } else if (key == SDLK_r) {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    st.defects.clear();
                    st.best = {};
                    st.best.stats.total_parts = static_cast<int>(st.polys.size());
                    st.status_msg = "CLEARED DEFECTS";
                    st.generation++;
                } else if (key == SDLK_LEFTBRACKET) {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    st.sheet_h = std::max(kMinSheetH, st.sheet_h - 16);
                    st.defects.resize(kSheetW, st.sheet_h);
                    st.generation++;
                } else if (key == SDLK_RIGHTBRACKET) {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    st.sheet_h = std::min(kMaxSheetH, st.sheet_h + 16);
                    st.defects.resize(kSheetW, st.sheet_h);
                    st.generation++;
                } else if (key == SDLK_e) {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    const bool ok = cunest::export_packed_svg(
                        "packed_output.svg", st.polys, st.prepared, st.best, st.defects, kSheetW, st.sheet_h, kScale);
                    st.status_msg = ok ? "EXPORTED PACKED_OUTPUT.SVG" : "EXPORT FAILED";
                }
            } else if (ev.type == SDL_MOUSEBUTTONDOWN) {
                if (ev.button.button == SDL_BUTTON_LEFT) painting = true;
                if (ev.button.button == SDL_BUTTON_RIGHT) erasing = true;
            } else if (ev.type == SDL_MOUSEBUTTONUP) {
                if (ev.button.button == SDL_BUTTON_LEFT) painting = false;
                if (ev.button.button == SDL_BUTTON_RIGHT) erasing = false;
            }
        }

        if (painting || erasing) {
            int mx = 0, my = 0;
            SDL_GetMouseState(&mx, &my);
            int sx = 0, sy = 0;
            if (screen_to_sheet(static_cast<int>(mx * dpi), static_cast<int>(my * dpi), dst, cur_sh, sx, sy)) {
                std::lock_guard<std::mutex> lock(st.mtx);
                cunest::paint_circle(st.defects, sx, sy, brush_radius, painting);
                st.status_msg = painting ? "DEFECT PAINTED - REPACKING" : "DEFECT ERASED - REPACKING";
                st.generation++;
            }
        }

        cunest::NestResult snap_res;
        cunest::Bitboard snap_defects;
        std::vector<cunest::Polygon> snap_polys;
        std::vector<cunest::PreparedPart> snap_prep;
        std::string snap_msg;
        int snap_kit = 1;
        {
            std::lock_guard<std::mutex> lock(st.mtx);
            snap_res = st.best;
            snap_defects = st.defects;
            snap_polys = st.polys;
            snap_prep = st.prepared;
            snap_msg = st.status_msg;
            snap_kit = st.kit_id;
            cur_sh = st.sheet_h;
        }

        for (int y = 0; y < cur_sh; ++y) {
            uint32_t* row = pixels.data() + static_cast<size_t>(y) * kSheetW;
            const bool gy = (y % 16) == 0;
            for (int x = 0; x < kSheetW; ++x) {
                const bool gx = (x % 16) == 0;
                row[x] = (gx || gy) ? 0xFF252A32U : 0xFF1B1E24U;
            }
        }

        for (const auto& pl : snap_res.placements) {
            if (!pl.placed || pl.part_index < 0 || static_cast<size_t>(pl.part_index) >= snap_prep.size()) continue;
            const auto& var = snap_prep[pl.part_index].variants[pl.rotation_index];
            const auto col = snap_polys[pl.part_index].color;
            const uint32_t fill = 0xFF000000U | (uint32_t(col.r) << 16) | (uint32_t(col.g) << 8) | uint32_t(col.b);
            const uint32_t edge = 0xFF000000U |
                                  (uint32_t(col.r * 0.45f) << 16) |
                                  (uint32_t(col.g * 0.45f) << 8) |
                                  uint32_t(col.b * 0.45f);
            for (int py = 0; py < var.height; ++py) {
                const int sy = pl.y + py;
                if (sy < 0 || sy >= cur_sh) continue;
                uint32_t* row = pixels.data() + static_cast<size_t>(sy) * kSheetW;
                for (int px = 0; px < var.width; ++px) {
                    if (!var.mask.get(px, py)) continue;
                    const int sx = pl.x + px;
                    if (sx < 0 || sx >= kSheetW) continue;
                    const bool is_edge = (!var.mask.get(px - 1, py) || !var.mask.get(px + 1, py) ||
                                          !var.mask.get(px, py - 1) || !var.mask.get(px, py + 1));
                    row[sx] = is_edge ? edge : fill;
                }
            }
        }

        if (snap_defects.width == kSheetW && snap_defects.height == cur_sh) {
            for (int y = 0; y < cur_sh; ++y) {
                uint32_t* row = pixels.data() + static_cast<size_t>(y) * kSheetW;
                for (int x = 0; x < kSheetW; ++x) {
                    if (snap_defects.get(x, y)) {
                        const bool stripe = (((x + y) / 3) % 2) == 0;
                        row[x] = stripe ? 0xFFD9383AU : 0xFF8C2024U;
                    }
                }
            }
        }

        if (snap_res.stats.used_width > 0 && snap_res.stats.used_width < kSheetW) {
            for (int y = 0; y < cur_sh; ++y) {
                pixels[static_cast<size_t>(y) * kSheetW + snap_res.stats.used_width] = 0xFFF5C451U;
            }
        }

        SDL_Rect src{0, 0, kSheetW, cur_sh};
        SDL_UpdateTexture(sheet_tex, &src, pixels.data(), kSheetW * static_cast<int>(sizeof(uint32_t)));

        SDL_SetRenderDrawColor(ren, 14, 16, 20, 255);
        SDL_RenderClear(ren);

        SDL_SetRenderDrawColor(ren, 22, 25, 31, 255);
        SDL_Rect header_rect{0, 0, out_w, top_bar};
        SDL_RenderFillRect(ren, &header_rect);

        char hud1[256];
        std::snprintf(
            hud1, sizeof(hud1),
            "CU-NEST  |  UTIL: %.1f%%  |  PLACED: %d/%d  |  USED W: %d/%d  |  OVERLAPS: %d",
            snap_res.stats.utilization * 100.0,
            snap_res.stats.placed_count,
            snap_res.stats.total_parts,
            snap_res.stats.used_width,
            kSheetW,
            snap_res.stats.overlap_cells);

        char hud2[256];
        std::snprintf(
            hud2, sizeof(hud2),
            "BACKEND: %s  |  EVALS/S: %.2fM  |  ITERS: %llu  |  KIT: %d  |  %s",
            snap_res.stats.backend.c_str(),
            snap_res.stats.evals_per_sec / 1e6,
            static_cast<unsigned long long>(snap_res.stats.iterations),
            snap_kit,
            paused.load() ? "PAUSED" : snap_msg.c_str());

        const int ts = std::max(2, static_cast<int>(2 * dpi));
        draw_text(ren, static_cast<int>(24 * dpi), static_cast<int>(14 * dpi), ts, hud1, {236, 240, 245, 255});
        draw_text(ren, static_cast<int>(24 * dpi), static_cast<int>(38 * dpi), ts, hud2, {148, 163, 184, 255});

        SDL_RenderCopy(ren, sheet_tex, &src, &dst);
        SDL_SetRenderDrawColor(ren, 96, 108, 124, 255);
        SDL_RenderDrawRect(ren, &dst);

        SDL_SetRenderDrawColor(ren, 22, 25, 31, 255);
        SDL_Rect footer_rect{0, out_h - bot_bar, out_w, bot_bar};
        SDL_RenderFillRect(ren, &footer_rect);

        draw_text(
            ren,
            static_cast<int>(24 * dpi),
            out_h - bot_bar + static_cast<int>(14 * dpi),
            ts,
            "LMB: PAINT DEFECT  |  RMB: ERASE  |  1-3: KITS  |  [/]: HEIGHT  |  SPACE: PAUSE  |  R: RESET  |  E: EXPORT SVG",
            {170, 182, 198, 255});

        SDL_RenderPresent(ren);
    }

    worker.join();
    SDL_DestroyTexture(sheet_tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
