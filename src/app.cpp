#include "cunest/bitboard.hpp"
#include "cunest/engine.hpp"
#include "cunest/esicup.hpp"
#include "cunest/geometry.hpp"
#include "cunest/kits.hpp"
#include "cunest/solver.hpp"
#include "cunest/svg_io.hpp"

#include <SDL.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace cunest;

constexpr int kWinW = 1280;
constexpr int kWinH = 820;
constexpr int kKitSheetW = 384;
constexpr int kMinSheetH = 96;
constexpr int kMaxSheetH = 320;
constexpr int kKitRotations = 16;
constexpr int kKerfCells = 1;
constexpr int kEsicupRes = 160;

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
    static const uint8_t kPlus[7] = {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00};
    static const uint8_t kComma[7] = {0x00, 0x00, 0x00, 0x00, 0x06, 0x02, 0x04};
    static const uint8_t kUnder[7] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F};
    static const uint8_t kEq[7] = {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00};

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
    if (ch == '+') return kPlus;
    if (ch == ',') return kComma;
    if (ch == '_') return kUnder;
    if (ch == '=') return kEq;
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

int text_width(const std::string& text, int scale) {
    return static_cast<int>(text.size()) * 6 * scale - scale;
}

std::vector<std::string> split_segments(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        const size_t bar = text.find("  |  ", start);
        out.push_back(text.substr(start, bar == std::string::npos ? std::string::npos : bar - start));
        if (bar == std::string::npos) {
            break;
        }
        start = bar + 5;
    }
    return out;
}

std::vector<std::string> wrap_segments(const std::string& text, int scale, int max_w) {
    std::vector<std::string> lines;
    std::string cur;
    for (const auto& seg : split_segments(text)) {
        const std::string trial = cur.empty() ? seg : cur + "  |  " + seg;
        if (!cur.empty() && text_width(trial, scale) > max_w) {
            lines.push_back(cur);
            cur = seg;
        } else {
            cur = trial;
        }
    }
    if (!cur.empty()) {
        lines.push_back(cur);
    }
    return lines;
}

struct Layout {
    int scale = 2;
    std::vector<std::string> lines;
};

Layout fit_text(const std::string& text, int preferred, int max_w, int max_lines) {
    for (int s = preferred; s >= 1; --s) {
        Layout l{s, wrap_segments(text, s, max_w)};
        bool fits = static_cast<int>(l.lines.size()) <= max_lines;
        for (const auto& line : l.lines) {
            fits = fits && text_width(line, s) <= max_w;
        }
        if (fits) {
            return l;
        }
    }
    return {1, wrap_segments(text, 1, max_w)};
}

std::string upper(std::string s) {
    for (auto& c : s) {
        if (c >= 'a' && c <= 'z') {
            c = static_cast<char>(c - 'a' + 'A');
        }
    }
    return s;
}

std::string rate_text(double v) {
    char buf[32];
    if (v >= 1e9) {
        std::snprintf(buf, sizeof(buf), "%.2fG", v / 1e9);
    } else if (v >= 1e6) {
        std::snprintf(buf, sizeof(buf), "%.1fM", v / 1e6);
    } else if (v >= 1e3) {
        std::snprintf(buf, sizeof(buf), "%.1fK", v / 1e3);
    } else {
        std::snprintf(buf, sizeof(buf), "%.0f", v);
    }
    return buf;
}

struct Problem {
    std::string name;
    std::vector<Polygon> polys;
    std::vector<PreparedPart> prepared;
    int sheet_w = kKitSheetW;
    int sheet_h = 224;
    float scale = 1.0f;
    double unit_area = 0.0;
};

struct Snapshot {
    NestResult result;
    double decodes_per_sec = 0.0;
    double evals_per_sec = 0.0;
    std::string backend;
    uint64_t generation = 0;
};

struct Shared {
    std::mutex mtx;
    std::shared_ptr<const Problem> problem;
    Bitboard defects;
    uint64_t problem_gen = 1;
    uint64_t defect_gen = 1;
    bool want_cuda = false;
    std::shared_ptr<const Snapshot> snap;
    double cpu_rate = 0.0;
    double cuda_rate = 0.0;
    std::string status = "READY";
};

std::shared_ptr<Problem> make_kit_problem(int kit, int sheet_h) {
    auto p = std::make_shared<Problem>();
    if (kit == 1) {
        p->name = "CNC BRACKETS";
        p->polys = make_kit_cnc_brackets();
    } else if (kit == 2) {
        p->name = "CRYSTALLOGRAPHY";
        p->polys = make_kit_crystallography();
    } else {
        p->name = "WORKSHOP DENSE";
        p->polys = make_kit_workshop_dense();
    }
    p->sheet_h = sheet_h;
    p->prepared = prepare_parts(p->polys, kKitRotations, p->scale, kKerfCells);
    return p;
}

std::shared_ptr<Problem> make_esicup_problem(const std::string& path, const std::string& label, int res) {
    const Instance inst = load_esicup_json(path);
    const StripPlan plan = plan_strip(inst, res, 1.7, 40 * 1024);
    auto p = std::make_shared<Problem>();
    p->name = upper(label);
    p->polys = inst.parts;
    p->sheet_w = plan.sheet_w;
    p->sheet_h = plan.sheet_h;
    p->scale = plan.scale;
    p->unit_area = inst.total_area;
    p->prepared = prepare_parts(p->polys, 1, p->scale, 0);
    return p;
}

std::shared_ptr<Problem> make_svg_problem(const std::string& path, int sheet_h) {
    auto polys = load_polygons_from_svg(path);
    if (polys.empty()) {
        return nullptr;
    }
    auto p = std::make_shared<Problem>();
    const size_t slash = path.find_last_of("/\\");
    p->name = upper(path.substr(slash == std::string::npos ? 0 : slash + 1));
    p->polys = std::move(polys);
    p->sheet_h = sheet_h;
    p->scale = fit_scale_to_sheet(p->polys, p->sheet_w, p->sheet_h, 0.5);
    p->prepared = prepare_parts(p->polys, kKitRotations, p->scale, kKerfCells);
    return p;
}

std::shared_ptr<Problem> resized(const Problem& src, int sheet_h) {
    auto p = std::make_shared<Problem>(src);
    p->sheet_h = sheet_h;
    return p;
}

void install(Shared& st, std::shared_ptr<const Problem> p, const std::string& status) {
    std::lock_guard<std::mutex> lock(st.mtx);
    st.defects.resize(p->sheet_w, p->sheet_h);
    st.problem = std::move(p);
    st.problem_gen++;
    st.defect_gen++;
    st.snap.reset();
    st.status = status;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    if (s.size() < n) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        const char a = static_cast<char>(std::tolower(static_cast<unsigned char>(s[s.size() - n + i])));
        if (a != suffix[i]) {
            return false;
        }
    }
    return true;
}

EngineConfig app_engine_config(Backend b, uint64_t seed, const FlatProblem& fp) {
    EngineConfig cfg;
    cfg.replicas = 8;
    const int resident = b == Backend::Cuda ? cuda_resident_chains(fp) : 0;
    cfg.islands = resident > 0 ? std::max(1, resident / cfg.replicas) : (b == Backend::Cuda ? 16 : 2);
    cfg.steps_per_epoch = b == Backend::Cuda ? 4 : 2;
    cfg.seed = seed;
    cfg.t_hot = 1.5;
    cfg.t_cold = 0.01;
    return cfg;
}

void worker_loop(Shared& st, std::atomic<bool>& running, std::atomic<bool>& paused) {
    std::unique_ptr<Engine> engine;
    std::shared_ptr<const Problem> prob;
    FlatProblem fp;
    uint64_t seen_problem = 0;
    uint64_t seen_defects = 0;
    bool seen_cuda = false;
    uint64_t seed = 1;
    uint64_t base_decodes = 0;
    uint64_t base_evals = 0;
    double base_ms = 0.0;

    while (running.load()) {
        if (paused.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            continue;
        }
        Bitboard defects;
        bool want_cuda = false;
        uint64_t pgen = 0;
        uint64_t dgen = 0;
        {
            std::lock_guard<std::mutex> lock(st.mtx);
            pgen = st.problem_gen;
            dgen = st.defect_gen;
            want_cuda = st.want_cuda;
            if (pgen != seen_problem || !prob) {
                prob = st.problem;
            }
            if (dgen != seen_defects || pgen != seen_problem) {
                defects = st.defects;
            }
        }
        if (!prob) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            continue;
        }
        const Backend backend = want_cuda && cuda_backend_available() ? Backend::Cuda : Backend::Cpu;
        if (pgen != seen_problem || !engine || want_cuda != seen_cuda) {
            fp = flatten_problem(prob->prepared, defects, prob->sheet_w, prob->sheet_h, 1, 1);
            engine = make_engine(fp, app_engine_config(backend, seed++, fp), backend);
            seen_problem = pgen;
            seen_defects = dgen;
            seen_cuda = want_cuda;
            base_decodes = 0;
            base_evals = 0;
            base_ms = 0.0;
        } else if (dgen != seen_defects) {
            fp.set_defects(defects.words);
            engine->set_defects(defects.words);
            seen_defects = dgen;
        }

        engine->run(1);
        auto snap = std::make_shared<Snapshot>();
        snap->result = finish_result(fp, prob->prepared, *engine);
        const EngineCounters c = engine->counters();
        const double sec = (c.elapsed_ms - base_ms) * 1e-3;
        if (sec > 0.25) {
            snap->decodes_per_sec = static_cast<double>(c.decodes - base_decodes) / sec;
            snap->evals_per_sec = static_cast<double>(c.evals - base_evals) / sec;
        } else {
            snap->decodes_per_sec = c.elapsed_ms > 0.0 ? static_cast<double>(c.decodes) / (c.elapsed_ms * 1e-3) : 0.0;
            snap->evals_per_sec = c.elapsed_ms > 0.0 ? static_cast<double>(c.evals) / (c.elapsed_ms * 1e-3) : 0.0;
        }
        if (sec > 4.0) {
            base_decodes = c.decodes;
            base_evals = c.evals;
            base_ms = c.elapsed_ms;
        }
        snap->backend = engine->name();
        snap->generation = pgen;

        Bitboard check;
        check.resize(fp.sheet_w, fp.sheet_h);
        check.words = fp.defects;
        int overlap = 0;
        for (const auto& pl : snap->result.placements) {
            if (pl.placed) {
                const auto& mask = prob->prepared[static_cast<size_t>(pl.part_index)].variants[static_cast<size_t>(pl.rotation_index)].mask;
                overlap += overlap_count_bitboard(check, mask, pl.x, pl.y);
                stamp_bitboard(check, mask, pl.x, pl.y);
            }
        }
        snap->result.stats.overlap_cells = overlap;

        std::lock_guard<std::mutex> lock(st.mtx);
        if (st.problem_gen == pgen) {
            st.snap = snap;
            if (backend == Backend::Cuda) {
                st.cuda_rate = snap->decodes_per_sec;
            } else {
                st.cpu_rate = snap->decodes_per_sec;
            }
        }
    }
}

struct AppArgs {
    std::string input;
    std::string snapshot;
    int width = kWinW;
    int height = kWinH;
    double seconds = 3.0;
    bool defects = false;
    bool cuda = false;
    bool scripted_brush = false;
};

AppArgs parse_args(int argc, char** argv) {
    AppArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (arg == "--snapshot") {
            a.snapshot = next();
        } else if (arg == "--size") {
            const std::string v = next();
            std::sscanf(v.c_str(), "%dx%d", &a.width, &a.height);
        } else if (arg == "--seconds") {
            a.seconds = std::atof(next().c_str());
        } else if (arg == "--defects") {
            a.defects = true;
        } else if (arg == "--brush") {
            a.scripted_brush = true;
        } else if (arg == "--cuda") {
            a.cuda = true;
        } else {
            a.input = arg;
        }
    }
    return a;
}

}

int main(int argc, char** argv) {
    const AppArgs args = parse_args(argc, argv);
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
    SDL_EventState(SDL_DROPFILE, SDL_ENABLE);

    SDL_Window* win = SDL_CreateWindow(
        "cu-nest | Interactive Bitboard Polygon Nester",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        args.width,
        args.height,
        SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI | SDL_WINDOW_RESIZABLE);
    if (!win) {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }
    SDL_SetWindowMinimumSize(win, 640, 420);

    SDL_Renderer* ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) {
        ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE);
    }

    Shared st;
    {
        std::shared_ptr<Problem> first;
        if (!args.input.empty()) {
            const std::string& path = args.input;
            if (ends_with(path, ".json")) {
                first = make_esicup_problem(path, path, kEsicupRes);
            } else if (path.find('.') == std::string::npos) {
                first = make_esicup_problem(esicup_path(path), path, kEsicupRes);
            } else {
                first = make_svg_problem(path, 224);
            }
        }
        if (!first) {
            first = make_kit_problem(1, 224);
        }
        install(st, first, "READY");
        std::lock_guard<std::mutex> lock(st.mtx);
        st.want_cuda = args.cuda && cuda_backend_available();
        if (args.defects) {
            const int w = st.defects.width;
            const int h = st.defects.height;
            paint_circle(st.defects, w / 4, h / 2, h / 8, true);
            paint_circle(st.defects, w / 2, h / 4, h / 10, true);
            paint_circle(st.defects, w / 3, 3 * h / 4, h / 12, true);
            st.defect_gen++;
        }
    }
    const auto app_start = std::chrono::steady_clock::now();
    std::vector<double> frame_ms;
    auto last_frame = app_start;
    uint64_t frame_index = 0;

    std::atomic<bool> running{true};
    std::atomic<bool> paused{false};
    std::thread worker([&]() { worker_loop(st, running, paused); });

    SDL_Texture* sheet_tex = nullptr;
    int tex_w = 0;
    int tex_h = 0;
    std::vector<uint32_t> pixels;

    bool painting = false;
    bool erasing = false;
    const std::vector<std::pair<SDL_Keycode, const char*>> esicup_keys = {
        {SDLK_4, "shirts"}, {SDLK_5, "albano"}, {SDLK_6, "trousers"}, {SDLK_7, "swim"}, {SDLK_8, "jakobs1"}, {SDLK_9, "shapes0"},
    };

    auto load_esicup = [&](const char* name) {
        try {
            install(st, make_esicup_problem(esicup_path(name), name, kEsicupRes), std::string("ESICUP ") + upper(name));
        } catch (const std::exception&) {
            std::lock_guard<std::mutex> lock(st.mtx);
            st.status = "ESICUP DATA NOT FOUND";
        }
    };

    while (running.load()) {
        int win_w = kWinW;
        int win_h = kWinH;
        SDL_GetWindowSize(win, &win_w, &win_h);
        int out_w = win_w;
        int out_h = win_h;
        SDL_GetRendererOutputSize(ren, &out_w, &out_h);
        const float dpi = static_cast<float>(out_w) / static_cast<float>(std::max(1, win_w));

        std::shared_ptr<const Problem> prob;
        {
            std::lock_guard<std::mutex> lock(st.mtx);
            prob = st.problem;
        }
        const int sw = prob->sheet_w;
        const int sh = prob->sheet_h;

        const int margin = static_cast<int>(24 * dpi);
        const int pref = std::max(1, static_cast<int>(std::lround(2 * dpi)));
        const int line_gap = static_cast<int>(10 * dpi);

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) {
                running.store(false);
            } else if (ev.type == SDL_DROPFILE) {
                const std::string path = ev.drop.file;
                SDL_free(ev.drop.file);
                std::shared_ptr<Problem> p;
                try {
                    p = ends_with(path, ".json") ? make_esicup_problem(path, "dropped json", kEsicupRes) : make_svg_problem(path, sh);
                } catch (const std::exception&) {
                    p = nullptr;
                }
                if (p) {
                    install(st, p, "LOADED " + p->name + " (" + std::to_string(p->polys.size()) + " PARTS)");
                } else {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    st.status = "DROP FAILED: NO CLOSED SHAPES";
                }
            } else if (ev.type == SDL_KEYDOWN) {
                const SDL_Keycode key = ev.key.keysym.sym;
                if (key == SDLK_ESCAPE || key == SDLK_q) {
                    running.store(false);
                } else if (key == SDLK_SPACE) {
                    paused.store(!paused.load());
                } else if (key == SDLK_1 || key == SDLK_2 || key == SDLK_3) {
                    install(st, make_kit_problem(static_cast<int>(key - SDLK_0), std::clamp(sh, kMinSheetH, kMaxSheetH)), "KIT LOADED");
                } else if (key == SDLK_c) {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    if (cuda_backend_available()) {
                        st.want_cuda = !st.want_cuda;
                        st.status = st.want_cuda ? "BACKEND: CUDA" : "BACKEND: CPU-MT";
                    } else {
                        st.status = "CUDA NOT AVAILABLE ON THIS MACHINE";
                    }
                } else if (key == SDLK_r) {
                    std::lock_guard<std::mutex> lock(st.mtx);
                    st.defects.clear();
                    st.defect_gen++;
                    st.status = "DEFECTS CLEARED";
                } else if (key == SDLK_LEFTBRACKET || key == SDLK_RIGHTBRACKET) {
                    const int nh = std::clamp(sh + (key == SDLK_LEFTBRACKET ? -16 : 16), kMinSheetH, kMaxSheetH);
                    if (nh != sh) {
                        install(st, resized(*prob, nh), "SHEET HEIGHT " + std::to_string(nh));
                    }
                } else if (key == SDLK_e) {
                    std::shared_ptr<const Snapshot> snap;
                    Bitboard defects;
                    {
                        std::lock_guard<std::mutex> lock(st.mtx);
                        snap = st.snap;
                        defects = st.defects;
                    }
                    if (snap) {
                        NestResult res = snap->result;
                        compact_layout(prob->prepared, res, defects, sw, sh, 3, 2e-3);
                        const GeometryReport g = verify_layout(prob->prepared, res, defects, sw, sh, 1e-3);
                        const bool ok = export_packed_svg("packed_output.svg", prob->polys, prob->prepared, res, defects, sw, sh, prob->scale);
                        std::lock_guard<std::mutex> lock(st.mtx);
                        if (!ok) {
                            st.status = "EXPORT FAILED";
                        } else if (g.clean()) {
                            st.status = "EXPORTED PACKED_OUTPUT.SVG, 0 OVERLAPS VERIFIED";
                        } else {
                            st.status = "EXPORTED WITH " + std::to_string(g.overlapping_pairs + g.defect_hits) + " CONFLICTS";
                        }
                    }
                } else {
                    for (const auto& [k, name] : esicup_keys) {
                        if (key == k) {
                            load_esicup(name);
                        }
                    }
                }
            } else if (ev.type == SDL_MOUSEBUTTONDOWN) {
                if (ev.button.button == SDL_BUTTON_LEFT) painting = true;
                if (ev.button.button == SDL_BUTTON_RIGHT) erasing = true;
            } else if (ev.type == SDL_MOUSEBUTTONUP) {
                if (ev.button.button == SDL_BUTTON_LEFT) painting = false;
                if (ev.button.button == SDL_BUTTON_RIGHT) erasing = false;
            }
        }
        if (!running.load()) {
            break;
        }

        std::shared_ptr<const Snapshot> snap;
        Bitboard defects;
        std::string status;
        double cpu_rate = 0.0;
        double cuda_rate = 0.0;
        bool want_cuda = false;
        {
            std::lock_guard<std::mutex> lock(st.mtx);
            prob = st.problem;
            snap = st.snap;
            defects = st.defects;
            status = st.status;
            cpu_rate = st.cpu_rate;
            cuda_rate = st.cuda_rate;
            want_cuda = st.want_cuda;
        }

        char l1[256];
        char l2[256];
        const NestResult empty;
        const NestResult& res = snap ? snap->result : empty;
        const int total = static_cast<int>(prob->polys.size());
        double length = static_cast<double>(res.stats.used_width);
        double util = res.stats.utilization;
        if (prob->unit_area > 0.0 && res.stats.exact_length > 0.0) {
            length = res.stats.exact_length / prob->scale;
            util = prob->unit_area / (length * (static_cast<double>(sh) / prob->scale));
        }
        std::snprintf(l1, sizeof(l1), "CU-NEST  |  %s  |  UTIL: %.1f%%  |  PLACED: %d/%d  |  LENGTH: %.1f  |  OVERLAPS: %d",
                      prob->name.c_str(), util * 100.0, res.stats.placed_count, total, length, res.stats.overlap_cells);
        std::string cmp = "CPU " + rate_text(cpu_rate) + "/S";
        if (cuda_backend_available()) {
            cmp += "  CUDA " + rate_text(cuda_rate) + "/S";
            if (cpu_rate > 0.0 && cuda_rate > 0.0) {
                char sp[32];
                std::snprintf(sp, sizeof(sp), "  (%.1fX)", cuda_rate / cpu_rate);
                cmp += sp;
            }
        } else {
            cmp += "  CUDA N/A";
        }
        std::snprintf(l2, sizeof(l2), "%s  |  LAYOUTS/S: %s  |  EVALS/S: %s  |  %s  |  %s",
                      upper(snap ? snap->backend : (want_cuda ? "CUDA" : "CPU-MT")).c_str(),
                      rate_text(snap ? snap->decodes_per_sec : 0.0).c_str(), rate_text(snap ? snap->evals_per_sec : 0.0).c_str(),
                      cmp.c_str(), paused.load() ? "PAUSED" : upper(status).c_str());
        const std::string footer =
            "LMB: PAINT DEFECT  |  RMB: ERASE  |  1-3: KITS  |  4-9: ESICUP  |  DROP .SVG/.JSON  |  [/]: HEIGHT  |  C: CPU/CUDA  |  SPACE: PAUSE  |  R: RESET  |  E: EXPORT SVG";

        const int text_w = out_w - 2 * margin;
        const Layout h1 = fit_text(l1, pref, text_w, 2);
        const Layout h2 = fit_text(l2, pref, text_w, 2);
        const Layout ft = fit_text(footer, pref, text_w, 3);
        const int hs = std::min(h1.scale, h2.scale);
        const Layout hh1 = fit_text(l1, hs, text_w, 2);
        const Layout hh2 = fit_text(l2, hs, text_w, 2);
        const int glyph_h1 = 7 * hs;
        const int row_h_head = glyph_h1 + static_cast<int>(6 * dpi);
        const int head_lines = static_cast<int>(hh1.lines.size() + hh2.lines.size());
        const int top_bar = line_gap + head_lines * row_h_head + line_gap;
        const int row_h_foot = 7 * ft.scale + static_cast<int>(6 * dpi);
        const int bot_bar = line_gap + static_cast<int>(ft.lines.size()) * row_h_foot + line_gap;

        const int pad = static_cast<int>(20 * dpi);
        const int avail_w = out_w - 2 * pad;
        const int avail_h = std::max(16, out_h - top_bar - bot_bar - 2 * pad);
        const float view_s = std::min(static_cast<float>(avail_w) / sw, static_cast<float>(avail_h) / sh);
        SDL_Rect dst;
        dst.w = std::max(1, static_cast<int>(sw * view_s));
        dst.h = std::max(1, static_cast<int>(sh * view_s));
        dst.x = (out_w - dst.w) / 2;
        dst.y = top_bar + pad + (avail_h - dst.h) / 2;

        ++frame_index;
        const bool scripted = args.scripted_brush;
        if (painting || erasing || scripted) {
            int mx = 0;
            int my = 0;
            SDL_GetMouseState(&mx, &my);
            int px = static_cast<int>(mx * dpi);
            int py = static_cast<int>(my * dpi);
            const bool paint_now = scripted ? (frame_index / 90) % 2 == 0 : painting;
            if (scripted) {
                const double t = static_cast<double>(frame_index) * 0.05;
                px = dst.x + static_cast<int>((0.5 + 0.4 * std::sin(t)) * dst.w);
                py = dst.y + static_cast<int>((0.5 + 0.4 * std::cos(t * 1.3)) * dst.h);
            }
            if (px >= dst.x && py >= dst.y && px < dst.x + dst.w && py < dst.y + dst.h) {
                const int sx = (px - dst.x) * sw / dst.w;
                const int sy = (py - dst.y) * sh / dst.h;
                const int radius = std::max(4, sh / 18);
                std::lock_guard<std::mutex> lock(st.mtx);
                if (st.problem == prob) {
                    paint_circle(st.defects, sx, sy, radius, paint_now);
                    st.defect_gen++;
                    st.status = paint_now ? "DEFECT PAINTED, REPACKING" : "DEFECT ERASED, REPACKING";
                }
            }
        }

        if (sw != tex_w || sh != tex_h || sheet_tex == nullptr) {
            if (sheet_tex) {
                SDL_DestroyTexture(sheet_tex);
            }
            sheet_tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, sw, sh);
            tex_w = sw;
            tex_h = sh;
            pixels.assign(static_cast<size_t>(sw) * sh, 0xFF1B1E24U);
        }

        for (int y = 0; y < sh; ++y) {
            uint32_t* row = pixels.data() + static_cast<size_t>(y) * sw;
            const bool gy = (y % 16) == 0;
            for (int x = 0; x < sw; ++x) {
                row[x] = (gy || (x % 16) == 0) ? 0xFF252A32U : 0xFF1B1E24U;
            }
        }

        for (const auto& pl : res.placements) {
            if (!pl.placed || pl.part_index < 0 || static_cast<size_t>(pl.part_index) >= prob->prepared.size()) continue;
            const auto& var = prob->prepared[static_cast<size_t>(pl.part_index)].variants[static_cast<size_t>(pl.rotation_index)];
            const auto col = prob->polys[static_cast<size_t>(pl.part_index)].color;
            const uint32_t fill = 0xFF000000U | (uint32_t(col.r) << 16) | (uint32_t(col.g) << 8) | uint32_t(col.b);
            const uint32_t edge = 0xFF000000U | (uint32_t(col.r * 0.45f) << 16) | (uint32_t(col.g * 0.45f) << 8) | uint32_t(col.b * 0.45f);
            for (int py = 0; py < var.height; ++py) {
                const int sy = pl.y + py;
                if (sy < 0 || sy >= sh) continue;
                uint32_t* row = pixels.data() + static_cast<size_t>(sy) * sw;
                for (int px = 0; px < var.width; ++px) {
                    if (!var.mask.get(px, py)) continue;
                    const int sx = pl.x + px;
                    if (sx < 0 || sx >= sw) continue;
                    const bool is_edge = (!var.mask.get(px - 1, py) || !var.mask.get(px + 1, py) ||
                                          !var.mask.get(px, py - 1) || !var.mask.get(px, py + 1));
                    row[sx] = is_edge ? edge : fill;
                }
            }
        }

        if (defects.width == sw && defects.height == sh) {
            for (int y = 0; y < sh; ++y) {
                uint32_t* row = pixels.data() + static_cast<size_t>(y) * sw;
                for (int x = 0; x < sw; ++x) {
                    if (defects.get(x, y)) {
                        row[x] = (((x + y) / 3) % 2) == 0 ? 0xFFD9383AU : 0xFF8C2024U;
                    }
                }
            }
        }

        if (res.stats.used_width > 0 && res.stats.used_width < sw) {
            for (int y = 0; y < sh; ++y) {
                pixels[static_cast<size_t>(y) * sw + static_cast<size_t>(res.stats.used_width)] = 0xFFF5C451U;
            }
        }

        SDL_UpdateTexture(sheet_tex, nullptr, pixels.data(), sw * static_cast<int>(sizeof(uint32_t)));

        SDL_SetRenderDrawColor(ren, 14, 16, 20, 255);
        SDL_RenderClear(ren);

        SDL_SetRenderDrawColor(ren, 22, 25, 31, 255);
        SDL_Rect header_rect{0, 0, out_w, top_bar};
        SDL_RenderFillRect(ren, &header_rect);

        int ty = line_gap;
        for (const auto& line : hh1.lines) {
            draw_text(ren, margin, ty, hs, line, {236, 240, 245, 255});
            ty += row_h_head;
        }
        for (const auto& line : hh2.lines) {
            draw_text(ren, margin, ty, hs, line, {148, 163, 184, 255});
            ty += row_h_head;
        }

        SDL_RenderCopy(ren, sheet_tex, nullptr, &dst);
        SDL_SetRenderDrawColor(ren, 96, 108, 124, 255);
        SDL_RenderDrawRect(ren, &dst);

        SDL_SetRenderDrawColor(ren, 22, 25, 31, 255);
        SDL_Rect footer_rect{0, out_h - bot_bar, out_w, bot_bar};
        SDL_RenderFillRect(ren, &footer_rect);
        int fy = out_h - bot_bar + line_gap;
        for (const auto& line : ft.lines) {
            draw_text(ren, margin, fy, ft.scale, line, {170, 182, 198, 255});
            fy += row_h_foot;
        }

        const auto now = std::chrono::steady_clock::now();
        frame_ms.push_back(std::chrono::duration<double, std::milli>(now - last_frame).count());
        last_frame = now;
        if (!args.snapshot.empty() &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - app_start).count() >= args.seconds) {
            SDL_Surface* surf = SDL_CreateRGBSurfaceWithFormat(0, out_w, out_h, 32, SDL_PIXELFORMAT_ARGB8888);
            if (surf && SDL_RenderReadPixels(ren, nullptr, SDL_PIXELFORMAT_ARGB8888, surf->pixels, surf->pitch) == 0) {
                SDL_SaveBMP(surf, args.snapshot.c_str());
            }
            SDL_FreeSurface(surf);
            running.store(false);
            if (frame_ms.size() > 10) {
                std::vector<double> f(frame_ms.begin() + 5, frame_ms.end());
                double sum_ms = 0.0;
                for (double v : f) {
                    sum_ms += v;
                }
                std::sort(f.begin(), f.end());
                const double p99 = f[static_cast<size_t>(0.99 * static_cast<double>(f.size() - 1))];
                std::printf("frames %zu  avg %.2f ms (%.1f fps)  p99 %.2f ms  max %.2f ms  window %dx%d px\n",
                            f.size(), sum_ms / static_cast<double>(f.size()), 1000.0 * static_cast<double>(f.size()) / sum_ms, p99,
                            f.back(), out_w, out_h);
            }
        }
        SDL_RenderPresent(ren);
    }

    running.store(false);
    worker.join();
    if (sheet_tex) {
        SDL_DestroyTexture(sheet_tex);
    }
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
