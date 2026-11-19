#include "cunest/svg_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>

namespace cunest {

namespace {

ColorRGB palette_color(int idx) {
    static const ColorRGB kColors[] = {
        {92, 164, 169},
        {230, 170, 104},
        {126, 168, 190},
        {179, 136, 235},
        {132, 188, 156},
        {217, 130, 118},
        {162, 184, 108},
        {204, 153, 194},
        {107, 148, 201},
        {214, 189, 114},
    };
    return kColors[static_cast<size_t>(idx) % (sizeof(kColors) / sizeof(kColors[0]))];
}

Polygon make_l_bracket(int id, float w, float h, float t) {
    return {
        id,
        "l_bracket",
        {{0, 0}, {w, 0}, {w, t}, {t, t}, {t, h}, {0, h}},
        palette_color(id),
    };
}

Polygon make_u_channel(int id, float w, float h, float t) {
    return {
        id,
        "u_channel",
        {{0, 0}, {w, 0}, {w, h}, {w - t, h}, {w - t, t}, {t, t}, {t, h}, {0, h}},
        palette_color(id),
    };
}

Polygon make_t_gusset(int id, float w, float h, float stem, float top) {
    const float sx = (w - stem) * 0.5f;
    return {
        id,
        "t_gusset",
        {{0, 0}, {w, 0}, {w, top}, {sx + stem, top}, {sx + stem, h}, {sx, h}, {sx, top}, {0, top}},
        palette_color(id),
    };
}

Polygon make_notched_plate(int id, float w, float h, float nw, float nh) {
    const float nx = (w - nw) * 0.5f;
    return {
        id,
        "notched_plate",
        {{0, 0}, {nx, 0}, {nx, nh}, {nx + nw, nh}, {nx + nw, 0}, {w, 0}, {w, h}, {0, h}},
        palette_color(id),
    };
}

Polygon make_star(int id, int points, float r_outer, float r_inner) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    Polygon p;
    p.id = id;
    p.name = "star_gear";
    p.color = palette_color(id);
    for (int i = 0; i < points * 2; ++i) {
        const float r = (i % 2 == 0) ? r_outer : r_inner;
        const float a = kTwoPi * static_cast<float>(i) / static_cast<float>(points * 2);
        p.vertices.push_back({r * std::cos(a), r * std::sin(a)});
    }
    return p;
}

Polygon make_wedge(int id, float w, float h, float tip) {
    return {
        id,
        "wedge",
        {{0, 0}, {w, tip}, {w * 0.85f, h}, {0, h * 0.72f}},
        palette_color(id),
    };
}

Polygon make_chevron(int id, float w, float h, float depth) {
    return {
        id,
        "chevron",
        {{0, 0}, {w * 0.5f, depth}, {w, 0}, {w, h - depth}, {w * 0.5f, h}, {0, h - depth}},
        palette_color(id),
    };
}

Polygon make_z_clip(int id, float w, float h, float t) {
    return {
        id,
        "z_clip",
        {{0, 0}, {w * 0.65f, 0}, {w * 0.65f, h - t}, {w, h - t}, {w, h}, {w * 0.35f, h}, {w * 0.35f, t}, {0, t}},
        palette_color(id),
    };
}

Polygon make_flange(int id, float r, float tab_w, float tab_h) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    Polygon p;
    p.id = id;
    p.name = "flange";
    p.color = palette_color(id);
    for (int i = 0; i < 12; ++i) {
        const float a = kTwoPi * static_cast<float>(i) / 12.0f;
        const float rr = (i % 3 == 0) ? (r + tab_h) : r;
        p.vertices.push_back({rr * std::cos(a) + (i % 6 == 0 ? tab_w * 0.1f : 0.0f), rr * std::sin(a)});
    }
    return p;
}

}

std::vector<Polygon> make_kit_cnc_brackets() {
    std::vector<Polygon> out;
    int id = 0;
    for (int i = 0; i < 6; ++i) out.push_back(make_l_bracket(id++, 46.0f, 38.0f, 13.0f));
    for (int i = 0; i < 5; ++i) out.push_back(make_u_channel(id++, 44.0f, 32.0f, 10.0f));
    for (int i = 0; i < 5; ++i) out.push_back(make_t_gusset(id++, 42.0f, 36.0f, 13.0f, 12.0f));
    for (int i = 0; i < 5; ++i) out.push_back(make_notched_plate(id++, 46.0f, 28.0f, 16.0f, 11.0f));
    for (int i = 0; i < 5; ++i) out.push_back(make_z_clip(id++, 42.0f, 30.0f, 10.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_wedge(id++, 36.0f, 24.0f, 6.0f));
    for (int i = 0; i < 4; ++i) out.push_back(make_flange(id++, 16.0f, 8.0f, 6.0f));
    return out;
}

std::vector<Polygon> make_kit_crystallography() {
    std::vector<Polygon> out;
    int id = 0;
    for (int i = 0; i < 8; ++i) out.push_back(make_chevron(id++, 42.0f, 26.0f, 10.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_star(id++, 6, 22.0f, 11.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_star(id++, 5, 20.0f, 9.0f));
    for (int i = 0; i < 8; ++i) out.push_back(make_wedge(id++, 38.0f, 22.0f, 8.0f));
    for (int i = 0; i < 8; ++i) out.push_back(make_z_clip(id++, 38.0f, 26.0f, 9.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_l_bracket(id++, 34.0f, 30.0f, 10.0f));
    return out;
}

std::vector<Polygon> make_kit_workshop_dense() {
    std::vector<Polygon> out;
    int id = 0;
    for (int i = 0; i < 8; ++i) out.push_back(make_l_bracket(id++, 36.0f, 30.0f, 10.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_u_channel(id++, 34.0f, 26.0f, 8.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_t_gusset(id++, 34.0f, 28.0f, 10.0f, 9.0f));
    for (int i = 0; i < 8; ++i) out.push_back(make_chevron(id++, 34.0f, 20.0f, 8.0f));
    for (int i = 0; i < 8; ++i) out.push_back(make_z_clip(id++, 32.0f, 24.0f, 8.0f));
    for (int i = 0; i < 6; ++i) out.push_back(make_star(id++, 5, 16.0f, 8.0f));
    for (int i = 0; i < 10; ++i) out.push_back(make_wedge(id++, 28.0f, 18.0f, 5.0f));
    return out;
}

std::vector<Polygon> load_polygons_from_svg(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    std::vector<Polygon> polys;
    std::regex poly_re(R"(<polygon[^>]*points\s*=\s*\"([^\"]+)\")", std::regex::icase);
    std::regex num_re(R"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)");

    int id = 0;
    for (std::sregex_iterator it(text.begin(), text.end(), poly_re), end; it != end; ++it) {
        const std::string pts = (*it)[1].str();
        std::vector<float> nums;
        for (std::sregex_iterator nit(pts.begin(), pts.end(), num_re), nend; nit != nend; ++nit) {
            nums.push_back(std::stof((*nit)[0].str()));
        }
        if (nums.size() >= 6) {
            Polygon p;
            p.id = id;
            p.name = "svg_part_" + std::to_string(id);
            p.color = palette_color(id);
            for (size_t k = 0; k + 1 < nums.size(); k += 2) {
                p.vertices.push_back({nums[k], nums[k + 1]});
            }
            polys.push_back(std::move(p));
            ++id;
        }
    }
    return polys;
}

bool export_packed_svg(
    const std::string& path,
    const std::vector<Polygon>& polys,
    const std::vector<PreparedPart>& prepared,
    const NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    float scale) {
    std::ofstream out(path);
    if (!out) {
        return false;
    }

    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 1.0f;
    const float w_mm = static_cast<float>(sheet_w) * inv_s;
    const float h_mm = static_cast<float>(sheet_h) * inv_s;

    out << std::fixed << std::setprecision(2);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << w_mm << " " << h_mm
        << "\" width=\"" << w_mm << "mm\" height=\"" << h_mm << "mm\">\n";
    out << "  <rect x=\"0\" y=\"0\" width=\"" << w_mm << "\" height=\"" << h_mm
        << "\" fill=\"#121417\" stroke=\"#4b5563\" stroke-width=\"1\"/>\n";

    if (defects.width == sheet_w && defects.height == sheet_h) {
        out << "  <g fill=\"#dc2626\" opacity=\"0.45\">\n";
        for (int y = 0; y < sheet_h; y += 2) {
            for (int x = 0; x < sheet_w; x += 2) {
                if (defects.get(x, y)) {
                    out << "    <rect x=\"" << (x * inv_s) << "\" y=\"" << (y * inv_s)
                        << "\" width=\"" << (2.0f * inv_s) << "\" height=\"" << (2.0f * inv_s) << "\"/>\n";
                }
            }
        }
        out << "  </g>\n";
    }

    for (const auto& pl : result.placements) {
        if (!pl.placed || pl.part_index < 0 || static_cast<size_t>(pl.part_index) >= prepared.size()) {
            continue;
        }
        const auto& var = prepared[pl.part_index].variants[pl.rotation_index];
        const auto& col = polys[pl.part_index].color;
        out << "  <polygon fill=\"rgb(" << int(col.r) << "," << int(col.g) << "," << int(col.b)
            << ")\" fill-opacity=\"0.85\" stroke=\"#0b0d10\" stroke-width=\"0.6\" points=\"";
        for (size_t i = 0; i < var.rotated_vertices.size(); ++i) {
            const float px = (var.rotated_vertices[i].x + static_cast<float>(pl.x)) * inv_s;
            const float py = (var.rotated_vertices[i].y + static_cast<float>(pl.y)) * inv_s;
            if (i > 0) out << " ";
            out << px << "," << py;
        }
        out << "\"/>\n";
    }

    out << "</svg>\n";
    return true;
}

bool write_ppm_snapshot(
    const std::string& path,
    const std::vector<Polygon>& polys,
    const std::vector<PreparedPart>& prepared,
    const NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    int out_w,
    int out_h) {
    std::vector<uint8_t> img(static_cast<size_t>(out_w) * out_h * 3, 20);

    auto set_px = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || y < 0 || x >= out_w || y >= out_h) return;
        const size_t idx = (static_cast<size_t>(y) * out_w + x) * 3;
        img[idx] = r;
        img[idx + 1] = g;
        img[idx + 2] = b;
    };

    const int margin = 24;
    const float sx = static_cast<float>(out_w - 2 * margin) / static_cast<float>(sheet_w);
    const float sy = static_cast<float>(out_h - 2 * margin) / static_cast<float>(sheet_h);
    const float s = std::min(sx, sy);
    const int ox = (out_w - static_cast<int>(sheet_w * s)) / 2;
    const int oy = (out_h - static_cast<int>(sheet_h * s)) / 2;
    const int sw_px = static_cast<int>(sheet_w * s);
    const int sh_px = static_cast<int>(sheet_h * s);

    for (int y = 0; y < sh_px; ++y) {
        for (int x = 0; x < sw_px; ++x) {
            const bool grid = ((x % 32) == 0 || (y % 32) == 0);
            set_px(ox + x, oy + y, grid ? 38 : 28, grid ? 42 : 31, grid ? 48 : 36);
        }
    }

    for (const auto& pl : result.placements) {
        if (!pl.placed) continue;
        const auto& var = prepared[pl.part_index].variants[pl.rotation_index];
        const auto col = polys[pl.part_index].color;
        for (int py = 0; py < var.height; ++py) {
            for (int px = 0; px < var.width; ++px) {
                if (!var.mask.get(px, py)) continue;
                const bool edge = (!var.mask.get(px - 1, py) || !var.mask.get(px + 1, py) ||
                                   !var.mask.get(px, py - 1) || !var.mask.get(px, py + 1));
                const int gx0 = ox + static_cast<int>((pl.x + px) * s);
                const int gy0 = oy + static_cast<int>((pl.y + py) * s);
                const int gx1 = ox + static_cast<int>((pl.x + px + 1) * s);
                const int gy1 = oy + static_cast<int>((pl.y + py + 1) * s);
                for (int yy = gy0; yy <= gy1; ++yy) {
                    for (int xx = gx0; xx <= gx1; ++xx) {
                        if (edge) {
                            set_px(xx, yy, static_cast<uint8_t>(col.r * 0.45f), static_cast<uint8_t>(col.g * 0.45f), static_cast<uint8_t>(col.b * 0.45f));
                        } else {
                            set_px(xx, yy, col.r, col.g, col.b);
                        }
                    }
                }
            }
        }
    }

    if (defects.width == sheet_w && defects.height == sheet_h) {
        for (int y = 0; y < sheet_h; ++y) {
            for (int x = 0; x < sheet_w; ++x) {
                if (!defects.get(x, y)) continue;
                const int gx0 = ox + static_cast<int>(x * s);
                const int gy0 = oy + static_cast<int>(y * s);
                const int gx1 = ox + static_cast<int>((x + 1) * s);
                const int gy1 = oy + static_cast<int>((y + 1) * s);
                for (int yy = gy0; yy <= gy1; ++yy) {
                    for (int xx = gx0; xx <= gx1; ++xx) {
                        const bool stripe = (((xx + yy) / 4) % 2) == 0;
                        set_px(xx, yy, stripe ? 215 : 150, stripe ? 48 : 28, stripe ? 54 : 34);
                    }
                }
            }
        }
    }

    const int cut_x = ox + static_cast<int>(result.stats.used_width * s);
    for (int y = oy; y < oy + sh_px; ++y) {
        set_px(cut_x, y, 245, 196, 81);
        set_px(cut_x + 1, y, 245, 196, 81);
    }

    for (int x = ox; x <= ox + sw_px; ++x) {
        set_px(x, oy, 110, 120, 134);
        set_px(x, oy + sh_px, 110, 120, 134);
    }
    for (int y = oy; y <= oy + sh_px; ++y) {
        set_px(ox, y, 110, 120, 134);
        set_px(ox + sw_px, y, 110, 120, 134);
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << out_w << " " << out_h << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    return true;
}

}
