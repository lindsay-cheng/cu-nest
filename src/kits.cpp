#include "cunest/kits.hpp"

#include <cmath>
#include <utility>

namespace cunest {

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

namespace {

Polygon shape(int id, const char* name, Ring verts) {
    Polygon p;
    p.id = id;
    p.name = name;
    p.vertices = std::move(verts);
    p.color = palette_color(id);
    return p;
}

Polygon make_l_bracket(int id, float w, float h, float t) {
    return shape(id, "l_bracket", {{0, 0}, {w, 0}, {w, t}, {t, t}, {t, h}, {0, h}});
}

Polygon make_u_channel(int id, float w, float h, float t) {
    return shape(id, "u_channel", {{0, 0}, {w, 0}, {w, h}, {w - t, h}, {w - t, t}, {t, t}, {t, h}, {0, h}});
}

Polygon make_t_gusset(int id, float w, float h, float stem, float top) {
    const float sx = (w - stem) * 0.5f;
    return shape(id, "t_gusset", {{0, 0}, {w, 0}, {w, top}, {sx + stem, top}, {sx + stem, h}, {sx, h}, {sx, top}, {0, top}});
}

Polygon make_notched_plate(int id, float w, float h, float nw, float nh) {
    const float nx = (w - nw) * 0.5f;
    return shape(id, "notched_plate", {{0, 0}, {nx, 0}, {nx, nh}, {nx + nw, nh}, {nx + nw, 0}, {w, 0}, {w, h}, {0, h}});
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
    return shape(id, "wedge", {{0, 0}, {w, tip}, {w * 0.85f, h}, {0, h * 0.72f}});
}

Polygon make_chevron(int id, float w, float h, float depth) {
    return shape(id, "chevron", {{0, 0}, {w * 0.5f, depth}, {w, 0}, {w, h - depth}, {w * 0.5f, h}, {0, h - depth}});
}

Polygon make_z_clip(int id, float w, float h, float t) {
    return shape(id, "z_clip", {{0, 0}, {w * 0.65f, 0}, {w * 0.65f, h - t}, {w, h - t}, {w, h}, {w * 0.35f, h}, {w * 0.35f, t}, {0, t}});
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


}
