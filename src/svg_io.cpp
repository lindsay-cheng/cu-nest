#include "cunest/svg_io.hpp"
#include "cunest/bitboard.hpp"
#include "cunest/geometry.hpp"
#include "cunest/kits.hpp"

#define NANOSVG_IMPLEMENTATION
#include <nanosvg.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace cunest {

namespace {

void flatten_cubic(Ring& out, float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3, float tol, int depth) {
    const float dx = x3 - x0;
    const float dy = y3 - y0;
    const float d1 = std::abs((x1 - x3) * dy - (y1 - y3) * dx);
    const float d2 = std::abs((x2 - x3) * dy - (y2 - y3) * dx);
    const float len2 = dx * dx + dy * dy;
    if (depth >= 12 || (d1 + d2) * (d1 + d2) <= tol * tol * std::max(len2, 1e-12f)) {
        out.push_back({x3, y3});
        return;
    }
    const float x01 = (x0 + x1) * 0.5f;
    const float y01 = (y0 + y1) * 0.5f;
    const float x12 = (x1 + x2) * 0.5f;
    const float y12 = (y1 + y2) * 0.5f;
    const float x23 = (x2 + x3) * 0.5f;
    const float y23 = (y2 + y3) * 0.5f;
    const float xa = (x01 + x12) * 0.5f;
    const float ya = (y01 + y12) * 0.5f;
    const float xb = (x12 + x23) * 0.5f;
    const float yb = (y12 + y23) * 0.5f;
    const float xm = (xa + xb) * 0.5f;
    const float ym = (ya + yb) * 0.5f;
    flatten_cubic(out, x0, y0, x01, y01, xa, ya, xm, ym, tol, depth + 1);
    flatten_cubic(out, xm, ym, xb, yb, x23, y23, x3, y3, tol, depth + 1);
}

void emit_ring(std::ostream& out, const Ring& r, double dx, double dy, double inv_s) {
    for (size_t i = 0; i < r.size(); ++i) {
        out << (i == 0 ? "M" : "L") << (r[i].x + dx) * inv_s << "," << (r[i].y + dy) * inv_s << " ";
    }
    out << "Z ";
}

}

std::vector<Polygon> load_polygons_from_svg(const std::string& path, const SvgLoadOptions& opts) {
    NSVGimage* img = nsvgParseFromFile(path.c_str(), "px", 96.0f);
    if (img == nullptr) {
        return {};
    }
    std::vector<Ring> rings;
    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();
    for (NSVGshape* shape = img->shapes; shape != nullptr; shape = shape->next) {
        if (!(shape->flags & NSVG_FLAGS_VISIBLE)) {
            continue;
        }
        if (std::strncmp(shape->id, "cunest-", 7) == 0) {
            continue;
        }
        min_x = std::min(min_x, shape->bounds[0]);
        min_y = std::min(min_y, shape->bounds[1]);
        max_x = std::max(max_x, shape->bounds[2]);
        max_y = std::max(max_y, shape->bounds[3]);
    }
    const float diag = std::hypot(max_x - min_x, max_y - min_y);
    const float ftol = opts.flatten_tolerance > 0.0f ? opts.flatten_tolerance : std::max(diag * 0.0005f, 1e-4f);
    const float stol = opts.simplify_tolerance > 0.0f ? opts.simplify_tolerance : std::max(diag * 0.0008f, 1e-4f);
    for (NSVGshape* shape = img->shapes; shape != nullptr; shape = shape->next) {
        if (!(shape->flags & NSVG_FLAGS_VISIBLE) || std::strncmp(shape->id, "cunest-", 7) == 0) {
            continue;
        }
        for (NSVGpath* p = shape->paths; p != nullptr; p = p->next) {
            if (p->npts < 2) {
                continue;
            }
            Ring r;
            r.push_back({p->pts[0], p->pts[1]});
            for (int i = 0; i + 3 < p->npts; i += 3) {
                const float* c = &p->pts[i * 2];
                flatten_cubic(r, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], ftol, 0);
            }
            r = simplify_ring(clean_ring(r, ftol * 0.01f), stol);
            if (r.size() >= 3) {
                rings.push_back(std::move(r));
            }
        }
    }
    nsvgDelete(img);

    std::vector<Polygon> polys = assemble_polygons(std::move(rings));
    for (size_t i = 0; i < polys.size(); ++i) {
        polys[i].id = static_cast<int>(i);
        polys[i].name = "svg_part_" + std::to_string(i);
        polys[i].color = palette_color(static_cast<int>(i));
    }
    return polys;
}

float fit_scale_to_sheet(const std::vector<Polygon>& polys, int sheet_w, int sheet_h, double target_fill) {
    double area = 0.0;
    double max_dim = 0.0;
    for (const auto& p : polys) {
        area += polygon_area(p);
        float x0 = std::numeric_limits<float>::max();
        float y0 = x0;
        float x1 = std::numeric_limits<float>::lowest();
        float y1 = x1;
        for (const auto& v : p.vertices) {
            x0 = std::min(x0, v.x);
            y0 = std::min(y0, v.y);
            x1 = std::max(x1, v.x);
            y1 = std::max(y1, v.y);
        }
        max_dim = std::max(max_dim, static_cast<double>(std::hypot(x1 - x0, y1 - y0)));
    }
    if (area <= 0.0 || max_dim <= 0.0) {
        return 1.0f;
    }
    const double by_area = std::sqrt(target_fill * static_cast<double>(sheet_w) * sheet_h / area);
    const double by_dim = 0.9 * static_cast<double>(std::min(sheet_w, sheet_h)) / max_dim;
    return static_cast<float>(std::min(by_area, by_dim));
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

    const double inv_s = (scale > 0.0f) ? (1.0 / static_cast<double>(scale)) : 1.0;
    const double w_u = static_cast<double>(sheet_w) * inv_s;
    const double h_u = static_cast<double>(sheet_h) * inv_s;

    out << std::fixed << std::setprecision(4);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << w_u << " " << h_u
        << "\" width=\"" << w_u << "mm\" height=\"" << h_u << "mm\">\n";
    out << "  <rect id=\"cunest-sheet\" x=\"0\" y=\"0\" width=\"" << w_u << "\" height=\"" << h_u
        << "\" fill=\"#14161a\" stroke=\"#4b5563\" stroke-width=\"" << 0.5 * inv_s << "\"/>\n";

    if (defects.width == sheet_w && defects.height == sheet_h) {
        std::ostringstream d;
        d << std::fixed << std::setprecision(4);
        bool any = false;
        for (int y = 0; y < sheet_h; ++y) {
            int x = 0;
            while (x < sheet_w) {
                if (!defects.get(x, y)) {
                    ++x;
                    continue;
                }
                const int x0 = x;
                while (x < sheet_w && defects.get(x, y)) {
                    ++x;
                }
                d << "M" << x0 * inv_s << "," << y * inv_s << "h" << (x - x0) * inv_s << "v" << inv_s << "h" << -(x - x0) * inv_s << "Z";
                any = true;
            }
        }
        if (any) {
            out << "  <path id=\"cunest-defects\" fill=\"#dc2626\" fill-opacity=\"0.45\" d=\"" << d.str() << "\"/>\n";
        }
    }

    const double cut = result.stats.exact_length > 0.0 ? result.stats.exact_length : static_cast<double>(result.stats.used_width);
    if (cut > 0.0) {
        out << "  <line id=\"cunest-cut\" x1=\"" << cut * inv_s << "\" y1=\"0\" x2=\""
            << cut * inv_s << "\" y2=\"" << h_u << "\" stroke=\"#f5c451\" stroke-width=\"" << 0.75 * inv_s << "\"/>\n";
    }

    for (const auto& pl : result.placements) {
        if (!pl.placed || pl.part_index < 0 || static_cast<size_t>(pl.part_index) >= prepared.size()) {
            continue;
        }
        const auto& var = prepared[static_cast<size_t>(pl.part_index)].variants[static_cast<size_t>(pl.rotation_index)];
        const auto& col = polys[static_cast<size_t>(pl.part_index)].color;
        out << "  <path id=\"part-" << pl.part_index << "\" fill=\"rgb(" << int(col.r) << "," << int(col.g) << "," << int(col.b)
            << ")\" fill-opacity=\"0.9\" fill-rule=\"evenodd\" stroke=\"#0b0d10\" stroke-width=\"" << 0.4 * inv_s << "\" d=\"";
        emit_ring(out, var.rotated_vertices, pl.fx, pl.fy, inv_s);
        for (const auto& h : var.rotated_holes) {
            emit_ring(out, h, pl.fx, pl.fy, inv_s);
        }
        out << "\"/>\n";
    }

    out << "</svg>\n";
    return static_cast<bool>(out);
}

}
