#include "cunest/geometry.hpp"
#include "cunest/bitboard.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cunest {

namespace {

double seg_point_distance(double ax, double ay, double bx, double by, double px, double py) {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double len2 = dx * dx + dy * dy;
    double t = len2 > 0.0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    const double qx = ax + t * dx - px;
    const double qy = ay + t * dy - py;
    return std::sqrt(qx * qx + qy * qy);
}

bool proper_cross(const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d, double tol) {
    const double abx = static_cast<double>(b.x) - a.x;
    const double aby = static_cast<double>(b.y) - a.y;
    const double cdx = static_cast<double>(d.x) - c.x;
    const double cdy = static_cast<double>(d.y) - c.y;
    const double lab = std::sqrt(abx * abx + aby * aby);
    const double lcd = std::sqrt(cdx * cdx + cdy * cdy);
    if (lab <= tol || lcd <= tol) {
        return false;
    }
    const double d1 = (abx * (static_cast<double>(c.y) - a.y) - aby * (static_cast<double>(c.x) - a.x)) / lab;
    const double d2 = (abx * (static_cast<double>(d.y) - a.y) - aby * (static_cast<double>(d.x) - a.x)) / lab;
    const double d3 = (cdx * (static_cast<double>(a.y) - c.y) - cdy * (static_cast<double>(a.x) - c.x)) / lcd;
    const double d4 = (cdx * (static_cast<double>(b.y) - c.y) - cdy * (static_cast<double>(b.x) - c.x)) / lcd;
    const bool s1 = (d1 > tol && d2 < -tol) || (d1 < -tol && d2 > tol);
    const bool s2 = (d3 > tol && d4 < -tol) || (d3 < -tol && d4 > tol);
    return s1 && s2;
}

void finish_bounds(PlacedShape& s) {
    s.min_x = s.min_y = std::numeric_limits<double>::max();
    s.max_x = s.max_y = std::numeric_limits<double>::lowest();
    for (const auto& r : s.rings) {
        for (const auto& v : r) {
            s.min_x = std::min(s.min_x, static_cast<double>(v.x));
            s.min_y = std::min(s.min_y, static_cast<double>(v.y));
            s.max_x = std::max(s.max_x, static_cast<double>(v.x));
            s.max_y = std::max(s.max_y, static_cast<double>(v.y));
        }
    }
}

bool strictly_inside(const PlacedShape& s, double x, double y, double tol) {
    return point_in_shape(s, x, y) && boundary_distance(s, x, y) > tol;
}

}

double ring_signed_area(const Ring& r) {
    double a = 0.0;
    const size_t n = r.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        a += static_cast<double>(r[j].x) * r[i].y - static_cast<double>(r[i].x) * r[j].y;
    }
    return 0.5 * a;
}

bool point_in_ring(const Ring& r, double x, double y) {
    bool inside = false;
    const size_t n = r.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const double yi = r[i].y;
        const double yj = r[j].y;
        if ((yi > y) != (yj > y)) {
            const double xc = r[i].x + (y - yi) / (yj - yi) * (static_cast<double>(r[j].x) - r[i].x);
            if (x < xc) {
                inside = !inside;
            }
        }
    }
    return inside;
}

Ring clean_ring(const Ring& r, float eps) {
    Ring out;
    out.reserve(r.size());
    for (const auto& v : r) {
        if (!out.empty() && std::abs(out.back().x - v.x) <= eps && std::abs(out.back().y - v.y) <= eps) {
            continue;
        }
        out.push_back(v);
    }
    while (out.size() > 1 && std::abs(out.front().x - out.back().x) <= eps && std::abs(out.front().y - out.back().y) <= eps) {
        out.pop_back();
    }
    bool changed = true;
    while (changed && out.size() > 3) {
        changed = false;
        for (size_t i = 0; i < out.size() && out.size() > 3; ++i) {
            const Vec2& a = out[(i + out.size() - 1) % out.size()];
            const Vec2& b = out[i];
            const Vec2& c = out[(i + 1) % out.size()];
            const double cross = (static_cast<double>(b.x) - a.x) * (static_cast<double>(c.y) - a.y) -
                                 (static_cast<double>(b.y) - a.y) * (static_cast<double>(c.x) - a.x);
            const double len = std::hypot(static_cast<double>(c.x) - a.x, static_cast<double>(c.y) - a.y);
            if (std::abs(cross) <= eps * std::max(len, 1e-9)) {
                out.erase(out.begin() + static_cast<ptrdiff_t>(i));
                changed = true;
                break;
            }
        }
    }
    return out;
}

namespace {

void douglas_peucker(const Ring& pts, size_t lo, size_t hi, float tol, std::vector<uint8_t>& keep) {
    if (hi <= lo + 1) {
        return;
    }
    double best = -1.0;
    size_t idx = lo;
    for (size_t i = lo + 1; i < hi; ++i) {
        const double d = seg_point_distance(pts[lo].x, pts[lo].y, pts[hi].x, pts[hi].y, pts[i].x, pts[i].y);
        if (d > best) {
            best = d;
            idx = i;
        }
    }
    if (best > tol) {
        keep[idx] = 1;
        douglas_peucker(pts, lo, idx, tol, keep);
        douglas_peucker(pts, idx, hi, tol, keep);
    }
}

}

Ring simplify_ring(const Ring& r, float tol) {
    if (r.size() <= 8 || tol <= 0.0f) {
        return r;
    }
    size_t far = 0;
    double best = -1.0;
    for (size_t i = 1; i < r.size(); ++i) {
        const double d = std::hypot(static_cast<double>(r[i].x) - r[0].x, static_cast<double>(r[i].y) - r[0].y);
        if (d > best) {
            best = d;
            far = i;
        }
    }
    Ring loop(r.begin(), r.end());
    loop.push_back(r[0]);
    std::vector<uint8_t> keep(loop.size(), 0);
    keep[0] = 1;
    keep[far] = 1;
    keep[loop.size() - 1] = 1;
    douglas_peucker(loop, 0, far, tol, keep);
    douglas_peucker(loop, far, loop.size() - 1, tol, keep);
    Ring out;
    for (size_t i = 0; i + 1 < loop.size(); ++i) {
        if (keep[i]) {
            out.push_back(loop[i]);
        }
    }
    return out.size() >= 3 ? out : r;
}

std::vector<Polygon> assemble_polygons(std::vector<Ring> rings) {
    std::vector<std::pair<double, Ring>> items;
    for (auto& r : rings) {
        if (r.size() < 3) {
            continue;
        }
        const double a = std::abs(ring_signed_area(r));
        if (a <= 1e-9) {
            continue;
        }
        items.emplace_back(a, std::move(r));
    }
    std::stable_sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const size_t n = items.size();
    auto contains = [&](size_t outer, size_t inner) {
        const Ring& o = items[outer].second;
        const Ring& in = items[inner].second;
        size_t hits = 0;
        for (const auto& v : in) {
            if (point_in_ring(o, v.x, v.y)) {
                ++hits;
            }
        }
        return hits == in.size();
    };
    std::vector<int> parent(n, -1);
    std::vector<int> depth(n, 0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j-- > 0;) {
            if (items[j].first > items[i].first && contains(j, i)) {
                parent[i] = static_cast<int>(j);
                depth[i] = depth[j] + 1;
                break;
            }
        }
    }
    std::vector<Polygon> out;
    std::vector<int> poly_of(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (depth[i] % 2 == 0) {
            Polygon p;
            p.id = static_cast<int>(out.size());
            p.vertices = items[i].second;
            poly_of[i] = static_cast<int>(out.size());
            out.push_back(std::move(p));
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (depth[i] % 2 == 1 && parent[i] >= 0) {
            const int pi = poly_of[static_cast<size_t>(parent[i])];
            if (pi >= 0) {
                out[static_cast<size_t>(pi)].holes.push_back(items[i].second);
            }
        }
    }
    return out;
}

PlacedShape place_shape(const PartVariant& v, double dx, double dy) {
    PlacedShape s;
    auto add = [&](const Ring& src) {
        Ring r(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            r[i] = {static_cast<float>(src[i].x + dx), static_cast<float>(src[i].y + dy)};
        }
        s.rings.push_back(std::move(r));
    };
    add(v.rotated_vertices);
    for (const auto& h : v.rotated_holes) {
        add(h);
    }
    finish_bounds(s);
    return s;
}

PlacedShape box_shape(double x0, double y0, double x1, double y1) {
    PlacedShape s;
    s.rings.push_back({
        {static_cast<float>(x0), static_cast<float>(y0)},
        {static_cast<float>(x1), static_cast<float>(y0)},
        {static_cast<float>(x1), static_cast<float>(y1)},
        {static_cast<float>(x0), static_cast<float>(y1)},
    });
    finish_bounds(s);
    return s;
}

bool point_in_shape(const PlacedShape& s, double x, double y) {
    bool inside = false;
    for (const auto& r : s.rings) {
        const size_t n = r.size();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const double yi = r[i].y;
            const double yj = r[j].y;
            if ((yi > y) != (yj > y)) {
                const double xi = r[i].x;
                const double xj = r[j].x;
                const double xc = xi + (y - yi) / (yj - yi) * (xj - xi);
                if (x < xc) {
                    inside = !inside;
                }
            }
        }
    }
    return inside;
}

double boundary_distance(const PlacedShape& s, double x, double y) {
    double best = std::numeric_limits<double>::max();
    for (const auto& r : s.rings) {
        const size_t n = r.size();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            best = std::min(best, seg_point_distance(r[j].x, r[j].y, r[i].x, r[i].y, x, y));
        }
    }
    return best;
}

bool shapes_overlap(const PlacedShape& a, const PlacedShape& b, double tol) {
    const double ix0 = std::max(a.min_x, b.min_x);
    const double iy0 = std::max(a.min_y, b.min_y);
    const double ix1 = std::min(a.max_x, b.max_x);
    const double iy1 = std::min(a.max_y, b.max_y);
    if (ix1 - ix0 <= tol || iy1 - iy0 <= tol) {
        return false;
    }
    for (const auto& ra : a.rings) {
        for (size_t i = 0, j = ra.size() - 1; i < ra.size(); j = i++) {
            for (const auto& rb : b.rings) {
                for (size_t k = 0, l = rb.size() - 1; k < rb.size(); l = k++) {
                    if (proper_cross(ra[j], ra[i], rb[l], rb[k], tol)) {
                        return true;
                    }
                }
            }
        }
    }
    for (const auto& ra : a.rings) {
        for (const auto& v : ra) {
            if (strictly_inside(b, v.x, v.y, tol)) {
                return true;
            }
        }
    }
    for (const auto& rb : b.rings) {
        for (const auto& v : rb) {
            if (strictly_inside(a, v.x, v.y, tol)) {
                return true;
            }
        }
    }
    const double step = 0.25;
    for (double y = iy0 + step * 0.5; y < iy1; y += step) {
        for (double x = ix0 + step * 0.5; x < ix1; x += step) {
            if (strictly_inside(a, x, y, tol) && strictly_inside(b, x, y, tol)) {
                return true;
            }
        }
    }
    return false;
}

namespace {

double axis_of(const Vec2& v, int axis) {
    return axis == 0 ? static_cast<double>(v.x) : static_cast<double>(v.y);
}

double ray_hits(const PlacedShape& from, const PlacedShape& to, int axis, double sign, double tol) {
    const int other = 1 - axis;
    double best = std::numeric_limits<double>::max();
    for (const auto& rf : from.rings) {
        for (const auto& v : rf) {
            const double va = axis_of(v, axis);
            const double vo = axis_of(v, other);
            for (const auto& rt : to.rings) {
                for (size_t i = 0, j = rt.size() - 1; i < rt.size(); j = i++) {
                    const double po = axis_of(rt[j], other);
                    const double qo = axis_of(rt[i], other);
                    if (po == qo) {
                        continue;
                    }
                    const double lo = std::min(po, qo);
                    const double hi = std::max(po, qo);
                    if (vo < lo - tol || vo > hi + tol) {
                        continue;
                    }
                    const double t = std::clamp((vo - po) / (qo - po), 0.0, 1.0);
                    const double hit = axis_of(rt[j], axis) + t * (axis_of(rt[i], axis) - axis_of(rt[j], axis));
                    const double d = sign * (va - hit);
                    if (d > tol) {
                        best = std::min(best, d);
                    }
                }
            }
        }
    }
    return best;
}

double slide_distance(const PlacedShape& a, const PlacedShape& b, int axis, double tol) {
    return std::min(ray_hits(a, b, axis, 1.0, tol), ray_hits(b, a, axis, -1.0, tol));
}

void translate(PlacedShape& s, double dx, double dy) {
    for (auto& r : s.rings) {
        for (auto& v : r) {
            v.x = static_cast<float>(v.x + dx);
            v.y = static_cast<float>(v.y + dy);
        }
    }
    s.min_x += dx;
    s.max_x += dx;
    s.min_y += dy;
    s.max_y += dy;
}

}

CompactionReport compact_layout(
    const std::vector<PreparedPart>& parts,
    NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    int rounds,
    double gap) {
    CompactionReport rep;
    std::vector<PlacedShape> obstacles;
    if (defects.width == sheet_w && defects.height == sheet_h) {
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
                obstacles.push_back(box_shape(x0, y, x, y + 1));
            }
        }
    }
    std::vector<size_t> ids;
    std::vector<PlacedShape> shapes;
    for (size_t i = 0; i < result.placements.size(); ++i) {
        const auto& pl = result.placements[i];
        if (!pl.placed) {
            continue;
        }
        const auto& var = parts[static_cast<size_t>(pl.part_index)].variants[static_cast<size_t>(pl.rotation_index)];
        ids.push_back(i);
        shapes.push_back(place_shape(var, pl.fx, pl.fy));
    }
    auto length = [&]() {
        double l = 0.0;
        for (const auto& s : shapes) {
            l = std::max(l, s.max_x);
        }
        return l;
    };
    rep.length_before = length();
    const double tol = 1e-6;
    const double check_tol = gap * 0.25;
    for (int round = 0; round < rounds; ++round) {
        for (int axis = 0; axis < 2; ++axis) {
            std::vector<size_t> order(shapes.size());
            for (size_t i = 0; i < order.size(); ++i) {
                order[i] = i;
            }
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return axis == 0 ? shapes[a].min_x < shapes[b].min_x : shapes[a].min_y < shapes[b].min_y;
            });
            for (size_t idx : order) {
                PlacedShape& s = shapes[idx];
                double d = axis == 0 ? s.min_x : s.min_y;
                auto consider = [&](const PlacedShape& o) {
                    const bool band = axis == 0 ? (o.max_y > s.min_y + tol && o.min_y < s.max_y - tol && o.min_x < s.max_x)
                                                : (o.max_x > s.min_x + tol && o.min_x < s.max_x - tol && o.min_y < s.max_y);
                    if (band) {
                        d = std::min(d, slide_distance(s, o, axis, tol));
                    }
                };
                for (size_t j = 0; j < shapes.size() && d > gap; ++j) {
                    if (j != idx) {
                        consider(shapes[j]);
                    }
                }
                for (size_t j = 0; j < obstacles.size() && d > gap; ++j) {
                    consider(obstacles[j]);
                }
                d -= gap;
                if (d <= gap) {
                    continue;
                }
                PlacedShape moved = s;
                translate(moved, axis == 0 ? -d : 0.0, axis == 0 ? 0.0 : -d);
                bool ok = moved.min_x >= -check_tol && moved.min_y >= -check_tol && moved.max_y <= sheet_h + check_tol;
                for (size_t j = 0; ok && j < shapes.size(); ++j) {
                    if (j != idx && shapes_overlap(moved, shapes[j], check_tol)) {
                        ok = false;
                    }
                }
                for (size_t j = 0; ok && j < obstacles.size(); ++j) {
                    if (shapes_overlap(moved, obstacles[j], check_tol)) {
                        ok = false;
                    }
                }
                if (!ok) {
                    ++rep.rejected;
                    continue;
                }
                s = std::move(moved);
                auto& pl = result.placements[ids[idx]];
                if (axis == 0) {
                    pl.fx -= d;
                } else {
                    pl.fy -= d;
                }
                ++rep.moves;
            }
        }
    }
    rep.length_after = length();
    double area = 0.0;
    for (const auto& pl : result.placements) {
        if (pl.placed) {
            area += parts[static_cast<size_t>(pl.part_index)].area_exact;
        }
    }
    double blocked = 0.0;
    if (defects.width == sheet_w && defects.height == sheet_h) {
        for (int y = 0; y < sheet_h; ++y) {
            for (int x = 0; x < sheet_w && x < rep.length_after; ++x) {
                if (defects.get(x, y)) {
                    blocked += std::min(1.0, rep.length_after - x);
                }
            }
        }
    }
    result.stats.exact_length = rep.length_after;
    if (rep.length_after > 0.0) {
        result.stats.exact_utilization = area / std::max(1.0, rep.length_after * sheet_h - blocked);
    }
    return rep;
}

GeometryReport verify_layout(
    const std::vector<PreparedPart>& parts,
    const NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    double tol) {
    GeometryReport rep;
    std::vector<PlacedShape> shapes;
    Bitboard check;
    check.resize(sheet_w, sheet_h);
    if (defects.width == sheet_w && defects.height == sheet_h) {
        check.words = defects.words;
    }
    for (const auto& pl : result.placements) {
        if (!pl.placed) {
            continue;
        }
        const auto& var = parts[static_cast<size_t>(pl.part_index)].variants[static_cast<size_t>(pl.rotation_index)];
        if (pl.x < 0 || pl.y < 0 || pl.x + var.width > sheet_w || pl.y + var.height > sheet_h) {
            ++rep.out_of_sheet;
            continue;
        }
        rep.bitboard_overlap_cells += overlap_count_bitboard(check, var.mask, pl.x, pl.y);
        stamp_bitboard(check, var.mask, pl.x, pl.y);
        PlacedShape s = place_shape(var, pl.fx, pl.fy);
        if (s.min_x < -tol || s.min_y < -tol || s.max_x > sheet_w + tol || s.max_y > sheet_h + tol) {
            ++rep.out_of_sheet;
        }
        if (defects.width == sheet_w && defects.height == sheet_h) {
            const int x0 = std::max(0, static_cast<int>(std::floor(s.min_x)));
            const int y0 = std::max(0, static_cast<int>(std::floor(s.min_y)));
            const int x1 = std::min(sheet_w - 1, static_cast<int>(std::ceil(s.max_x)));
            const int y1 = std::min(sheet_h - 1, static_cast<int>(std::ceil(s.max_y)));
            bool hit = false;
            for (int y = y0; y <= y1 && !hit; ++y) {
                for (int x = x0; x <= x1 && !hit; ++x) {
                    if (defects.get(x, y) && shapes_overlap(s, box_shape(x, y, x + 1, y + 1), tol)) {
                        hit = true;
                    }
                }
            }
            if (hit) {
                ++rep.defect_hits;
            }
        }
        shapes.push_back(std::move(s));
    }
    for (size_t i = 0; i < shapes.size(); ++i) {
        for (size_t j = i + 1; j < shapes.size(); ++j) {
            if (shapes_overlap(shapes[i], shapes[j], tol)) {
                ++rep.overlapping_pairs;
            }
        }
    }
    return rep;
}

}
