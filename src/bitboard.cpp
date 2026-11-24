#include "cunest/bitboard.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace cunest {

namespace {

constexpr float kEps = 1e-4f;

void cover_row_edges(const Ring& ring, float y0, int w, std::vector<uint8_t>& row) {
    const size_t n = ring.size();
    const float y1 = y0 + 1.0f;
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const Vec2 a = ring[j];
        const Vec2 b = ring[i];
        const float ylo = std::min(a.y, b.y);
        const float yhi = std::max(a.y, b.y);
        if (yhi <= y0 + kEps || ylo >= y1 - kEps) {
            continue;
        }
        float xa = 0.0f;
        float xb = 0.0f;
        if (b.y == a.y) {
            xa = std::min(a.x, b.x);
            xb = std::max(a.x, b.x);
        } else {
            const float yc0 = std::max(ylo, y0);
            const float yc1 = std::min(yhi, y1);
            const float inv = (b.x - a.x) / (b.y - a.y);
            const float x0 = a.x + (yc0 - a.y) * inv;
            const float x1 = a.x + (yc1 - a.y) * inv;
            xa = std::min(x0, x1);
            xb = std::max(x0, x1);
        }
        const int c0 = std::max(0, static_cast<int>(std::floor(xa + kEps)));
        const int c1 = std::min(w - 1, static_cast<int>(std::floor(xb - kEps)));
        for (int c = c0; c <= c1; ++c) {
            row[static_cast<size_t>(c)] = 1;
        }
    }
}

void cover_row_interior(const std::vector<const Ring*>& rings, float yc, int w, std::vector<float>& nodes, std::vector<uint8_t>& row) {
    nodes.clear();
    for (const Ring* ring : rings) {
        const size_t n = ring->size();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const Vec2 a = (*ring)[j];
            const Vec2 b = (*ring)[i];
            if ((a.y < yc && b.y >= yc) || (b.y < yc && a.y >= yc)) {
                nodes.push_back(a.x + (yc - a.y) / (b.y - a.y) * (b.x - a.x));
            }
        }
    }
    std::sort(nodes.begin(), nodes.end());
    for (size_t k = 0; k + 1 < nodes.size(); k += 2) {
        const int c0 = std::max(0, static_cast<int>(std::ceil(nodes[k] - 0.5f)));
        const int c1 = std::min(w - 1, static_cast<int>(std::floor(nodes[k + 1] - 0.5f)));
        for (int c = c0; c <= c1; ++c) {
            row[static_cast<size_t>(c)] = 1;
        }
    }
}

Ring transform_ring(const Ring& src, float c, float s, float scale) {
    Ring out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        out[i] = {(src[i].x * c - src[i].y * s) * scale, (src[i].x * s + src[i].y * c) * scale};
    }
    return out;
}

double ring_signed_area(const Ring& r) {
    double a = 0.0;
    const size_t n = r.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        a += static_cast<double>(r[j].x) * r[i].y - static_cast<double>(r[i].x) * r[j].y;
    }
    return 0.5 * a;
}

}

double polygon_area(const Polygon& poly) {
    double a = std::abs(ring_signed_area(poly.vertices));
    for (const auto& h : poly.holes) {
        a -= std::abs(ring_signed_area(h));
    }
    return std::max(0.0, a);
}

Bitboard rasterize_rings(const std::vector<const Ring*>& rings, int w, int h) {
    Bitboard out;
    out.resize(w, h);
    std::vector<uint8_t> row(static_cast<size_t>(w));
    std::vector<float> nodes;
    for (int y = 0; y < h; ++y) {
        std::fill(row.begin(), row.end(), 0);
        const float y0 = static_cast<float>(y);
        for (const Ring* ring : rings) {
            if (ring->size() >= 2) {
                cover_row_edges(*ring, y0, w, row);
            }
        }
        cover_row_interior(rings, y0 + 0.5f, w, nodes, row);
        for (int x = 0; x < w; ++x) {
            if (row[static_cast<size_t>(x)]) {
                out.set(x, y);
            }
        }
    }
    return out;
}

Bitboard dilate_disk(const Bitboard& src, int radius) {
    if (radius <= 0) {
        return src;
    }
    Bitboard out;
    out.resize(src.width, src.height);
    const int r2 = radius * radius;
    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            if (!src.get(x, y)) {
                continue;
            }
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dx = -radius; dx <= radius; ++dx) {
                    if (dx * dx + dy * dy <= r2) {
                        out.set(x + dx, y + dy);
                    }
                }
            }
        }
    }
    return out;
}

PartVariant rasterize_polygon(const Polygon& poly, int rot_idx, float angle_rad, float scale, int kerf_cells) {
    PartVariant out;
    out.rotation_index = rot_idx;
    out.angle_rad = angle_rad;

    if (poly.vertices.size() < 3) {
        return out;
    }

    const float c = std::cos(angle_rad);
    const float s = std::sin(angle_rad);
    Ring outer = transform_ring(poly.vertices, c, s, scale);
    std::vector<Ring> holes;
    holes.reserve(poly.holes.size());
    for (const auto& hring : poly.holes) {
        holes.push_back(transform_ring(hring, c, s, scale));
    }

    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();
    for (const auto& v : outer) {
        min_x = std::min(min_x, v.x);
        min_y = std::min(min_y, v.y);
        max_x = std::max(max_x, v.x);
        max_y = std::max(max_y, v.y);
    }

    const int pad = std::max(0, kerf_cells);
    out.offset_x = min_x - static_cast<float>(pad);
    out.offset_y = min_y - static_cast<float>(pad);
    auto shift = [&](Ring& r) {
        for (auto& v : r) {
            v.x -= out.offset_x;
            v.y -= out.offset_y;
        }
    };
    shift(outer);
    for (auto& hr : holes) {
        shift(hr);
    }

    const int w = std::max(1, static_cast<int>(std::ceil(max_x - min_x - kEps)) + 2 * pad);
    const int h = std::max(1, static_cast<int>(std::ceil(max_y - min_y - kEps)) + 2 * pad);

    std::vector<const Ring*> rings;
    rings.push_back(&outer);
    for (const auto& hr : holes) {
        rings.push_back(&hr);
    }
    out.mask = dilate_disk(rasterize_rings(rings, w, h), kerf_cells);
    out.width = w;
    out.height = h;
    out.area_cells = popcount_bitboard(out.mask);
    out.rotated_vertices = std::move(outer);
    out.rotated_holes = std::move(holes);
    return out;
}

std::vector<PreparedPart> prepare_parts(const std::vector<Polygon>& polys, int num_rotations, float scale, int kerf_cells) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    constexpr float kDegToRad = 0.01745329251994329577f;
    std::vector<PreparedPart> out;
    out.reserve(polys.size());

    for (size_t i = 0; i < polys.size(); ++i) {
        PreparedPart p;
        p.part_index = static_cast<int>(i);
        p.area_exact = polygon_area(polys[i]) * static_cast<double>(scale) * static_cast<double>(scale);
        std::vector<float> angles;
        if (!polys[i].rotations_deg.empty()) {
            for (float d : polys[i].rotations_deg) {
                angles.push_back(d * kDegToRad);
            }
        } else {
            const int nr = std::max(1, num_rotations);
            for (int r = 0; r < nr; ++r) {
                angles.push_back(kTwoPi * static_cast<float>(r) / static_cast<float>(nr));
            }
        }
        for (size_t r = 0; r < angles.size(); ++r) {
            PartVariant v = rasterize_polygon(polys[i], static_cast<int>(r), angles[r], scale, kerf_cells);
            const bool dup = std::any_of(p.variants.begin(), p.variants.end(), [&](const PartVariant& o) {
                return o.width == v.width && o.height == v.height && o.mask.words == v.mask.words;
            });
            if (!dup) {
                v.rotation_index = static_cast<int>(p.variants.size());
                p.variants.push_back(std::move(v));
            }
        }
        p.area_cells = p.variants.empty() ? 0 : p.variants[0].area_cells;
        out.push_back(std::move(p));
    }
    return out;
}

bool collides_bitboard(const Bitboard& sheet, const Bitboard& part, int ox, int oy) {
    if (ox < 0 || oy < 0 || ox + part.width > sheet.width || oy + part.height > sheet.height) {
        return true;
    }

    const int word_off = ox >> 6;
    const int bit_shift = ox & 63;
    const int inv_shift = 64 - bit_shift;
    const int sw = sheet.words_per_row;
    const int pw = part.words_per_row;

    if (bit_shift == 0) {
        for (int y = 0; y < part.height; ++y) {
            const uint64_t* srow = sheet.words.data() + static_cast<size_t>(oy + y) * sw + word_off;
            const uint64_t* prow = part.words.data() + static_cast<size_t>(y) * pw;
            for (int w = 0; w < pw; ++w) {
                if (srow[w] & prow[w]) {
                    return true;
                }
            }
        }
        return false;
    }

    for (int y = 0; y < part.height; ++y) {
        const uint64_t* srow = sheet.words.data() + static_cast<size_t>(oy + y) * sw + word_off;
        const uint64_t* prow = part.words.data() + static_cast<size_t>(y) * pw;
        for (int w = 0; w < pw; ++w) {
            const uint64_t v = prow[w];
            if (v == 0ULL) {
                continue;
            }
            if (srow[w] & (v << bit_shift)) {
                return true;
            }
            if (word_off + w + 1 < sw) {
                if (srow[w + 1] & (v >> inv_shift)) {
                    return true;
                }
            }
        }
    }
    return false;
}

int overlap_count_bitboard(const Bitboard& sheet, const Bitboard& part, int ox, int oy) {
    if (ox < 0 || oy < 0 || ox + part.width > sheet.width || oy + part.height > sheet.height) {
        return part.width * part.height;
    }

    const int word_off = ox >> 6;
    const int bit_shift = ox & 63;
    const int inv_shift = 64 - bit_shift;
    const int sw = sheet.words_per_row;
    const int pw = part.words_per_row;
    int total = 0;

    if (bit_shift == 0) {
        for (int y = 0; y < part.height; ++y) {
            const uint64_t* srow = sheet.words.data() + static_cast<size_t>(oy + y) * sw + word_off;
            const uint64_t* prow = part.words.data() + static_cast<size_t>(y) * pw;
            for (int w = 0; w < pw; ++w) {
                total += std::popcount(srow[w] & prow[w]);
            }
        }
        return total;
    }

    for (int y = 0; y < part.height; ++y) {
        const uint64_t* srow = sheet.words.data() + static_cast<size_t>(oy + y) * sw + word_off;
        const uint64_t* prow = part.words.data() + static_cast<size_t>(y) * pw;
        for (int w = 0; w < pw; ++w) {
            const uint64_t v = prow[w];
            if (v == 0ULL) {
                continue;
            }
            total += std::popcount(srow[w] & (v << bit_shift));
            if (word_off + w + 1 < sw) {
                total += std::popcount(srow[w + 1] & (v >> inv_shift));
            }
        }
    }
    return total;
}

void stamp_bitboard(Bitboard& sheet, const Bitboard& part, int ox, int oy) {
    if (ox < 0 || oy < 0 || ox + part.width > sheet.width || oy + part.height > sheet.height) {
        return;
    }

    const int word_off = ox >> 6;
    const int bit_shift = ox & 63;
    const int inv_shift = 64 - bit_shift;
    const int sw = sheet.words_per_row;
    const int pw = part.words_per_row;

    if (bit_shift == 0) {
        for (int y = 0; y < part.height; ++y) {
            uint64_t* srow = sheet.words.data() + static_cast<size_t>(oy + y) * sw + word_off;
            const uint64_t* prow = part.words.data() + static_cast<size_t>(y) * pw;
            for (int w = 0; w < pw; ++w) {
                srow[w] |= prow[w];
            }
        }
        return;
    }

    for (int y = 0; y < part.height; ++y) {
        uint64_t* srow = sheet.words.data() + static_cast<size_t>(oy + y) * sw + word_off;
        const uint64_t* prow = part.words.data() + static_cast<size_t>(y) * pw;
        for (int w = 0; w < pw; ++w) {
            const uint64_t v = prow[w];
            if (v == 0ULL) {
                continue;
            }
            srow[w] |= (v << bit_shift);
            if (word_off + w + 1 < sw) {
                srow[w + 1] |= (v >> inv_shift);
            }
        }
    }
}

void paint_circle(Bitboard& board, int cx, int cy, int radius, bool value) {
    const int r2 = radius * radius;
    const int y0 = std::max(0, cy - radius);
    const int y1 = std::min(board.height - 1, cy + radius);
    const int x0 = std::max(0, cx - radius);
    const int x1 = std::min(board.width - 1, cx + radius);
    for (int y = y0; y <= y1; ++y) {
        const int dy = y - cy;
        for (int x = x0; x <= x1; ++x) {
            const int dx = x - cx;
            if (dx * dx + dy * dy <= r2) {
                if (value) {
                    board.set(x, y);
                } else {
                    board.reset(x, y);
                }
            }
        }
    }
}

int popcount_bitboard(const Bitboard& board) {
    int total = 0;
    for (uint64_t w : board.words) {
        total += std::popcount(w);
    }
    return total;
}

std::vector<uint8_t> bitboard_to_bytes(const Bitboard& board) {
    std::vector<uint8_t> out(static_cast<size_t>(board.width) * board.height, 0);
    for (int y = 0; y < board.height; ++y) {
        for (int x = 0; x < board.width; ++x) {
            out[static_cast<size_t>(y) * board.width + x] = board.get(x, y) ? 1 : 0;
        }
    }
    return out;
}

bool collides_naive_bytes(
    const std::vector<uint8_t>& sheet,
    int sw,
    int sh,
    const std::vector<uint8_t>& part,
    int pw,
    int ph,
    int ox,
    int oy) {
    if (ox < 0 || oy < 0 || ox + pw > sw || oy + ph > sh) {
        return true;
    }
    for (int y = 0; y < ph; ++y) {
        for (int x = 0; x < pw; ++x) {
            if (part[static_cast<size_t>(y) * pw + x] &&
                sheet[static_cast<size_t>(oy + y) * sw + (ox + x)]) {
                return true;
            }
        }
    }
    return false;
}

}
