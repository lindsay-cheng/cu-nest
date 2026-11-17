#include "cunest/bitboard.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace cunest {

PartVariant rasterize_polygon(const Polygon& poly, int rot_idx, float angle_rad, float scale, int kerf_cells) {
    PartVariant out;
    out.rotation_index = rot_idx;
    out.angle_rad = angle_rad;

    if (poly.vertices.size() < 3) {
        return out;
    }

    const float c = std::cos(angle_rad);
    const float s = std::sin(angle_rad);

    std::vector<Vec2> rot(poly.vertices.size());
    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();

    for (size_t i = 0; i < poly.vertices.size(); ++i) {
        const float rx = (poly.vertices[i].x * c - poly.vertices[i].y * s) * scale;
        const float ry = (poly.vertices[i].x * s + poly.vertices[i].y * c) * scale;
        rot[i] = {rx, ry};
        min_x = std::min(min_x, rx);
        min_y = std::min(min_y, ry);
        max_x = std::max(max_x, rx);
        max_y = std::max(max_y, ry);
    }

    const float pad = static_cast<float>(std::max(0, kerf_cells));
    out.offset_x = min_x - pad;
    out.offset_y = min_y - pad;

    for (auto& v : rot) {
        v.x -= out.offset_x;
        v.y -= out.offset_y;
    }

    const int w = std::max(1, static_cast<int>(std::ceil(max_x - min_x + 2.0f * pad)) + 1);
    const int h = std::max(1, static_cast<int>(std::ceil(max_y - min_y + 2.0f * pad)) + 1);

    Bitboard raw;
    raw.resize(w, h);

    std::vector<float> nodes;
    nodes.reserve(rot.size());
    const size_t n = rot.size();

    for (int y = 0; y < h; ++y) {
        const float py = static_cast<float>(y) + 0.5f;
        nodes.clear();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const float yi = rot[i].y;
            const float yj = rot[j].y;
            if ((yi < py && yj >= py) || (yj < py && yi >= py)) {
                const float xi = rot[i].x;
                const float xj = rot[j].x;
                const float x = xi + (py - yi) / (yj - yi) * (xj - xi);
                nodes.push_back(x);
            }
        }
        std::sort(nodes.begin(), nodes.end());
        for (size_t k = 0; k + 1 < nodes.size(); k += 2) {
            int x0 = std::max(0, static_cast<int>(std::floor(nodes[k])));
            int x1 = std::min(w - 1, static_cast<int>(std::ceil(nodes[k + 1])));
            for (int x = x0; x <= x1; ++x) {
                raw.set(x, y);
            }
        }
    }

    if (kerf_cells > 0) {
        Bitboard dilated;
        dilated.resize(w, h);
        const int r2 = kerf_cells * kerf_cells;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (!raw.get(x, y)) {
                    continue;
                }
                for (int dy = -kerf_cells; dy <= kerf_cells; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= h) {
                        continue;
                    }
                    for (int dx = -kerf_cells; dx <= kerf_cells; ++dx) {
                        if (dx * dx + dy * dy > r2) {
                            continue;
                        }
                        const int nx = x + dx;
                        if (nx >= 0 && nx < w) {
                            dilated.set(nx, ny);
                        }
                    }
                }
            }
        }
        out.mask = std::move(dilated);
    } else {
        out.mask = std::move(raw);
    }

    out.width = w;
    out.height = h;
    out.area_cells = popcount_bitboard(out.mask);
    out.rotated_vertices = std::move(rot);
    return out;
}

std::vector<PreparedPart> prepare_parts(const std::vector<Polygon>& polys, int num_rotations, float scale, int kerf_cells) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    std::vector<PreparedPart> out;
    out.reserve(polys.size());

    for (size_t i = 0; i < polys.size(); ++i) {
        PreparedPart p;
        p.part_index = static_cast<int>(i);
        p.variants.reserve(static_cast<size_t>(num_rotations));
        for (int r = 0; r < num_rotations; ++r) {
            const float angle = (kTwoPi * static_cast<float>(r)) / static_cast<float>(num_rotations);
            p.variants.push_back(rasterize_polygon(polys[i], r, angle, scale, kerf_cells));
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
