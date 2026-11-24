#pragma once

#include "cunest/types.hpp"

#include <cstdint>
#include <vector>

namespace cunest {

double polygon_area(const Polygon& poly);

Bitboard rasterize_rings(const std::vector<const Ring*>& rings, int w, int h);

Bitboard dilate_disk(const Bitboard& src, int radius);

PartVariant rasterize_polygon(const Polygon& poly, int rot_idx, float angle_rad, float scale, int kerf_cells);

std::vector<PreparedPart> prepare_parts(const std::vector<Polygon>& polys, int num_rotations, float scale, int kerf_cells);

bool collides_bitboard(const Bitboard& sheet, const Bitboard& part, int ox, int oy);

int overlap_count_bitboard(const Bitboard& sheet, const Bitboard& part, int ox, int oy);

void stamp_bitboard(Bitboard& sheet, const Bitboard& part, int ox, int oy);

void paint_circle(Bitboard& board, int cx, int cy, int radius, bool value);

int popcount_bitboard(const Bitboard& board);

std::vector<uint8_t> bitboard_to_bytes(const Bitboard& board);

bool collides_naive_bytes(
    const std::vector<uint8_t>& sheet,
    int sw,
    int sh,
    const std::vector<uint8_t>& part,
    int pw,
    int ph,
    int ox,
    int oy);

}
