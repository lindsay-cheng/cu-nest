#pragma once

#include "cunest/types.hpp"

#include <vector>

namespace cunest {

struct PlacedShape {
    std::vector<Ring> rings;
    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;
};

double ring_signed_area(const Ring& r);

bool point_in_ring(const Ring& r, double x, double y);

Ring clean_ring(const Ring& r, float eps);

Ring simplify_ring(const Ring& r, float tol);

std::vector<Polygon> assemble_polygons(std::vector<Ring> rings);

PlacedShape place_shape(const PartVariant& v, double dx, double dy);

PlacedShape box_shape(double x0, double y0, double x1, double y1);

bool point_in_shape(const PlacedShape& s, double x, double y);

double boundary_distance(const PlacedShape& s, double x, double y);

bool shapes_overlap(const PlacedShape& a, const PlacedShape& b, double tol);

struct GeometryReport {
    int overlapping_pairs = 0;
    int out_of_sheet = 0;
    int defect_hits = 0;
    int bitboard_overlap_cells = 0;

    bool clean() const {
        return overlapping_pairs == 0 && out_of_sheet == 0 && defect_hits == 0 && bitboard_overlap_cells == 0;
    }
};

struct CompactionReport {
    double length_before = 0.0;
    double length_after = 0.0;
    int moves = 0;
    int rejected = 0;
};

CompactionReport compact_layout(
    const std::vector<PreparedPart>& parts,
    NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    int rounds,
    double gap);

GeometryReport verify_layout(
    const std::vector<PreparedPart>& parts,
    const NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    double tol);

}
