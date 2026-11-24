#pragma once

#include "cunest/types.hpp"

#include <string>
#include <vector>

namespace cunest {

struct SvgLoadOptions {
    float flatten_tolerance = 0.0f;
    float simplify_tolerance = 0.0f;
};

std::vector<Polygon> load_polygons_from_svg(const std::string& path, const SvgLoadOptions& opts = {});

float fit_scale_to_sheet(const std::vector<Polygon>& polys, int sheet_w, int sheet_h, double target_fill);

bool export_packed_svg(
    const std::string& path,
    const std::vector<Polygon>& polys,
    const std::vector<PreparedPart>& prepared,
    const NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    float scale);

bool write_ppm_snapshot(
    const std::string& path,
    const std::vector<Polygon>& polys,
    const std::vector<PreparedPart>& prepared,
    const NestResult& result,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    int out_w,
    int out_h);

}
