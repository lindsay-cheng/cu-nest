#pragma once

#include "cunest/types.hpp"

#include <string>
#include <vector>

namespace cunest {

std::vector<Polygon> make_kit_cnc_brackets();
std::vector<Polygon> make_kit_crystallography();
std::vector<Polygon> make_kit_workshop_dense();

std::vector<Polygon> load_polygons_from_svg(const std::string& path);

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
