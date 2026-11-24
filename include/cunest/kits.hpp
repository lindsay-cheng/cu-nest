#pragma once

#include "cunest/types.hpp"

#include <vector>

namespace cunest {

ColorRGB palette_color(int idx);

std::vector<Polygon> make_kit_cnc_brackets();
std::vector<Polygon> make_kit_crystallography();
std::vector<Polygon> make_kit_workshop_dense();

}
