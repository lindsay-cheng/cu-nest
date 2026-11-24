#pragma once

#include "cunest/types.hpp"

#include <string>
#include <vector>

namespace cunest {

struct Instance {
    std::string name;
    double strip_height = 0.0;
    double total_area = 0.0;
    int item_types = 0;
    std::vector<Polygon> parts;
};

Instance load_esicup_json(const std::string& path);

struct StripPlan {
    float scale = 1.0f;
    int sheet_w = 0;
    int sheet_h = 0;
};

StripPlan plan_strip(const Instance& inst, int target_h_cells, double width_factor, size_t sheet_byte_budget);

std::string default_data_dir();

std::vector<std::string> esicup_instance_names();

std::string esicup_path(const std::string& name);

}
