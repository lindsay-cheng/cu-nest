#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cunest {

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

using Ring = std::vector<Vec2>;

struct ColorRGB {
    uint8_t r = 180;
    uint8_t g = 180;
    uint8_t b = 180;
};

struct Polygon {
    int id = 0;
    std::string name;
    Ring vertices;
    ColorRGB color;
    std::vector<Ring> holes;
    std::vector<float> rotations_deg;
};

struct Bitboard {
    int width = 0;
    int height = 0;
    int words_per_row = 0;
    std::vector<uint64_t> words;

    void resize(int w, int h) {
        width = w;
        height = h;
        words_per_row = (w + 63) / 64;
        words.assign(static_cast<size_t>(words_per_row) * static_cast<size_t>(h), 0ULL);
    }

    void clear() {
        std::fill(words.begin(), words.end(), 0ULL);
    }

    bool get(int x, int y) const {
        if (x < 0 || y < 0 || x >= width || y >= height) {
            return false;
        }
        return (words[static_cast<size_t>(y) * words_per_row + (x >> 6)] >> (x & 63)) & 1ULL;
    }

    void set(int x, int y) {
        if (x < 0 || y < 0 || x >= width || y >= height) {
            return;
        }
        words[static_cast<size_t>(y) * words_per_row + (x >> 6)] |= (1ULL << (x & 63));
    }

    void reset(int x, int y) {
        if (x < 0 || y < 0 || x >= width || y >= height) {
            return;
        }
        words[static_cast<size_t>(y) * words_per_row + (x >> 6)] &= ~(1ULL << (x & 63));
    }
};

struct PartVariant {
    int rotation_index = 0;
    float angle_rad = 0.0f;
    int width = 0;
    int height = 0;
    int area_cells = 0;
    float offset_x = 0.0f;
    float offset_y = 0.0f;
    Bitboard mask;
    Ring rotated_vertices;
    std::vector<Ring> rotated_holes;
};

struct PreparedPart {
    int part_index = 0;
    int area_cells = 0;
    double area_exact = 0.0;
    std::vector<PartVariant> variants;
};

struct Placement {
    int part_index = -1;
    int rotation_index = 0;
    int x = 0;
    int y = 0;
    bool placed = false;
    double fx = 0.0;
    double fy = 0.0;
};

struct SolveStats {
    double utilization = 0.0;
    double full_sheet_utilization = 0.0;
    double exact_utilization = 0.0;
    double exact_length = 0.0;
    int placed_count = 0;
    int total_parts = 0;
    int used_width = 0;
    int overlap_cells = 0;
    int64_t energy = 0;
    uint64_t evals_total = 0;
    uint64_t decodes_total = 0;
    double evals_per_sec = 0.0;
    double decodes_per_sec = 0.0;
    uint64_t iterations = 0;
    double elapsed_ms = 0.0;
    std::string backend = "CPU-MT";
};

struct NestResult {
    std::vector<Placement> placements;
    SolveStats stats;
};

}
