#pragma once

#include "cunest/types.hpp"

#include <cstdint>
#include <vector>

namespace cunest {

struct SolverConfig {
    int sheet_width = 384;
    int sheet_height = 224;
    int x_step = 2;
    int y_step = 2;
    int num_islands = 8;
    int iterations = 64;
    uint64_t seed = 42ULL;
    bool use_cuda = true;
};

NestResult evaluate_order_blf_cpu(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const std::vector<int>& order,
    int sheet_w,
    int sheet_h,
    int x_step,
    int y_step,
    uint64_t& evals_out);

NestResult solve_nesting_cpu(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg);

bool cuda_backend_available();

NestResult solve_nesting_cuda(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg);

NestResult solve_nesting(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg);

}
