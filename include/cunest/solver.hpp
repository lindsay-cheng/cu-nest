#pragma once

#include "cunest/engine.hpp"
#include "cunest/types.hpp"

#include <cstdint>
#include <vector>

namespace cunest {

struct SolverConfig {
    int sheet_width = 384;
    int sheet_height = 224;
    int x_step = 1;
    int y_step = 1;
    int islands = 4;
    int replicas = 8;
    int epochs = 24;
    int steps_per_epoch = 8;
    int threads = 0;
    uint64_t seed = 42ULL;
    double t_hot = 2.0;
    double t_cold = 0.02;
    bool use_cuda = true;
};

EngineConfig engine_config(const SolverConfig& cfg);

NestResult finish_result(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const Engine& engine);

NestResult solve_nesting_on(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg,
    Backend backend);

NestResult solve_nesting_cpu(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg);

NestResult solve_nesting_cuda(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg);

NestResult solve_nesting(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg);

}
