#include "cunest/solver.hpp"

namespace cunest {

EngineConfig engine_config(const SolverConfig& cfg) {
    EngineConfig e;
    e.islands = cfg.islands;
    e.replicas = cfg.replicas;
    e.steps_per_epoch = cfg.steps_per_epoch;
    e.threads = cfg.threads;
    e.seed = cfg.seed;
    e.t_hot = cfg.t_hot;
    e.t_cold = cfg.t_cold;
    return e;
}

NestResult finish_result(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const Engine& engine) {
    std::vector<int> order;
    std::vector<int> genes;
    engine.best_state(order, genes);
    NestResult res = decode_result(fp, parts, order, genes);
    const EngineCounters c = engine.counters();
    res.stats.backend = engine.name();
    res.stats.evals_total = c.evals;
    res.stats.decodes_total = c.decodes;
    res.stats.iterations = c.decodes;
    res.stats.elapsed_ms = c.elapsed_ms;
    const double sec = c.elapsed_ms * 1e-3;
    res.stats.evals_per_sec = sec > 0.0 ? static_cast<double>(c.evals) / sec : 0.0;
    res.stats.decodes_per_sec = sec > 0.0 ? static_cast<double>(c.decodes) / sec : 0.0;
    return res;
}

NestResult solve_nesting_on(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg,
    Backend backend) {
    const FlatProblem fp = flatten_problem(parts, defects, cfg.sheet_width, cfg.sheet_height, cfg.x_step, cfg.y_step);
    auto engine = make_engine(fp, engine_config(cfg), backend);
    engine->run(cfg.epochs);
    return finish_result(fp, parts, *engine);
}

NestResult solve_nesting_cpu(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    return solve_nesting_on(parts, defects, cfg, Backend::Cpu);
}

NestResult solve_nesting_cuda(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    return solve_nesting_on(parts, defects, cfg, Backend::Cuda);
}

NestResult solve_nesting(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    const SolverConfig& cfg) {
    return solve_nesting_on(parts, defects, cfg, cfg.use_cuda ? Backend::Cuda : Backend::Cpu);
}

}
