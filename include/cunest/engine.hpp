#pragma once

#include "cunest/kernel.hpp"
#include "cunest/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cunest {

struct FlatProblem {
    int sheet_w = 0;
    int sheet_h = 0;
    int sheet_wpr = 0;
    int num_parts = 0;
    int x_step = 1;
    int y_step = 1;
    std::vector<int32_t> var_begin;
    std::vector<int32_t> var_count;
    std::vector<int32_t> part_min_w;
    std::vector<int32_t> part_nx;
    std::vector<int32_t> part_area;
    std::vector<kern::Variant> variants;
    std::vector<uint64_t> words;
    std::vector<uint64_t> defects;
    std::vector<uint16_t> colrun;
    std::vector<uint16_t> defect_maxrun;
    int ck_every = 1;
    int num_ck = 0;
    int block = kern::kMinBlock;

    kern::ProblemView view() const;
    void set_defects(const std::vector<uint64_t>& words_in);
    size_t ck_entries() const { return 2 * static_cast<size_t>(num_ck + 1); }
    size_t sheet_words() const { return static_cast<size_t>(sheet_wpr) * static_cast<size_t>(sheet_h); }
};

FlatProblem flatten_problem(
    const std::vector<PreparedPart>& parts,
    const Bitboard& defects,
    int sheet_w,
    int sheet_h,
    int x_step,
    int y_step);

enum class Backend { Cpu, Cuda };

struct EngineConfig {
    int islands = 4;
    int replicas = 8;
    int steps_per_epoch = 16;
    int threads = 0;
    uint64_t seed = 42ULL;
    double t_hot = 2.0;
    double t_cold = 0.02;
};

struct EngineCounters {
    uint64_t evals = 0;
    uint64_t decodes = 0;
    uint64_t epochs = 0;
    uint64_t swaps_tried = 0;
    uint64_t swaps_accepted = 0;
    double elapsed_ms = 0.0;
};

struct EngineState {
    int num_parts = 0;
    int slots = 0;
    int islands = 0;
    int replicas = 0;
    std::vector<int> orders;
    std::vector<int> genes;
    std::vector<int64_t> energy;
    std::vector<int> best_orders;
    std::vector<int> best_genes;
    std::vector<int64_t> best_energy;
    std::vector<int> slot_state;
    std::vector<uint64_t> slot_rng;
    std::vector<uint64_t> island_rng;
    std::vector<int64_t> beta;
    std::vector<uint8_t> owner;
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual void run(int epochs) = 0;
    virtual void set_defects(const std::vector<uint64_t>& defects) = 0;
    virtual int64_t best_energy() const = 0;
    virtual void best_state(std::vector<int>& order, std::vector<int>& genes) const = 0;
    virtual EngineState snapshot() const = 0;
    virtual EngineCounters counters() const = 0;
    virtual std::string name() const = 0;
};

const std::vector<uint32_t>& neglog_table();
std::vector<int64_t> beta_ladder(const EngineConfig& cfg);
std::vector<int> initial_order(const FlatProblem& fp);
EngineState make_initial_state(const FlatProblem& fp, const EngineConfig& cfg);

int64_t decode_layout(
    const kern::ProblemView& pv,
    const int* order,
    const int* genes,
    int k0,
    const kern::CkStore* ck,
    const uint8_t* owner,
    uint64_t* sheet,
    uint16_t* maxrun,
    Placement* out,
    uint64_t& evals);

NestResult decode_result(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const std::vector<int>& order,
    const std::vector<int>& genes);

NestResult finish_result(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const Engine& engine);

std::unique_ptr<Engine> make_cpu_engine(const FlatProblem& fp, const EngineConfig& cfg);
std::unique_ptr<Engine> make_cuda_engine(const FlatProblem& fp, const EngineConfig& cfg);
std::unique_ptr<Engine> make_engine(const FlatProblem& fp, const EngineConfig& cfg, Backend backend);

bool cuda_backend_available();
std::string cuda_device_name();
bool cuda_problem_fits(const FlatProblem& fp);
int cuda_resident_chains(const FlatProblem& fp);

struct BatchDecode {
    std::vector<int64_t> energies;
    std::vector<Placement> placements;
    uint64_t evals = 0;
    double elapsed_ms = 0.0;
};

BatchDecode decode_batch_cpu(
    const FlatProblem& fp,
    const std::vector<int>& orders,
    const std::vector<int>& genes,
    int count,
    int threads,
    bool keep_placements);

BatchDecode decode_batch_cuda(
    const FlatProblem& fp,
    const std::vector<int>& orders,
    const std::vector<int>& genes,
    int count,
    bool keep_placements);

int resolve_threads(int requested);

}
