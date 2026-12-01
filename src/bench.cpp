#include "cunest/bitboard.hpp"
#include "cunest/engine.hpp"
#include "cunest/esicup.hpp"
#include "cunest/geometry.hpp"
#include "cunest/kits.hpp"
#include "cunest/solver.hpp"
#include "cunest/svg_io.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace cunest;

struct Options {
    std::string mode = "kits";
    std::string backend = "both";
    std::vector<std::string> instances;
    std::string csv;
    std::string svg_dir;
    int threads = 0;
    int epochs = -1;
    int steps = -1;
    int islands = -1;
    int replicas = -1;
    int block = 0;
    int res = 160;
    double seconds = 0.0;
    double width_factor = 1.7;
    uint64_t seed = 42ULL;
};

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

void usage() {
    std::printf(
        "usage: cunest_bench [kits|esicup|scaling|profile] [options]\n"
        "  --backend cpu|cuda|both   backends to run (default both, cuda skipped when unavailable)\n"
        "  --instances a,b,c         esicup instance names (default all bundled)\n"
        "  --epochs N --steps N      parallel tempering epochs and SA steps per epoch\n"
        "  --islands N|auto          chain islands; auto fills the gpu (sm count x resident blocks)\n"
        "  --replicas N              temperatures per island (chains = islands * replicas)\n"
        "  --block 128|256|512       threads per chain block (default chosen from sheet size)\n"
        "  --seconds S               esicup wall clock budget per instance and backend\n"
        "  --res H                   esicup strip height in cells (default 160)\n"
        "  --threads N               cpu worker threads (default all cores)\n"
        "  --seed S                  rng seed\n"
        "  --csv FILE                append machine readable rows\n"
        "  --svg DIR                 write packed layouts as svg\n");
}

Options parse(int argc, char** argv) {
    Options o;
    int i = 1;
    if (i < argc && argv[i][0] != '-') {
        o.mode = argv[i++];
    }
    for (; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--backend") o.backend = next();
        else if (a == "--instances") o.instances = split(next(), ',');
        else if (a == "--csv") o.csv = next();
        else if (a == "--svg") o.svg_dir = next();
        else if (a == "--threads") o.threads = std::atoi(next().c_str());
        else if (a == "--epochs") o.epochs = std::atoi(next().c_str());
        else if (a == "--steps") o.steps = std::atoi(next().c_str());
        else if (a == "--islands") {
            const std::string v = next();
            o.islands = v == "auto" ? 0 : std::atoi(v.c_str());
            if (o.islands < 0 || (o.islands == 0 && v != "auto")) {
                usage();
                std::exit(2);
            }
        }
        else if (a == "--block") {
            o.block = std::atoi(next().c_str());
            if (!kern::valid_block(o.block)) {
                usage();
                std::exit(2);
            }
        }
        else if (a == "--replicas") o.replicas = std::atoi(next().c_str());
        else if (a == "--res") o.res = std::atoi(next().c_str());
        else if (a == "--seconds") o.seconds = std::atof(next().c_str());
        else if (a == "--width") o.width_factor = std::atof(next().c_str());
        else if (a == "--seed") o.seed = std::strtoull(next().c_str(), nullptr, 10);
        else {
            usage();
            std::exit(a == "--help" || a == "-h" ? 0 : 2);
        }
    }
    return o;
}

std::vector<Backend> backends(const Options& o) {
    std::vector<Backend> out;
    if (o.backend == "cpu" || o.backend == "both") {
        out.push_back(Backend::Cpu);
    }
    if ((o.backend == "cuda" || o.backend == "both") && cuda_backend_available()) {
        out.push_back(Backend::Cuda);
    }
    if (o.backend == "cuda" && !cuda_backend_available()) {
        std::printf("cuda backend requested but no device is available; running cpu\n");
        out.push_back(Backend::Cpu);
    }
    return out;
}

FlatProblem with_block(FlatProblem fp, const Options& o) {
    if (o.block > 0) {
        fp.block = o.block;
    }
    return fp;
}

EngineConfig chain_config(EngineConfig e, const Options& o, const FlatProblem& fp, int fallback) {
    e.islands = fallback;
    if (o.islands > 0) {
        e.islands = o.islands;
    } else if (o.islands == 0) {
        const int resident = cuda_resident_chains(fp);
        if (resident > 0) {
            e.islands = std::max(1, resident / std::max(1, e.replicas));
        }
    }
    return e;
}

void print_chains(const char* label, const EngineConfig& e, const FlatProblem& fp) {
    std::printf("%-20s chains %d (%d islands x %d replicas), block %d\n", label, e.islands * e.replicas, e.islands, e.replicas, fp.block);
}

const char* backend_tag(Backend b) {
    return b == Backend::Cuda ? "cuda" : "cpu";
}

void csv_row(const Options& o, const std::string& row) {
    if (o.csv.empty()) {
        return;
    }
    std::ifstream probe(o.csv);
    const bool fresh = !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
    probe.close();
    std::ofstream out(o.csv, std::ios::app);
    if (fresh) {
        out << "mode,case,backend,chains,epochs,steps,placed,total,length,util,exact_util,overlaps,evals,decodes,ms,evals_per_s,decodes_per_s,energy\n";
    }
    out << row << "\n";
}

struct RunOutput {
    NestResult result;
    EngineCounters counters;
    std::string name;
    int chains = 0;
};

RunOutput run_engine(
    const FlatProblem& fp,
    const std::vector<PreparedPart>& parts,
    const EngineConfig& ecfg,
    Backend b,
    int epochs,
    double seconds) {
    RunOutput out;
    auto engine = make_engine(fp, ecfg, b);
    out.name = engine->name();
    out.chains = ecfg.islands * ecfg.replicas;
    if (seconds > 0.0) {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
            engine->run(std::max(1, epochs));
        }
    } else {
        engine->run(epochs);
    }
    out.result = finish_result(fp, parts, *engine);
    out.counters = engine->counters();
    return out;
}

void print_header() {
    std::printf("%-20s %-22s %7s %9s %7s %7s %8s %4s %9s %9s %9s %8s\n",
                "case", "backend", "placed", "length", "cells%", "exact%", "compact%", "ovl", "time ms", "evals/s", "layouts/s", "ms/epoch");
}

void print_row(const std::string& label, const RunOutput& r, double length, double raster_exact, int overlaps) {
    const auto& s = r.result.stats;
    const double ms_epoch = r.counters.epochs > 0 ? r.counters.elapsed_ms / static_cast<double>(r.counters.epochs) : 0.0;
    std::printf("%-20s %-22s %3d/%-3d %9.2f %7.2f %7.2f %8.2f %4d %9.1f %8.1fM %9.0f %8.3f\n",
                label.c_str(), r.name.c_str(), s.placed_count, s.total_parts, length, s.utilization * 100.0,
                raster_exact * 100.0, s.exact_utilization * 100.0, overlaps, s.elapsed_ms, s.evals_per_sec / 1e6,
                s.decodes_per_sec, ms_epoch);
}

std::string row_csv(const std::string& mode, const std::string& label, Backend b, const RunOutput& r, double length, int overlaps, int epochs, int steps) {
    const auto& s = r.result.stats;
    std::ostringstream ss;
    ss << mode << "," << label << "," << backend_tag(b) << "," << r.chains << "," << epochs << "," << steps << ","
       << s.placed_count << "," << s.total_parts << "," << length << "," << s.utilization << "," << s.exact_utilization << ","
       << overlaps << "," << s.evals_total << "," << s.decodes_total << "," << s.elapsed_ms << "," << s.evals_per_sec << ","
       << s.decodes_per_sec << "," << s.energy;
    return ss.str();
}

int overlaps_of(const GeometryReport& g) {
    return g.overlapping_pairs + g.out_of_sheet + g.defect_hits + g.bitboard_overlap_cells;
}

int mode_kits(const Options& o) {
    struct Kit {
        const char* name;
        std::vector<Polygon> polys;
        bool defects;
    };
    const std::vector<Kit> kits = {
        {"cnc_brackets", make_kit_cnc_brackets(), false},
        {"cnc_brackets+defects", make_kit_cnc_brackets(), true},
        {"crystallography", make_kit_crystallography(), false},
        {"workshop_dense", make_kit_workshop_dense(), false},
        {"workshop+defects", make_kit_workshop_dense(), true},
    };
    const int sw = 384;
    const int sh = 224;
    EngineConfig base;
    base.replicas = o.replicas > 0 ? o.replicas : 8;
    base.steps_per_epoch = o.steps > 0 ? o.steps : 8;
    base.threads = o.threads;
    base.seed = o.seed;
    const int epochs = o.epochs > 0 ? o.epochs : 16;
    print_header();
    int bad = 0;
    for (const auto& k : kits) {
        const auto prep = prepare_parts(k.polys, 16, 1.0f, 1);
        Bitboard defects;
        defects.resize(sw, sh);
        if (k.defects) {
            paint_circle(defects, 110, 110, 26, true);
            paint_circle(defects, 220, 75, 22, true);
            paint_circle(defects, 300, 170, 18, true);
        }
        const FlatProblem fp = with_block(flatten_problem(prep, defects, sw, sh, 1, 1), o);
        const EngineConfig ecfg = chain_config(base, o, fp, 4);
        print_chains(k.name, ecfg, fp);
        std::vector<int64_t> energies;
        for (Backend b : backends(o)) {
            RunOutput r = run_engine(fp, prep, ecfg, b, epochs, 0.0);
            const double raster_exact = r.result.stats.exact_utilization;
            compact_layout(prep, r.result, defects, sw, sh, 3, 2e-3);
            const GeometryReport g = verify_layout(prep, r.result, defects, sw, sh, 1e-3);
            const int ov = overlaps_of(g);
            bad += ov;
            print_row(k.name, r, r.result.stats.exact_length, raster_exact, ov);
            csv_row(o, row_csv("kits", k.name, b, r, r.result.stats.used_width, ov, epochs, ecfg.steps_per_epoch));
            energies.push_back(r.result.stats.energy);
            if (!o.svg_dir.empty()) {
                export_packed_svg(o.svg_dir + "/" + k.name + "_" + backend_tag(b) + ".svg", k.polys, prep, r.result, defects, sw, sh, 1.0f);
            }
        }
        if (energies.size() == 2) {
            std::printf("%-22s parity cpu==cuda best energy: %s\n", "", energies[0] == energies[1] ? "yes" : "NO");
            bad += energies[0] == energies[1] ? 0 : 1;
        }
    }
    return bad == 0 ? 0 : 1;
}

int mode_esicup(const Options& o) {
    std::vector<std::string> names = o.instances.empty() ? esicup_instance_names() : o.instances;
    EngineConfig base;
    base.replicas = o.replicas > 0 ? o.replicas : 8;
    base.steps_per_epoch = o.steps > 0 ? o.steps : 16;
    base.threads = o.threads;
    base.seed = o.seed;
    base.t_hot = 1.5;
    base.t_cold = 0.01;
    const int epochs = o.epochs > 0 ? o.epochs : (o.seconds > 0.0 ? 4 : 40);
    print_header();
    int bad = 0;
    for (const auto& name : names) {
        Instance inst;
        try {
            inst = load_esicup_json(esicup_path(name));
        } catch (const std::exception& ex) {
            std::printf("%-22s load failed: %s\n", name.c_str(), ex.what());
            ++bad;
            continue;
        }
        const StripPlan plan = plan_strip(inst, o.res, o.width_factor, 40 * 1024);
        const auto prep = prepare_parts(inst.parts, 1, plan.scale, 0);
        Bitboard defects;
        defects.resize(plan.sheet_w, plan.sheet_h);
        const FlatProblem fp = with_block(flatten_problem(prep, defects, plan.sheet_w, plan.sheet_h, 1, 1), o);
        const EngineConfig ecfg = chain_config(base, o, fp, 4);
        print_chains(name.c_str(), ecfg, fp);
        std::vector<int64_t> energies;
        for (Backend b : backends(o)) {
            RunOutput r = run_engine(fp, prep, ecfg, b, epochs, o.seconds);
            const double raster_exact = inst.total_area / (r.result.stats.exact_length / plan.scale * inst.strip_height);
            compact_layout(prep, r.result, defects, plan.sheet_w, plan.sheet_h, 4, 2e-3);
            const GeometryReport g = verify_layout(prep, r.result, defects, plan.sheet_w, plan.sheet_h, 1e-3);
            const int ov = overlaps_of(g);
            bad += ov;
            const double length = r.result.stats.exact_length / plan.scale;
            r.result.stats.exact_utilization = inst.total_area / (length * inst.strip_height);
            print_row(name, r, length, raster_exact, ov);
            csv_row(o, row_csv("esicup", name, b, r, length, ov, static_cast<int>(r.counters.epochs), ecfg.steps_per_epoch));
            energies.push_back(r.result.stats.energy);
            if (r.result.stats.placed_count != r.result.stats.total_parts) {
                ++bad;
            }
            if (!o.svg_dir.empty()) {
                export_packed_svg(o.svg_dir + "/" + name + "_" + backend_tag(b) + ".svg", inst.parts, prep, r.result, defects, plan.sheet_w, plan.sheet_h, plan.scale);
            }
        }
        if (energies.size() == 2 && o.seconds <= 0.0) {
            std::printf("%-22s parity cpu==cuda best energy: %s\n", "", energies[0] == energies[1] ? "yes" : "NO");
            bad += energies[0] == energies[1] ? 0 : 1;
        }
    }
    return bad == 0 ? 0 : 1;
}

std::vector<Polygon> replicate(const std::vector<Polygon>& base, int count) {
    std::vector<Polygon> out;
    for (int i = 0; i < count; ++i) {
        Polygon p = base[static_cast<size_t>(i) % base.size()];
        p.id = i;
        out.push_back(std::move(p));
    }
    return out;
}

int mode_scaling(const Options& o) {
    struct Case {
        int sheet_w;
        int sheet_h;
        int parts;
        float scale;
    };
    const std::vector<Case> cases = {
        {256, 128, 24, 0.7f},
        {384, 224, 36, 1.0f},
        {512, 224, 72, 1.0f},
        {768, 256, 144, 1.0f},
        {1024, 256, 144, 1.3f},
    };
    const int batch = o.epochs > 0 ? o.epochs : 512;
    std::printf("identical batch decode workload: %d layouts per case, same orders on every backend\n", batch);
    std::printf("%-18s %6s %-26s %10s %10s %11s %10s %8s %6s\n",
                "sheet", "parts", "backend", "time ms", "ms/layout", "layouts/s", "evals/s", "speedup", "parity");
    const auto base = make_kit_workshop_dense();
    int bad = 0;
    for (const auto& c : cases) {
        const auto polys = replicate(base, c.parts);
        const auto prep = prepare_parts(polys, 16, c.scale, 1);
        Bitboard defects;
        defects.resize(c.sheet_w, c.sheet_h);
        const FlatProblem fp = with_block(flatten_problem(prep, defects, c.sheet_w, c.sheet_h, 1, 1), o);
        const size_t n = static_cast<size_t>(fp.num_parts);
        std::vector<int> orders(static_cast<size_t>(batch) * n);
        std::vector<int> genes(static_cast<size_t>(batch) * n, -1);
        const std::vector<int> init = initial_order(fp);
        kern::Rng rng{o.seed};
        for (int b = 0; b < batch; ++b) {
            int* ord = orders.data() + static_cast<size_t>(b) * n;
            std::copy(init.begin(), init.end(), ord);
            for (int k = 0; k < b % 17; ++k) {
                kern::mutate(ord, genes.data() + static_cast<size_t>(b) * n, fp.num_parts, fp.var_count.data(), rng);
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "%dx%d b%d", c.sheet_w, c.sheet_h, fp.block);
        const BatchDecode cpu = decode_batch_cpu(fp, orders, genes, batch, o.threads, false);
        const double cpu_rate = batch / (cpu.elapsed_ms * 1e-3);
        std::printf("%-18s %6d %-26s %10.1f %10.4f %11.0f %9.1fM %8s %6s\n", label, c.parts,
                    ("CPU-MT " + std::to_string(resolve_threads(o.threads)) + "T").c_str(), cpu.elapsed_ms,
                    cpu.elapsed_ms / batch, cpu_rate, cpu.evals / (cpu.elapsed_ms * 1e-3) / 1e6, "1.00x", "ref");
        if (cuda_backend_available() && o.backend != "cpu") {
            if (!cuda_problem_fits(fp)) {
                std::printf("%-18s %6d %-26s sheet exceeds shared memory budget\n", label, c.parts, "CUDA");
                continue;
            }
            decode_batch_cuda(fp, orders, genes, std::min(batch, 32), false);
            const BatchDecode gpu = decode_batch_cuda(fp, orders, genes, batch, false);
            const bool same = gpu.energies == cpu.energies && gpu.evals == cpu.evals;
            bad += same ? 0 : 1;
            const double gpu_rate = batch / (gpu.elapsed_ms * 1e-3);
            char sp[32];
            std::snprintf(sp, sizeof(sp), "%.2fx", gpu_rate / cpu_rate);
            std::printf("%-18s %6d %-26s %10.1f %10.4f %11.0f %9.1fM %8s %6s\n", label, c.parts,
                        ("CUDA " + cuda_device_name()).c_str(), gpu.elapsed_ms, gpu.elapsed_ms / batch, gpu_rate,
                        gpu.evals / (gpu.elapsed_ms * 1e-3) / 1e6, sp, same ? "exact" : "DIFF");
        }
    }
    return bad == 0 ? 0 : 1;
}

int mode_profile(const Options& o) {
    const std::string name = o.instances.empty() ? "shirts" : o.instances.front();
    const Instance inst = load_esicup_json(esicup_path(name));
    const StripPlan plan = plan_strip(inst, o.res, o.width_factor, 40 * 1024);
    const auto prep = prepare_parts(inst.parts, 1, plan.scale, 0);
    Bitboard defects;
    defects.resize(plan.sheet_w, plan.sheet_h);
    const FlatProblem fp = with_block(flatten_problem(prep, defects, plan.sheet_w, plan.sheet_h, 1, 1), o);
    EngineConfig ecfg;
    ecfg.replicas = o.replicas > 0 ? o.replicas : 8;
    ecfg = chain_config(ecfg, o, fp, 8);
    ecfg.steps_per_epoch = o.steps > 0 ? o.steps : 8;
    ecfg.threads = o.threads;
    ecfg.seed = o.seed;
    const int epochs = o.epochs > 0 ? o.epochs : 8;
    const Backend b = (o.backend == "cpu" || !cuda_backend_available()) ? Backend::Cpu : Backend::Cuda;
    auto engine = make_engine(fp, ecfg, b);
    engine->run(epochs);
    const EngineCounters c = engine->counters();
    std::printf("profile %s on %s: sheet %dx%d, block %d, %d chains, %d epochs x %d steps, %.1f ms, %llu layouts, %llu evals\n",
                name.c_str(), engine->name().c_str(), fp.sheet_w, fp.sheet_h, fp.block, ecfg.islands * ecfg.replicas, epochs,
                ecfg.steps_per_epoch, c.elapsed_ms, static_cast<unsigned long long>(c.decodes), static_cast<unsigned long long>(c.evals));
    return 0;
}

}

int main(int argc, char** argv) {
    const Options o = parse(argc, argv);
    std::printf("cu-nest bench | cuda: %s\n", cuda_backend_available() ? cuda_device_name().c_str() : "not available");
    if (o.mode == "kits") return mode_kits(o);
    if (o.mode == "esicup") return mode_esicup(o);
    if (o.mode == "scaling") return mode_scaling(o);
    if (o.mode == "profile") return mode_profile(o);
    usage();
    return 2;
}
