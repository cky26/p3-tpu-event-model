// sim_main.cpp — CLI driver for sP3.
// New in this version: --sweep FILE runs multiple hardware configs in-process,
// reusing the same compiled schedule across all of them via Simulation::reconfigure().

#include "config/arch_config.h"
#include "config/topology_spec.h"
#include "schedule/schedule_source.h"
#include "schedule/workload_registry.h"
#include "schedule/tiler.h"
#include "schedule/llama_schedule.h"
#include "sim/simulation.h"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace sim;
using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Concrete IScheduleSource implementations
// ---------------------------------------------------------------------------

struct YamlScheduleSource : IScheduleSource {
    std::string path_;
    explicit YamlScheduleSource(const std::string& p) : path_(p) {}
    Schedule build(const ArchConfig& arch, bool /*m*/) override {
        return Tiler::expand_gemm_subtiles(Schedule::from_yaml_file(path_), arch);
    }
    std::string describe() const override { return "yaml: " + path_; }
};

struct TilerScheduleSource : IScheduleSource {
    std::string path_;
    explicit TilerScheduleSource(const std::string& p) : path_(p) {}
    Schedule build(const ArchConfig& arch, bool /*m*/) override {
        WorkloadGemm wl = Tiler::from_yaml_file(path_);
        TileDecomposition td = Tiler::decompose(wl, arch);
        Tiler::print_decomposition(td);
        Schedule s; s.instructions = td.instructions; return s;
    }
    std::string describe() const override { return "workload (tiler): " + path_; }
};

struct LlamaScheduleSource : IScheduleSource {
    LlamaScheduleConfig cfg_;
    explicit LlamaScheduleSource(const std::string& path)
        : cfg_(llama_config_from_yaml_file(path)) {}
    Schedule build(const ArchConfig& arch, bool minimal) override {
        cfg_.dtype_bytes = arch.systolic.precision=="FP8" ? 1 :
                           arch.systolic.precision=="FP32" ? 4 : 2;
        if (cfg_.sram_kv_capacity_kb == 0)
            cfg_.sram_kv_capacity_kb = arch.sram.ibuf_kb + arch.sram.obuf_kb;
        return Tiler::expand_gemm_subtiles(build_llama_schedule(cfg_, minimal), arch);
    }
    std::string describe() const override { return "llama mode=" + cfg_.mode; }
};

static void register_default_workloads() {
    auto& reg = WorkloadRegistry::global();
    reg.register_type("--schedule",
        [](const std::string& p){ return std::make_unique<YamlScheduleSource>(p); });
    reg.register_type("--workload",
        [](const std::string& p){ return std::make_unique<TilerScheduleSource>(p); });
    reg.register_type("--llama-workload",
        [](const std::string& p){ return std::make_unique<LlamaScheduleSource>(p); });
}

// ---------------------------------------------------------------------------
// Metrics printing
// ---------------------------------------------------------------------------

static void print_metrics(const ArchConfig& arch,
                           const TopologySpec& topo,
                           const Simulation::Result& r) {
    std::cout << "\n== metrics ==\n";
    for (const auto& [pool, util] : r.pool_utilization)
        std::cout << "  " << pool << "  util=" << std::setprecision(1)
                  << std::fixed << (util*100.0) << "%\n";

    const double bidir = arch.systolic.bidirectional ? 2.0 : 1.0;
    const double peak_macs = static_cast<double>(arch.systolic.rows)
        * arch.systolic.cols * arch.systolic_units * bidir;
    const double hbm_bpc = [&]{
        const LinkSpec* l = topo.find_link("HBM","dma");
        return l ? l->bandwidth_bpc(arch.clock_ghz)
                 : arch.hbm_bytes_per_cycle()*arch.dma.channels;
    }();
    const double comp_cyc = peak_macs > 0
        ? std::ceil(static_cast<double>(r.total_macs)/peak_macs) : 0.0;
    const double mem_cyc = hbm_bpc > 0
        ? std::ceil(static_cast<double>(r.total_hbm_bytes)/hbm_bpc) : 0.0;
    const double bound = std::max(comp_cyc, mem_cyc);

    std::cout << "  MACs=" << r.total_macs
              << "  HBM_bytes=" << r.total_hbm_bytes << "\n"
              << "  roofline: compute=" << comp_cyc << "cyc"
              << "  memory=" << mem_cyc << "cyc"
              << "  bound=" << bound
              << " (" << (comp_cyc>=mem_cyc?"compute":"memory") << "-bound)\n";
    if (r.final_cycle > 0)
        std::cout << "  efficiency=" << std::setprecision(1)
                  << (100.0*bound/static_cast<double>(r.final_cycle)) << "%\n";

    std::cout << "  instr_kinds: compute=" << r.compute_instr_count
              << "  memory=" << r.memory_instr_count
              << "  comm=" << r.comm_instr_count << "\n";

    if (topo.model_sram)
        std::cout << "  sram: peak=" << r.sram_peak_bytes
                  << "B  spills=" << r.sram_spills << "\n";
}

// ---------------------------------------------------------------------------
// --sweep FILE: in-process hardware config sweep
//
// Sweep YAML format:
//   workload_flag: "--llama-workload"       # or --schedule / --workload
//   workload_path: "workloads/llama_8B.yaml"
//   output_csv:    "sweep_results.csv"      # optional
//   configs:
//     - configs/edge_dev.yaml
//     - configs/default.yaml
//     - configs/datacenter.yaml
//
// The schedule is built once against the first config then reused across all
// configs via Simulation::reconfigure(). For large models this saves hours
// vs the old sweep.py which relaunched the binary for every config.
// ---------------------------------------------------------------------------

static void run_sweep(const std::string& sweep_file) {
    const YAML::Node root = YAML::LoadFile(sweep_file);
    const std::string wl_flag = root["workload_flag"].as<std::string>();
    const std::string wl_path = root["workload_path"].as<std::string>();
    const bool  no_trace = root["no_trace"] ? root["no_trace"].as<bool>() : true;

    std::vector<std::string> config_paths;
    for (const auto& n : root["configs"])
        config_paths.push_back(n.as<std::string>());
    if (config_paths.empty()) {
        std::cerr << "sweep: no configs listed in " << sweep_file << "\n";
        return;
    }

    const std::string csv_path = root["output_csv"]
        ? root["output_csv"].as<std::string>() : "";

    // Build the schedule using the FIRST config (determines tiling/precision)
    const ArchConfig first_arch = ArchConfig::from_yaml_file(config_paths[0]);
    auto source = WorkloadRegistry::global().load(wl_flag, wl_path);
    std::cout << "== sweep: building schedule (" << source->describe() << ") ==\n";
    const auto t_pre = Clock::now();
    const Schedule sched = source->build(first_arch, no_trace);
    const double pre_ms = std::chrono::duration<double,std::milli>(
        Clock::now()-t_pre).count();
    std::cout << "== schedule built: " << sched.instructions.size()
              << " instructions  wall=" << pre_ms << "ms ==\n\n";

    // Count NodeKind distribution once (same for every config)
    uint64_t n_compute=0, n_memory=0, n_comm=0;
    for (const auto& inst : sched.instructions) {
        if (inst.kind==NodeKind::COMPUTE)       n_compute++;
        else if (inst.kind==NodeKind::MEMORY)   n_memory++;
        else                                     n_comm++;
    }
    std::cout << "  instr kinds: compute=" << n_compute
              << "  memory=" << n_memory
              << "  comm=" << n_comm << "\n\n";

    // Open CSV output
    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "config,final_cycle_ns,total_macs,hbm_bytes,"
               "sram_peak_bytes,sram_spills,wall_ms,"
               "compute_instr,memory_instr,roofline_pct\n";
    }

    // Sweep: reconfigure in-process, run, emit row
    Simulation sim(first_arch);
    for (const auto& cfg_path : config_paths) {
        const ArchConfig arch = ArchConfig::from_yaml_file(cfg_path);
        sim.reconfigure(arch);   // full teardown+rebuild — sched unchanged

        std::cout << "-- " << cfg_path << " --\n";
        const auto r = sim.run(sched, /*trace=*/false);
        std::cout << "  cycle=" << r.final_cycle
                  << "  wall=" << r.wall_ms << "ms"
                  << "  macs=" << r.total_macs
                  << "  spills=" << r.sram_spills << "\n";

        if (csv.is_open()) {
            const double clk_hz = arch.clock_ghz*1e9;
            const double ns = r.final_cycle>0 ? r.final_cycle/clk_hz*1e9 : 0.0;
            const double peak_macs = static_cast<double>(arch.systolic.rows)
                *arch.systolic.cols*arch.systolic_units
                *(arch.systolic.bidirectional?2.0:1.0);
            const double hbm_bpc = arch.hbm_bytes_per_cycle()*arch.dma.channels;
            const double comp_cyc = peak_macs>0
                ? std::ceil(static_cast<double>(r.total_macs)/peak_macs) : 0.0;
            const double mem_cyc = hbm_bpc>0
                ? std::ceil(static_cast<double>(r.total_hbm_bytes)/hbm_bpc) : 0.0;
            const double bound = std::max(comp_cyc, mem_cyc);
            const double eff = (r.final_cycle>0 && bound>0)
                ? bound/static_cast<double>(r.final_cycle)*100.0 : 0.0;
            csv << cfg_path << "," << ns << "," << r.total_macs
                << "," << r.total_hbm_bytes << "," << r.sram_peak_bytes
                << "," << r.sram_spills << "," << r.wall_ms
                << "," << r.compute_instr_count << "," << r.memory_instr_count
                << "," << std::setprecision(1) << std::fixed << eff << "\n";
        }
    }

    if (csv.is_open()) {
        csv.close();
        std::cout << "\n== sweep results written to " << csv_path << " ==\n";
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    register_default_workloads();

    std::string config_path   = "configs/default.yaml";
    std::string topology_path = "";
    std::string workload_flag, workload_path;
    std::string sweep_path    = "";
    bool        trace         = true;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if      (a == "--config"   && i+1<argc) config_path   = argv[++i];
        else if (a == "--topology" && i+1<argc) topology_path = argv[++i];
        else if (a == "--sweep"    && i+1<argc) sweep_path    = argv[++i];
        else if (a == "--no-trace")             trace         = false;
        else if (a.rfind("--",0)==0 && i+1<argc) {
            if (!WorkloadRegistry::global().has(a)) {
                std::cerr << "Unknown flag: " << a << "\n"; return 1;
            }
            workload_flag = a; workload_path = argv[++i];
        } else {
            std::cerr << "Usage: sim_main [--config FILE] [--topology FILE]\n"
                         "                [--sweep SWEEP_YAML]\n"
                         "                [--schedule|--workload|--llama-workload FILE]\n"
                         "                [--no-trace]\n";
            return 1;
        }
    }

    // ── In-process sweep mode ──────────────────────────────────────────────
    if (!sweep_path.empty()) {
        run_sweep(sweep_path);
        return 0;
    }

    if (workload_flag.empty()) {
        workload_flag = "--schedule";
        workload_path = "schedules/dummy_example.yaml";
    }

    const ArchConfig arch = ArchConfig::from_yaml_file(config_path);
    const TopologySpec topo = topology_path.empty()
        ? TopologySpec::from_arch_config(arch)
        : TopologySpec::from_yaml_file(topology_path);

    std::cout << "clock=" << topo.clock_ghz << " GHz"
              << "  links=" << topo.links.size() << "\n\n";

    // ── Build schedule ─────────────────────────────────────────────────────
    std::cout << "== pre-processing start ==\n";
    auto source = WorkloadRegistry::global().load(workload_flag, workload_path);
    std::cout << "  source: " << source->describe() << "\n";
    const Schedule sched = source->build(arch, !trace);

    // Print NodeKind distribution so teams can see what they submitted
    uint64_t n_c=0, n_m=0, n_x=0;
    for (const auto& inst : sched.instructions) {
        if (inst.kind==NodeKind::COMPUTE)       n_c++;
        else if (inst.kind==NodeKind::MEMORY)   n_m++;
        else                                     n_x++;
    }
    std::cout << "== pre-processing done"
              << "  total=" << sched.instructions.size()
              << "  compute=" << n_c
              << "  memory=" << n_m
              << "  comm=" << n_x << " ==\n\n";

    // ── Simulate ───────────────────────────────────────────────────────────
    Simulation sim(topo, arch);
    std::cout << "== simulation start ==\n";
    const auto r = sim.run(sched, trace);
    std::cout << "== simulation done"
              << "  cycle=" << r.final_cycle
              << "  wall=" << r.wall_ms << "ms ==\n";

    print_metrics(arch, topo, r);
    return r.all_done ? 0 : 1;
}
