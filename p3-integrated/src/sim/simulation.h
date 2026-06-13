#pragma once
#include "config/arch_config.h"
#include "config/topology_spec.h"
#include "core/event_engine.h"
#include "schedule/op_registry.h"
#include "schedule/schedule.h"
#include "schedule/schedule_index.h"
#include <cstdint>
#include <map>
#include <string>

namespace sim {

class Simulation {
public:
    struct Result {
        Cycle    final_cycle     = 0;
        double   wall_ms         = 0.0;
        uint64_t total_macs      = 0;
        uint64_t total_hbm_bytes = 0;
        uint64_t sram_peak_bytes = 0;
        uint64_t sram_spills     = 0;
        bool     all_done        = false;
        uint64_t compute_instr_count = 0;
        uint64_t memory_instr_count  = 0;
        uint64_t comm_instr_count    = 0;
        std::map<std::string, double> pool_utilization;
    };

    explicit Simulation(const TopologySpec& topo, const ArchConfig& arch);
    explicit Simulation(const ArchConfig& arch);

    // reconfigure does NOT invalidate the cached ScheduleIndex —
    // the index depends only on the Schedule, not on hardware.
    void reconfigure(const TopologySpec& topo, const ArchConfig& arch);
    void reconfigure(const ArchConfig& arch);

    // run() builds ScheduleIndex once per unique Schedule pointer,
    // then reuses it across reconfigure() calls.
    Result run(const Schedule& sched, bool trace = false);
    void   register_op(const std::string& name, OpHandler handler);

    const TopologySpec& topology() const { return topo_; }
    const ArchConfig&   arch()     const { return arch_; }

private:
    void rebuild();

    TopologySpec topo_;
    ArchConfig   arch_;
    EventEngine  engine_;
    OpRegistry   reg_;

    // ScheduleIndex cache: built on first run(sched) for each unique sched.
    // Identified by pointer — valid because Simulation owns the schedule
    // across all reconfigure() calls in a sweep.
    ScheduleIndex        sched_index_;
    const Schedule*      sched_index_ptr_ = nullptr;
};

} // namespace sim
