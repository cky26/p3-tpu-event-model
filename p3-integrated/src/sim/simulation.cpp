#include "sim/simulation.h"
#include "core/logger.h"
#include "core/unit_factory.h"
#include "schedule/op_handlers.h"
#include "schedule/schedule_index.h"
#include "schedule/scheduler.h"
#include "units/buffer_unit.h"
#include "units/systolic_unit.h"
#include "units/dma_unit.h"
#include "units/vector_unit.h"
#include "units/access_unit.h"
#include <chrono>
#include <map>
#include <memory>

#if defined(__linux__)
#  include <malloc.h>
#endif

namespace sim {

Simulation::Simulation(const TopologySpec& topo, const ArchConfig& arch)
    : topo_(topo), arch_(arch), engine_(topo.clock_ghz) { rebuild(); }

Simulation::Simulation(const ArchConfig& arch)
    : topo_(TopologySpec::from_arch_config(arch)), arch_(arch),
      engine_(arch.clock_ghz) { rebuild(); }

void Simulation::reconfigure(const TopologySpec& topo, const ArchConfig& arch) {
    topo_   = topo;
    arch_   = arch;
    engine_ = EventEngine(topo_.clock_ghz);
    rebuild();
    // Invalidate the cached index — hardware changed, but the Schedule
    // (and therefore its index) is unchanged; the next run() will reuse it.
    // (We don't invalidate sched_index_ here because ScheduleIndex is
    //  independent of hardware. The same index is valid across reconfigures.)
}

void Simulation::reconfigure(const ArchConfig& arch) {
    reconfigure(TopologySpec::from_arch_config(arch), arch);
}

void Simulation::rebuild() {
    if (topo_.model_sram) {
        uint64_t total = 0;
        for (const auto& s : topo_.units)
            if (s.type=="sram") total+=static_cast<uint64_t>(pget_int(s.params,"size_kb",0))*1024;
        if (!total)
            total = static_cast<uint64_t>(arch_.sram.ibuf_kb+arch_.sram.obuf_kb)*1024;
        engine_.set_sram_capacity(total);
    }

    if (!topo_.units.empty()) {
        for (const auto& spec : topo_.units)
            for (uint32_t i=0; i<spec.count; i++)
                engine_.register_unit(UnitFactory::create(spec,i,arch_));
    } else {
        for (uint32_t i=0; i<arch_.systolic_units; i++)
            engine_.register_unit(std::make_unique<SystolicUnit>(
                "systolic_"+std::to_string(i), arch_.systolic));
        for (uint32_t i=0; i<arch_.dma.channels; i++)
            engine_.register_unit(std::make_unique<DmaUnit>(
                "dma_"+std::to_string(i), arch_));
        for (uint32_t i=0; i<arch_.vector_cores; i++)
            engine_.register_unit(std::make_unique<VectorUnit>(
                "vector_core_"+std::to_string(i), arch_.vector_core));
        for (uint32_t i=0; i<arch_.access_cores; i++)
            engine_.register_unit(std::make_unique<AccessUnit>(
                "access_core_"+std::to_string(i), arch_.access_core));
    }

    engine_.register_unit(std::make_unique<BufferUnit>("ibuf_0", arch_.sram));
    engine_.register_unit(std::make_unique<BufferUnit>("obuf_0", arch_.sram));

    reg_ = OpRegistry{};
    register_builtin_ops(reg_, arch_, topo_);
}

// ---------------------------------------------------------------------------
// run — uses cached ScheduleIndex to avoid the 1.17 GB Schedule copy.
//
// First run with a new Schedule: build index (~200 MB, O(N) one-time cost).
// Subsequent runs with same Schedule (e.g. hardware config sweep):
//   - skip index build
//   - Scheduler constructor copies only 58 MB (remaining_deps_ + issued_)
//   - Total per-run overhead: ~58 MB + simulation time
// ---------------------------------------------------------------------------
Simulation::Result Simulation::run(const Schedule& sched, bool trace) {
    using Clock = std::chrono::steady_clock;

    // Build or reuse the ScheduleIndex.
    // Pointer comparison is correct: we own the Schedule across reconfigure().
    if (sched_index_ptr_ != &sched) {
        sched_index_     = ScheduleIndex::build(sched);
        sched_index_ptr_ = &sched;
    }

    engine_.reset_for_run();

    if (topo_.model_sram) {
        uint64_t total=0;
        for (const auto& s : topo_.units)
            if (s.type=="sram") total+=static_cast<uint64_t>(pget_int(s.params,"size_kb",0))*1024;
        if (!total)
            total=static_cast<uint64_t>(arch_.sram.ibuf_kb+arch_.sram.obuf_kb)*1024;
        engine_.set_sram_capacity(total);
    }

    // Scheduler takes const Schedule& + const ScheduleIndex& — no copies.
    Scheduler scheduler(engine_, reg_, sched, sched_index_);

    for (UnitId uid=0; uid<(UnitId)engine_.num_units(); uid++)
        if (Unit* u=engine_.get_unit(uid)) {
            u->set_scheduler(&scheduler);
            u->set_verbose(trace);
        }

    ConsoleLogger logger(engine_);
    if (trace) engine_.set_trace([&](const Event& e){ logger(e); });

    const auto t0 = Clock::now();
    scheduler.launch();
    Cycle final_cycle = engine_.run();
    const double wall_ms = std::chrono::duration<double,std::milli>(
        Clock::now()-t0).count();

#if defined(__linux__)
    malloc_trim(0);
#endif

    // Collect metrics
    std::map<std::string,double> pool_util;
    {
        std::map<std::string,std::vector<UnitId>> pools;
        for (UnitId uid=0; uid<(UnitId)engine_.num_units(); uid++) {
            const Unit* u=engine_.get_unit(uid); if(!u) continue;
            const std::string& n=u->name();
            auto pos=n.rfind('_');
            pools[(pos==std::string::npos)?n:n.substr(0,pos)].push_back(uid);
        }
        for (const auto& [prefix,ids] : pools) {
            uint64_t busy=0; for (UnitId id:ids) busy+=engine_.unit_busy_cycles(id);
            pool_util[prefix] = (final_cycle>0&&!ids.empty())
                ? static_cast<double>(busy)/(static_cast<double>(final_cycle)*ids.size())
                : 0.0;
        }
    }

    Result r;
    r.final_cycle     = final_cycle;
    r.wall_ms         = wall_ms;
    r.total_macs      = engine_.total_macs();
    r.total_hbm_bytes = engine_.total_hbm_bytes();
    r.sram_peak_bytes = engine_.sram_peak();
    r.sram_spills     = engine_.sram_spills();
    r.all_done        = scheduler.all_done();
    r.pool_utilization = std::move(pool_util);

    r.compute_instr_count = r.memory_instr_count = r.comm_instr_count = 0;
    for (const auto& inst : sched.instructions)
        switch (inst.kind) {
            case NodeKind::COMPUTE:       r.compute_instr_count++; break;
            case NodeKind::MEMORY:        r.memory_instr_count++;  break;
            case NodeKind::COMMUNICATION: r.comm_instr_count++;    break;
        }

    return r;
}

void Simulation::register_op(const std::string& name, OpHandler h) {
    reg_.register_op(name, std::move(h));
}

} // namespace sim
