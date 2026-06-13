#pragma once
#include "schedule/schedule.h"
#include "schedule/schedule_index.h"
#include "schedule/op_registry.h"
#include "core/event_engine.h"
#include <vector>

namespace sim {

// ---------------------------------------------------------------------------
// Scheduler — drives a Schedule on an EventEngine via an OpRegistry.
//
// Takes a pre-built ScheduleIndex by const reference so:
//   1. No Schedule copy (was 1.17 GB per run() call).
//   2. No CSR build (was O(N) per run() call; now O(1) — just copy 58 MB).
//   3. The expensive ScheduleIndex.build() is called once; all sweep runs
//      through Simulation::run(sched, idx) share the same index.
//
// Per-run mutable state (the only thing allocated per Scheduler):
//   remaining_deps_ — 46 MB: copied from idx.init_deps each construction
//   issued_         — 12 MB: zeroed each construction
// ---------------------------------------------------------------------------
class Scheduler {
public:
    Scheduler(EventEngine& engine,
              const OpRegistry& registry,
              const Schedule& sched,
              const ScheduleIndex& idx);

    void launch();
    void notify_done(InstructionId id);

    Cycle           reserve_unit(UnitId id, Cycle duration);
    UnitReservation reserve_unit_pool(const std::vector<UnitId>& ids,
                                      Cycle duration,
                                      uint64_t buffer_bytes = 0);

    bool   all_done()    const { return done_count_ == sched_.instructions.size(); }
    size_t outstanding() const { return sched_.instructions.size() - done_count_; }

private:
    void try_issue(InstructionId id);

    size_t idx(InstructionId id) const {
        return static_cast<size_t>(id - idx_.id_base);
    }

    EventEngine&          engine_;
    const OpRegistry&     registry_;
    const Schedule&       sched_;       // const ref — no copy
    const ScheduleIndex&  idx_;         // const ref — no copy, no rebuild

    // Per-run mutable state — the only per-run allocation
    std::vector<int>     remaining_deps_;  // [idx(id)]: decremented as deps complete
    std::vector<uint8_t> issued_;          // [idx(id)]: 0=pending 1=issued guard

    size_t done_count_ = 0;
};

} // namespace sim
