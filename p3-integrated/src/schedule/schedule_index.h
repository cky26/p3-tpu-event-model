#pragma once
#include "schedule/schedule.h"
#include <cstdint>
#include <vector>

namespace sim {

// ---------------------------------------------------------------------------
// ScheduleIndex — pre-built lookup structures for a Schedule.
//
// PROBLEM: Simulation::run() previously deep-copied the entire Schedule
// (1.17 GB for LLaMA-3-8B) on every call so the Scheduler could free its
// depends_on vectors as an optimisation. For hardware config sweeps this
// was done N times:
//
//   sim.reconfigure(arch_edge);       → free old units
//   sim.run(sched);                   → COPY 1.17 GB, build CSR, free deps
//   sim.reconfigure(arch_default);    → free old units
//   sim.run(sched);                   → COPY 1.17 GB again
//
// FIX: Build ScheduleIndex once from the Schedule, cache it in Simulation.
// Each Scheduler run just copies the ~58 MB mutable state (remaining_deps_ +
// issued_) from the immutable index instead of copying 1.17 GB of instructions.
//
//   ScheduleIndex idx = ScheduleIndex::build(sched);     // once: 1.17 GB → 200 MB
//   sim.reconfigure(arch_edge);
//   sim.run(sched, idx);                                  // fast: copy 58 MB
//   sim.reconfigure(arch_default);
//   sim.run(sched, idx);                                  // fast: copy 58 MB again
//
// Memory comparison for the Scheduler:
//
//   BEFORE (owned Schedule + per-run copy):
//     sched_          : 1.17 GB (copy of full Schedule)
//     remaining_deps_ : 46 MB
//     issued_         : 12 MB
//     successors_     : 557 MB (vector<vector<>> with malloc overhead)
//     by_id_          : 93 MB
//     TOTAL           : ~1.88 GB per Scheduler (per run)
//
//   AFTER (ScheduleIndex shared, Scheduler holds only mutable state):
//     index.by_id       : 93 MB  (shared, one copy total)
//     index.succ_offset : 46 MB  (shared)
//     index.succ_data   : 93 MB  (shared, flat CSR array)
//     index.init_deps   : 46 MB  (shared, read-only)
//     ── per-run Scheduler state ──
//     remaining_deps_   : 46 MB  (copied from init_deps each run)
//     issued_           : 12 MB  (zeroed each run)
//     TOTAL             : ~336 MB shared + 58 MB per run
// ---------------------------------------------------------------------------

struct ScheduleIndex {
    // ── Shared immutable data (build once) ──────────────────────────────────

    InstructionId id_base   = 0;
    size_t        id_range  = 0;

    // Initial dependency counts for each instruction.
    // Copied into Scheduler::remaining_deps_ at the start of each run.
    std::vector<int> init_deps;       // [idx(id)] → initial dep count

    // CSR (Compressed Sparse Row) successor graph.
    //
    // BEFORE: vector<vector<InstructionId>> successors_
    //   11.6M inner vector objects = 11.6M heap allocations
    //   278 MB headers + 186 MB malloc overhead + 93 MB data = 557 MB
    //
    // AFTER: two flat arrays
    //   succ_offset: 46 MB (one uint32_t per instruction + 1)
    //   succ_data:   93 MB (all successor IDs concatenated)
    //   TOTAL: 139 MB — saves 418 MB, 0 inner heap allocations
    //
    // Usage: successors of instruction id are
    //   succ_data[succ_offset[i] .. succ_offset[i+1])
    //   where i = idx(id)
    std::vector<uint32_t>     succ_offset;  // size = id_range + 1
    std::vector<InstructionId> succ_data;   // size = total successor count

    // Direct instruction lookup by id.
    // Pointers into the Schedule's instruction vector — valid as long as the
    // Schedule is alive. The Simulation owns the Schedule across all runs.
    std::vector<const Instruction*> by_id;  // [idx(id)]

    // ── Construction ────────────────────────────────────────────────────────

    // Build index from a Schedule. O(N) time and space. Call once.
    static ScheduleIndex build(const Schedule& sched);

    // O(1) index helper
    size_t idx(InstructionId id) const {
        return static_cast<size_t>(id - id_base);
    }
};

} // namespace sim
