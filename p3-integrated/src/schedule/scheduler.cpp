#include "schedule/scheduler.h"
#include <stdexcept>

namespace sim {

Scheduler::Scheduler(EventEngine& engine,
                     const OpRegistry& registry,
                     const Schedule& sched,
                     const ScheduleIndex& idx)
    : engine_(engine), registry_(registry), sched_(sched), idx_(idx) {

    if (sched_.instructions.empty()) return;

    // Per-run mutable state.  Copy init_deps (read-only in the index) into
    // remaining_deps_ (decremented during this run), and zero issued_.
    //
    // Cost: O(N) copy of ~58 MB.
    // Was: O(N) copy of 1.17 GB Schedule + O(N) CSR build.
    remaining_deps_ = idx_.init_deps;                          // copy ~46 MB
    issued_.assign(idx_.id_range, 0u);                         // zero ~12 MB
}

void Scheduler::launch() {
    for (const auto& inst : sched_.instructions)
        if (remaining_deps_[idx(inst.id)] == 0)
            try_issue(inst.id);
}

// ---------------------------------------------------------------------------
// notify_done — innermost hot loop of the entire simulation.
//
// Called 11.6M times for full LLaMA-3-8B.  Every cycle matters here.
//
// CSR access pattern:
//   succ_offset[i] and succ_offset[i+1] are adjacent in memory (two uint32_t
//   reads, likely one cache line).  succ_data[succ_offset[i]..] is sequential.
//   This is maximally cache-friendly; the old vector<vector<>> scattered
//   each inner vector's data across heap, causing a cache miss per instruction.
// ---------------------------------------------------------------------------
void Scheduler::notify_done(InstructionId id) {
    ++done_count_;
    const size_t   i  = idx(id);
    const uint32_t lo = idx_.succ_offset[i];
    const uint32_t hi = idx_.succ_offset[i + 1];
    for (uint32_t j = lo; j < hi; ++j)
        if (--remaining_deps_[idx(idx_.succ_data[j])] == 0)
            try_issue(idx_.succ_data[j]);
}

Cycle Scheduler::reserve_unit(UnitId id, Cycle duration) {
    return reserve_unit_pool(std::vector<UnitId>{id}, duration).start;
}

UnitReservation Scheduler::reserve_unit_pool(const std::vector<UnitId>& ids,
                                              Cycle duration,
                                              uint64_t buffer_bytes) {
    return engine_.reserve_unit_pool(ids, duration, buffer_bytes);
}

void Scheduler::try_issue(InstructionId id) {
    uint8_t& flag = issued_[idx(id)];
    if (flag) return;
    flag = 1;

    const Instruction* inst = idx_.by_id[idx(id)];
    if (!inst)
        throw std::runtime_error(
            "Scheduler: instruction id not in index: " + std::to_string(id));

    // O(1) array lookup via uint8_t code — no hash, no string comparison.
    registry_.dispatch(inst->op.code(), IssueCtx{engine_, *this, *inst});
}

} // namespace sim
