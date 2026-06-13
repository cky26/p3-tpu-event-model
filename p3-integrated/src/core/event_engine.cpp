#include "core/event_engine.h"
#include <stdexcept>
#include <algorithm>

namespace sim {

UnitId EventEngine::register_unit(std::unique_ptr<Unit> unit,
                                   uint64_t buffer_capacity_bytes) {
    pool_cache_.clear();   // topology changed, invalidate pool lookup cache
    UnitId id = static_cast<UnitId>(units_.size());
    unit->id_ = id;
    name_index_[unit->name()] = id;
    units_.push_back(std::move(unit));
    hardware_.push_back(HardwareState{0, buffer_capacity_bytes, 0, 0});
    return id;
}

Unit* EventEngine::get_unit(UnitId id) const {
    if (id == INVALID_UNIT || id >= static_cast<UnitId>(units_.size()))
        return nullptr;
    return units_[id].get();
}

UnitId EventEngine::find_unit(const std::string& name) const {
    auto it = name_index_.find(name);
    return it == name_index_.end() ? INVALID_UNIT : it->second;
}

std::vector<UnitId> EventEngine::find_unit_pool(
        const std::string& logical_name) const {
    // Check cache first — O(1) for all calls after the first per pool name.
    auto cache_it = pool_cache_.find(logical_name);
    if (cache_it != pool_cache_.end()) return cache_it->second;

    // Build the result and cache it.
    std::vector<UnitId> ids;
    const std::string prefix = logical_name + "_";
    for (UnitId id = 0; id < static_cast<UnitId>(units_.size()); id++) {
        const std::string& n = units_[id]->name();
        if (n.rfind(prefix, 0) == 0)
            ids.push_back(id);
    }
    if (ids.empty()) {
        UnitId exact = find_unit(logical_name);
        if (exact != INVALID_UNIT) ids.push_back(exact);
    }
    pool_cache_[logical_name] = ids;   // cache for all future calls
    return ids;
}

UnitReservation EventEngine::reserve_unit_pool(const std::vector<UnitId>& ids,
                                               Cycle duration,
                                               uint64_t buffer_bytes) {
    if (ids.empty())
        throw std::runtime_error("EventEngine::reserve_unit_pool: empty pool");

    UnitReservation best;
    best.start = CYCLE_MAX;

    for (UnitId id : ids) {
        if (id == INVALID_UNIT || id >= static_cast<UnitId>(hardware_.size()))
            continue;
        const HardwareState& state = hardware_[id];
        if (state.buffer_capacity_bytes > 0 &&
            state.buffer_used_bytes + buffer_bytes > state.buffer_capacity_bytes)
            continue;
        Cycle start = now_ > state.available_at ? now_ : state.available_at;
        if (best.id == INVALID_UNIT ||
            state.buffer_used_bytes < hardware_[best.id].buffer_used_bytes ||
            (state.buffer_used_bytes == hardware_[best.id].buffer_used_bytes &&
             (start < best.start || (start == best.start && id < best.id)))) {
            best.id    = id;
            best.start = start;
        }
    }

    if (best.id == INVALID_UNIT)
        throw std::runtime_error(
            "EventEngine::reserve_unit_pool: no unit has enough buffer capacity");

    HardwareState& chosen  = hardware_[best.id];
    chosen.available_at    = best.start + duration;
    chosen.buffer_used_bytes += buffer_bytes;
    chosen.busy_cycles     += duration;
    return best;
}

Cycle EventEngine::unit_busy_cycles(UnitId id) const {
    if (id == INVALID_UNIT || id >= static_cast<UnitId>(hardware_.size()))
        return 0;
    return hardware_[id].busy_cycles;
}

bool EventEngine::sram_acquire(uint64_t bytes) {
    sram_used_bytes_ += bytes;
    if (sram_used_bytes_ > sram_peak_bytes_)
        sram_peak_bytes_ = sram_used_bytes_;
    if (sram_capacity_bytes_ != 0 && sram_used_bytes_ > sram_capacity_bytes_) {
        sram_spills_++;
        return false;
    }
    return true;
}

void EventEngine::sram_release(uint64_t bytes) {
    sram_used_bytes_ = bytes > sram_used_bytes_ ? 0 : sram_used_bytes_ - bytes;
}

void EventEngine::release_unit_buffer(UnitId id, uint64_t buffer_bytes) {
    if (id == INVALID_UNIT || id >= static_cast<UnitId>(hardware_.size()))
        return;
    HardwareState& state = hardware_[id];
    state.buffer_used_bytes = buffer_bytes > state.buffer_used_bytes
        ? 0 : state.buffer_used_bytes - buffer_bytes;
}

uint64_t EventEngine::unit_buffer_used(UnitId id) const {
    if (id == INVALID_UNIT || id >= static_cast<UnitId>(hardware_.size()))
        return 0;
    return hardware_[id].buffer_used_bytes;
}

uint64_t EventEngine::unit_buffer_capacity(UnitId id) const {
    if (id == INVALID_UNIT || id >= static_cast<UnitId>(hardware_.size()))
        return 0;
    return hardware_[id].buffer_capacity_bytes;
}

EventId EventEngine::schedule(Event e) {
    if (e.cycle < now_)
        throw std::runtime_error(
            "EventEngine::schedule: event at cycle " + std::to_string(e.cycle) +
            " is in the past (now=" + std::to_string(now_) + ")");
    if (e.seq == 0) e.seq = next_seq_++;
    EventId id = e.seq;
    queue_.push(std::move(e));
    return id;
}

EventId EventEngine::schedule_after(Cycle delta, Event e) {
    e.cycle = now_ + delta;
    return schedule(std::move(e));
}

Cycle EventEngine::run(Cycle stop_at) {
    while (!queue_.empty()) {
        if (queue_.top().cycle > stop_at) break;
        Event e = queue_.top();
        queue_.pop();
        now_ = e.cycle;
        if (trace_) trace_(e);
        Unit* u = get_unit(e.target);
        if (u) u->handle(e, *this);
    }
    return now_;
}

// ---------------------------------------------------------------------------
// reset_for_run — clear per-run state, preserve hardware topology.
//
// Called by Simulation::run() between runs (or between reconfigure + run).
// The unit topology (units_, hardware_[i].buffer_capacity_bytes,
// sram_capacity_bytes_, name_index_) is intentionally left alone because it
// reflects the hardware being simulated, not the simulation's execution state.
// ---------------------------------------------------------------------------
void EventEngine::reset_for_run() {
    // Drain the event queue
    queue_ = MinHeap{};
    // Reset simulation clock
    now_      = 0;
    next_seq_ = 1;
    // Reset global accumulators
    total_macs_      = 0;
    total_hbm_bytes_ = 0;
    // Reset SRAM usage counters (NOT capacity — that's hardware topology)
    sram_used_bytes_ = 0;
    sram_peak_bytes_ = 0;
    sram_spills_     = 0;
    // Reset per-unit timing state (NOT buffer_capacity_bytes)
    for (auto& hw : hardware_) {
        hw.available_at      = 0;
        hw.buffer_used_bytes = 0;
        hw.busy_cycles       = 0;
    }
    // Clear trace callback — caller re-installs it if needed
    trace_ = nullptr;
}

} // namespace sim
