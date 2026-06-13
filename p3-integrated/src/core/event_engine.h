#pragma once
#include "core/event.h"
#include "core/unit.h"
#include <functional>
#include <cstdint>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace sim {

struct UnitReservation {
    UnitId id    = INVALID_UNIT;
    Cycle  start = 0;
};

// Cycle-based discrete event engine.  Owns the simulation clock, the priority
// queue of pending events, and the registered units.  Time advances by jumping
// to the next event's cycle — there is no per-cycle tick loop.
class EventEngine {
public:
    explicit EventEngine(double clock_ghz = 1.0) : clock_ghz_(clock_ghz) {}

    // ---- Unit registration --------------------------------------------------
    UnitId  register_unit(std::unique_ptr<Unit> unit,
                          uint64_t buffer_capacity_bytes = 0);
    Unit*   get_unit(UnitId id) const;
    UnitId  find_unit(const std::string& name) const;
    // O(1) after first call — result cached by pool name.
    // Cache is valid for the lifetime of this EventEngine instance
    // (reconfigure() creates a new engine, so the cache self-invalidates).
    std::vector<UnitId> find_unit_pool(const std::string& logical_name) const;
    size_t  num_units() const { return units_.size(); }

    // ---- Hardware resource table -------------------------------------------
    UnitReservation reserve_unit_pool(const std::vector<UnitId>& ids,
                                      Cycle duration,
                                      uint64_t buffer_bytes);
    void     release_unit_buffer(UnitId id, uint64_t buffer_bytes);
    uint64_t unit_buffer_used(UnitId id)     const;
    uint64_t unit_buffer_capacity(UnitId id) const;

    // ---- Metrics (P0.2) -----------------------------------------------------
    Cycle    unit_busy_cycles(UnitId id) const;
    void     add_macs(uint64_t n)      { total_macs_      += n; }
    void     add_hbm_bytes(uint64_t n) { total_hbm_bytes_ += n; }
    uint64_t total_macs()      const   { return total_macs_;      }
    uint64_t total_hbm_bytes() const   { return total_hbm_bytes_; }

    // ---- SRAM-pressure accounting (P1.2) ------------------------------------
    void     set_sram_capacity(uint64_t bytes) { sram_capacity_bytes_ = bytes; }
    uint64_t sram_capacity()  const { return sram_capacity_bytes_; }
    uint64_t sram_used()      const { return sram_used_bytes_;     }
    uint64_t sram_peak()      const { return sram_peak_bytes_;     }
    uint64_t sram_spills()    const { return sram_spills_;         }
    bool     sram_acquire(uint64_t bytes);
    void     sram_release(uint64_t bytes);

    // ---- Event scheduling ---------------------------------------------------
    EventId schedule(Event e);
    EventId schedule_after(Cycle delta, Event e);

    // ---- Simulation control -------------------------------------------------
    Cycle run(Cycle stop_at = CYCLE_MAX);

    // ---------------------------------------------------------------------------
    // NEW: reset_for_run()
    //
    // Clears all per-run state (event queue, clock, counters, per-unit timing)
    // WITHOUT touching the unit topology or SRAM capacity.  This lets
    // Simulation::run() execute the same hardware configuration against a
    // different schedule (or the same schedule again) without rebuilding units.
    //
    // What IS reset:
    //   - event queue (emptied)
    //   - simulation clock (now_ = 0)
    //   - sequence counter
    //   - global MACs + HBM byte accumulators
    //   - SRAM used/peak/spill counters
    //   - per-unit: available_at, buffer_used_bytes, busy_cycles
    //   - trace callback
    //
    // What is NOT reset (hardware topology — set by register_unit / rebuild):
    //   - units_ vector and name_index_ (the physical units themselves)
    //   - hardware_[i].buffer_capacity_bytes (set at registration time)
    //   - sram_capacity_bytes_ (set by Simulation::rebuild after registration)
    // ---------------------------------------------------------------------------
    void reset_for_run();

    // ---- Introspection -------------------------------------------------------
    Cycle   current_cycle() const { return now_;        }
    double  clock_ghz()     const { return clock_ghz_;  }
    size_t  pending()       const { return queue_.size(); }
    EventId next_seq()            { return next_seq_++;  }

    using TraceFn = std::function<void(const Event&)>;
    void set_trace(TraceFn fn) { trace_ = std::move(fn); }

private:
    using MinHeap =
        std::priority_queue<Event, std::vector<Event>, std::greater<Event>>;

    struct HardwareState {
        Cycle    available_at          = 0;
        uint64_t buffer_capacity_bytes = 0;
        uint64_t buffer_used_bytes     = 0;
        Cycle    busy_cycles           = 0;
    };

    double   clock_ghz_;
    Cycle    now_       = 0;
    EventId  next_seq_  = 1;
    uint64_t total_macs_          = 0;
    uint64_t total_hbm_bytes_     = 0;
    uint64_t sram_capacity_bytes_ = 0;
    uint64_t sram_used_bytes_     = 0;
    uint64_t sram_peak_bytes_     = 0;
    uint64_t sram_spills_         = 0;
    MinHeap  queue_;
    std::vector<std::unique_ptr<Unit>> units_;
    std::vector<HardwareState>         hardware_;
    std::unordered_map<std::string, UnitId> name_index_;
    // Lazy cache: pool name → sorted list of UnitIds.
    // Populated on first find_unit_pool() call for each pool name.
    // reset_for_run() does NOT clear this — topology is constant per engine.
    mutable std::unordered_map<std::string, std::vector<UnitId>> pool_cache_;
    TraceFn  trace_;
};

} // namespace sim
