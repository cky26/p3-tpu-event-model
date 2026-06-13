#pragma once
#include "core/unit.h"
#include "config/arch_config.h"
#include <array>
#include <iostream>

namespace sim {
class Scheduler;

// ---------------------------------------------------------------------------
// SramAccess — payload for ibuf_0 / obuf_0 SRAM port operations.
// ---------------------------------------------------------------------------
struct SramAccess {
    uint64_t bytes    = 0;
    bool     is_write = false;
};

// ---------------------------------------------------------------------------
// BufferUnit — double-buffered SRAM (IBUF or OBUF) with banking model.
//
// Models the SRAM port contention that was previously invisible:
//   latency = ceil(bytes / banking_factor)  cycles
//
// Double-buffering: two banks alternate (ping-pong). An incoming request
// is assigned to whichever bank becomes free first. This lets a new DMA
// fill start before the previous one is fully consumed by the array.
//
// Previously this unit was defined but never instantiated. It is now
// registered in Simulation::rebuild() as ibuf_0 and obuf_0.
// ---------------------------------------------------------------------------
class BufferUnit : public Unit {
public:
    BufferUnit(std::string name, const SramConfig& cfg,
               Scheduler* sched = nullptr, std::ostream& os = std::cout);

    void set_scheduler(Scheduler* s) override { sched_ = s; }
    void handle(const Event& e, EventEngine& engine) override;
    Cycle access_latency(uint64_t bytes) const;

private:
    SramConfig    cfg_;
    Scheduler*    sched_;
    std::ostream& os_;
    // Per-bank next-free cycle for double-buffer ping-pong
    std::array<Cycle, 2> bank_free_at_ = {0, 0};
};

} // namespace sim
