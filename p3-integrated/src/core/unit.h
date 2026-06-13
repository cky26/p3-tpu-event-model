#pragma once
#include "core/event.h"
#include <string>

namespace sim {

class EventEngine;
class Scheduler;

// Base class for any hardware unit (systolic array, vector core, DMA, ...).
// To add a new unit, derive from this and implement handle(). Register the
// instance with EventEngine::register_unit() -- the engine assigns the id.
class Unit {
public:
    explicit Unit(std::string name) : name_(std::move(name)) {}
    virtual ~Unit() = default;

    UnitId             id()   const { return id_; }
    const std::string& name() const { return name_; }

    // Per-unit trace logging toggle. When false, handle() skips its per-event
    // output entirely (the formatting itself is the cost, so this must gate
    // the work, not just redirect the stream). Timing is unaffected.
    void set_verbose(bool v) { verbose_ = v; }
    bool verbose() const     { return verbose_; }

    // Called by the engine when an event targeting this unit fires.
    // engine.current_cycle() == event.cycle inside this call.
    virtual void handle(const Event& e, EventEngine& engine) = 0;

    // ---------------------------------------------------------------------------
    // NEW: inject the Scheduler after all units are registered.
    //
    // The default is a no-op — units that don't call notify_done() (e.g. a
    // pure-logging unit) need not override this.  Units that do call
    // notify_done() override this and store the pointer.
    //
    // This replaces the dynamic_cast chain in wire_units():
    //
    //   BEFORE (must be updated for every new unit type):
    //     if (auto* x = dynamic_cast<SystolicUnit*>(u)) x->set_scheduler(&s);
    //     if (auto* x = dynamic_cast<DmaUnit*>(u))      x->set_scheduler(&s);
    //     ...
    //
    //   AFTER (works for all current and future units automatically):
    //     u->set_scheduler(&s);
    // ---------------------------------------------------------------------------
    virtual void set_scheduler(Scheduler* /*s*/) {}

protected:
    bool verbose_ = true;

private:
    friend class EventEngine;   // engine assigns id_ on registration
    UnitId      id_ = INVALID_UNIT;
    std::string name_;
};

} // namespace sim
