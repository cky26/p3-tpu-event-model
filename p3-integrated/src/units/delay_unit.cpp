#include "units/delay_unit.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/scheduler.h"

namespace sim {

void DelayUnit::handle(const Event& e, EventEngine& engine) {
    if (e.type == EventType::OP_START) {
        Cycle lat = default_latency_;
        uint64_t buffer_bytes = 0;

        // RawDelay replaces both int64_t and DelayPayload from the old std::any path
        if (const auto* r = std::get_if<EventPayload::RawDelay>(&e.payload.v)) {
            lat = static_cast<Cycle>(r->cycles);
        }
        // SramData covers the buffer_bytes case (formerly DelayPayload)
        if (const auto* s = std::get_if<EventPayload::SramData>(&e.payload.v)) {
            buffer_bytes = s->bytes;
        }

        if (verbose_)
            os_ << "  [" << name() << "]  START  instr=" << e.instr
                << "  @cycle=" << e.cycle << "  lat=" << lat
                << (e.label.empty() ? "" : "  \"" + e.label.str() + "\"") << "\n";

        Event done = e;
        done.type  = EventType::OP_DONE;
        done.cycle = e.cycle + lat;
        done.seq   = engine.next_seq();
        engine.schedule(done);

    } else if (e.type == EventType::OP_DONE) {
        if (verbose_)
            os_ << "  [" << name() << "]  DONE   instr=" << e.instr
                << "  @cycle=" << e.cycle
                << (e.label.empty() ? "" : "  \"" + e.label.str() + "\"") << "\n";

        // Release buffer if one was acquired
        if (const auto* s = std::get_if<EventPayload::SramData>(&e.payload.v))
            engine.release_unit_buffer(e.target, s->bytes);

        if (sched_) sched_->notify_done(e.instr);
    }
}

} // namespace sim
