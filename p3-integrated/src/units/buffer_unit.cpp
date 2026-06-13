#include "units/buffer_unit.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/scheduler.h"
#include <algorithm>
#include <cmath>

namespace sim {

BufferUnit::BufferUnit(std::string name, const SramConfig& cfg,
                       Scheduler* sched, std::ostream& os)
    : Unit(std::move(name)), cfg_(cfg), sched_(sched), os_(os) {}

Cycle BufferUnit::access_latency(uint64_t bytes) const {
    if (!bytes||!cfg_.banking_factor) return 0;
    return static_cast<Cycle>(std::ceil(static_cast<double>(bytes)/cfg_.banking_factor));
}

void BufferUnit::handle(const Event& e, EventEngine& engine) {
    if (e.type == EventType::OP_START) {
        uint64_t bytes=0; bool is_write=false; Cycle lat=0;
        if (const auto* s = std::get_if<EventPayload::SramData>(&e.payload.v)) {
            bytes=s->bytes; is_write=s->is_write; lat=access_latency(bytes);
        } else if (const auto* r = std::get_if<EventPayload::RawDelay>(&e.payload.v)) {
            lat=static_cast<Cycle>(r->cycles);
        }
        const uint8_t bank = (bank_free_at_[0]<=bank_free_at_[1]) ? 0 : 1;
        const Cycle eff = std::max(e.cycle, bank_free_at_[bank]);
        bank_free_at_[bank] = eff + lat;
        if (verbose_)
            os_ << "  [" << name() << "]  SRAM_" << (is_write?"WRITE":"READ")
                << "  instr=" << e.instr << "  bytes=" << bytes
                << "  bank=" << (int)bank << "  lat=" << lat << "\n";
        Event done=e; done.type=EventType::OP_DONE; done.cycle=eff+lat; done.seq=engine.next_seq();
        engine.schedule(done);
    } else if (e.type == EventType::OP_DONE) {
        if (verbose_)
            os_ << "  [" << name() << "]  SRAM_DONE  instr=" << e.instr << "  @cycle=" << e.cycle << "\n";
        if (sched_) sched_->notify_done(e.instr);
    }
}

} // namespace sim
