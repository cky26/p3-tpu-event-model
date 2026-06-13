#include "units/access_unit.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/instruction.h"
#include "schedule/scheduler.h"
#include <cmath>

namespace sim {

AccessUnit::AccessUnit(std::string name, const AccessCoreConfig& cfg,
                       Scheduler* sched, std::ostream& os)
    : Unit(std::move(name)), cfg_(cfg), sched_(sched), os_(os) {}

Cycle AccessUnit::compute_latency(uint64_t elements) const {
    if (!elements||!cfg_.bandwidth) return 0;
    return static_cast<Cycle>(std::ceil(static_cast<double>(elements)/cfg_.bandwidth));
}

void AccessUnit::handle(const Event& e, EventEngine& engine) {
    if (e.type == EventType::OP_START) {
        Cycle lat = 0;
        if (const auto* a = std::get_if<EventPayload::AccData>(&e.payload.v)) {
            lat = compute_latency(a->elements);
            if (verbose_) {
                os_ << "  [" << name() << "]  ACCESS_START"
                    << "  instr=" << e.instr << "  @cycle=" << e.cycle
                    << "  elems=" << a->elements << "  lat=" << lat;
                if (e.inst)
                    os_ << "  op=" << e.inst->op.str()
                        << "  src=" << pget_str(e.inst->params,"source")
                        << "  dst=" << pget_str(e.inst->params,"destination");
                os_ << "\n";
            }
        } else if (const auto* r = std::get_if<EventPayload::RawDelay>(&e.payload.v)) {
            lat = static_cast<Cycle>(r->cycles);
        }
        Event done=e; done.type=EventType::OP_DONE; done.cycle=e.cycle+lat; done.seq=engine.next_seq();
        engine.schedule(done);
    } else if (e.type == EventType::OP_DONE) {
        if (verbose_)
            os_ << "  [" << name() << "]  ACCESS_DONE  instr=" << e.instr << "  @cycle=" << e.cycle << "\n";
        if (sched_) sched_->notify_done(e.instr);
    }
}

} // namespace sim
