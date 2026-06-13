#include "units/vector_unit.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/instruction.h"
#include "schedule/scheduler.h"
#include <cmath>

namespace sim {

VectorUnit::VectorUnit(std::string name, const VectorCoreConfig& cfg,
                       Scheduler* sched, std::ostream& os)
    : Unit(std::move(name)), cfg_(cfg), sched_(sched), os_(os) {}

void VectorUnit::handle(const Event& e, EventEngine& engine) {
    if (e.type == EventType::OP_START) {
        Cycle lat = 0;
        if (const auto* v = std::get_if<EventPayload::VecData>(&e.payload.v)) {
            if (v->elements && cfg_.simd_width) {
                Cycle g = static_cast<Cycle>(std::ceil(
                    static_cast<double>(v->elements)/cfg_.simd_width));
                lat = static_cast<Cycle>(v->passes)*g
                    + static_cast<Cycle>(v->exp_ops)*cfg_.exp_latency*g;
            }
            if (verbose_) {
                os_ << "  [" << name() << "]  VEC_START"
                    << "  instr=" << e.instr << "  @cycle=" << e.cycle
                    << "  elems=" << v->elements << "  lat=" << lat;
                if (e.inst) os_ << "  op=" << e.inst->op.str();
                os_ << "\n";
            }
        } else if (const auto* r = std::get_if<EventPayload::RawDelay>(&e.payload.v)) {
            lat = static_cast<Cycle>(r->cycles);
        }
        Event done=e; done.type=EventType::OP_DONE; done.cycle=e.cycle+lat; done.seq=engine.next_seq();
        engine.schedule(done);
    } else if (e.type == EventType::OP_DONE) {
        if (verbose_)
            os_ << "  [" << name() << "]  VEC_DONE  instr=" << e.instr << "  @cycle=" << e.cycle << "\n";
        if (sched_) sched_->notify_done(e.instr);
    }
}

} // namespace sim
