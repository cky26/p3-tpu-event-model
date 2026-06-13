#include "units/dma_unit.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/instruction.h"
#include "schedule/scheduler.h"
#include <cmath>

namespace sim {

static uint32_t stage_dtype_bytes(const std::string& p) {
    if (p=="FP8") return 1; if (p=="FP32") return 4; return 2;
}

DmaUnit::DmaUnit(std::string name, const ArchConfig& cfg, Scheduler* sched, std::ostream& os)
    : Unit(std::move(name)), cfg_(cfg), sched_(sched), os_(os) {}

Cycle DmaUnit::transfer_latency(uint64_t bytes) const {
    if (!bytes) return 0;
    const double bw = cfg_.hbm_bytes_per_cycle() * cfg_.dma.channels;
    return static_cast<Cycle>(cfg_.hbm.latency_cycles)
         + static_cast<Cycle>(std::ceil(static_cast<double>(bytes)/bw));
}

Cycle DmaUnit::stage_latency(uint64_t bytes) const {
    const uint32_t lanes=cfg_.systolic.rows, db=stage_dtype_bytes(cfg_.systolic.precision);
    if (!bytes||!lanes||!db) return 0;
    return static_cast<Cycle>(std::ceil(static_cast<double>(bytes)/(lanes*db)));
}

void DmaUnit::handle(const Event& e, EventEngine& engine) {
    if (e.type == EventType::OP_START) {
        Cycle lat = 0;
        if (const auto* d = std::get_if<EventPayload::DmaData>(&e.payload.v)) {
            lat = d->on_chip ? stage_latency(d->bytes) : transfer_latency(d->bytes);
            if (verbose_) {
                os_ << "  [" << name() << "]  " << (d->on_chip?"STAGE_START":"DMA_START")
                    << "  instr=" << e.instr << "  @cycle=" << e.cycle
                    << "  bytes=" << d->bytes << "  lat=" << lat;
                if (e.inst)
                    os_ << "  " << pget_str(e.inst->params,"source")
                        << " → " << pget_str(e.inst->params,"destination");
                os_ << "\n";
            }
        } else if (const auto* r = std::get_if<EventPayload::RawDelay>(&e.payload.v)) {
            lat = static_cast<Cycle>(r->cycles);
        }
        Event done=e; done.type=EventType::OP_DONE; done.cycle=e.cycle+lat; done.seq=engine.next_seq();
        engine.schedule(done);
    } else if (e.type == EventType::OP_DONE) {
        if (verbose_)
            os_ << "  [" << name() << "]  DMA_DONE  instr=" << e.instr << "  @cycle=" << e.cycle << "\n";
        if (sched_) sched_->notify_done(e.instr);
    }
}

} // namespace sim
