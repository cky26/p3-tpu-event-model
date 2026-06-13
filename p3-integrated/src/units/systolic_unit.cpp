#include "units/systolic_unit.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/instruction.h"
#include "schedule/scheduler.h"
#include <algorithm>
#include <cmath>

namespace sim {

Cycle systolic_fill_latency(const SystolicConfig& cfg) {
    if (cfg.bidirectional)
        return static_cast<Cycle>((cfg.rows-1+1)/2) + static_cast<Cycle>((cfg.cols-1+1)/2);
    return static_cast<Cycle>(cfg.rows-1) + static_cast<Cycle>(cfg.cols-1);
}

Cycle systolic_gemm_latency(const SystolicConfig& cfg, uint32_t M, uint32_t K, uint32_t N) {
    if (M==0||K==0||N==0) return 0;
    const Cycle fill = systolic_fill_latency(cfg);
    if (cfg.dataflow == "output_stationary") {
        const Cycle tm=(M+cfg.rows-1)/cfg.rows, tn=(N+cfg.cols-1)/cfg.cols;
        return tm*tn*(static_cast<Cycle>(K)+fill);
    }
    const Cycle tk=(K+cfg.rows-1)/cfg.rows, tn=(N+cfg.cols-1)/cfg.cols;
    const Cycle wl=cfg.weight_load_cycles ? cfg.weight_load_cycles : cfg.rows;
    const Cycle Mc=static_cast<Cycle>(M);
    const Cycle per_n = cfg.weight_double_buffer
        ? wl + tk*std::max(wl,Mc) + fill
        : tk*(wl+Mc) + fill;
    return tn*per_n;
}

SystolicUnit::SystolicUnit(std::string name, const SystolicConfig& cfg,
                           Scheduler* sched, std::ostream& os)
    : Unit(std::move(name)), cfg_(cfg), sched_(sched), os_(os) {}

Cycle SystolicUnit::fill_latency()    const { return systolic_fill_latency(cfg_); }
Cycle SystolicUnit::compute_latency(uint32_t M,uint32_t K,uint32_t N) const {
    return systolic_gemm_latency(cfg_,M,K,N);
}

void SystolicUnit::handle(const Event& e, EventEngine& engine) {
    if (e.type == EventType::OP_START) {
        Cycle lat = 0;
        if (const auto* g = std::get_if<EventPayload::GemmData>(&e.payload.v)) {
            lat = systolic_gemm_latency(cfg_, g->M, g->K, g->N);
            if (g->buf_bytes && engine.sram_capacity())
                if (!engine.sram_acquire(g->buf_bytes) && g->spill)
                    lat += g->spill;
            if (verbose_) {
                const Cycle tk=(g->K+cfg_.rows-1)/cfg_.rows;
                const Cycle tn=(g->N+cfg_.cols-1)/cfg_.cols;
                os_ << "  [" << name() << "]  GEMM_START"
                    << "  instr=" << e.instr << "  @cycle=" << e.cycle
                    << "  shape=[" << g->M << "x" << g->K << "x" << g->N << "]"
                    << "  ktiles=" << tk << "  ntiles=" << tn
                    << "  lat=" << lat;
                if (e.inst) os_ << "  \"" << pget_str(e.inst->params,"source_a")
                                << "→" << pget_str(e.inst->params,"destination") << "\"";
                os_ << "\n";
            }
        } else if (const auto* r = std::get_if<EventPayload::RawDelay>(&e.payload.v)) {
            lat = static_cast<Cycle>(r->cycles);
        }
        Event done=e; done.type=EventType::OP_DONE; done.cycle=e.cycle+lat; done.seq=engine.next_seq();
        engine.schedule(done);

    } else if (e.type == EventType::OP_DONE) {
        if (const auto* g = std::get_if<EventPayload::GemmData>(&e.payload.v))
            if (g->buf_bytes) engine.sram_release(g->buf_bytes);
        if (verbose_)
            os_ << "  [" << name() << "]  GEMM_DONE  instr=" << e.instr << "  @cycle=" << e.cycle << "\n";
        if (sched_) sched_->notify_done(e.instr);
    }
}

} // namespace sim
