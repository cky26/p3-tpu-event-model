#include "schedule/op_handlers.h"
#include "core/event.h"
#include "core/event_engine.h"
#include "schedule/scheduler.h"
#include "units/systolic_unit.h"
#include "units/vector_unit.h"
#include "units/dma_unit.h"
#include "units/access_unit.h"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sim {

uint32_t resolve_dim(const ParamMap& p, const std::string& key,
                     const ArchConfig& arch, uint32_t def) {
    int64_t ival = pget_int(p, key, -1);
    if (ival >= 0) return static_cast<uint32_t>(ival);
    std::string s = pget_str(p, key);
    if (s == "Br" || s == "Bc")      return arch.systolic.rows;
    if (s == "d_k" || s == "d_head") return arch.systolic.d_head;
    if (s == "hidden_dim")           return arch.systolic.rows * arch.systolic.d_head;
    return def;
}

uint32_t dtype_bytes(const std::string& p) {
    if (p == "FP8")  return 1;
    if (p == "FP32") return 4;
    return 2;
}

namespace {

// Helper: emit an OP_START event and return.
// Compact payload is already set by the caller on `e`.
// e.inst is set here from ctx so units can read instruction params for tracing.
void schedule_op(const IssueCtx& ctx, Event& e, const UnitReservation& res) {
    e.type   = EventType::OP_START;
    e.target = res.id;
    e.cycle  = res.start;
    e.instr  = ctx.inst.id;
    e.label  = ctx.inst.label;
    e.inst   = &ctx.inst;   // for verbose trace; unit checks verbose_ before using
    ctx.engine.schedule(std::move(e));
}

// Vector latency: passes × ceil(elements/simd) + exp_ops × exp_lat × ceil(elements/simd)
Cycle vec_latency(const EventPayload::VecData& v, const ArchConfig& arch) {
    if (!v.elements || !arch.vector_core.simd_width) return 0;
    const Cycle groups = static_cast<Cycle>(
        std::ceil(static_cast<double>(v.elements) / arch.vector_core.simd_width));
    return static_cast<Cycle>(v.passes) * groups
         + static_cast<Cycle>(v.exp_ops) * arch.vector_core.exp_latency * groups;
}

// Issue a vector op — all vector ops share the same compact payload path.
void issue_vector(const IssueCtx& ctx, const EventPayload::VecData& vd, Cycle lat) {
    auto targets = ctx.engine.find_unit_pool(ctx.inst.unit);
    if (targets.empty()) throw std::runtime_error(ctx.inst.op + ": unknown unit");
    auto res = ctx.scheduler.reserve_unit_pool(targets, lat);
    Event e;
    e.payload.v = vd;
    schedule_op(ctx, e, res);
}

double link_bpc(const TopologySpec& t, const ArchConfig& a,
                const std::string& src, const std::string& dst, double fb) {
    if (t.has_links()) { const LinkSpec* l=t.find_link(src,dst); if(l) return l->bandwidth_bpc(a.clock_ghz); }
    return fb;
}
uint32_t link_lat(const TopologySpec& t, const std::string& src, const std::string& dst, uint32_t fb) {
    if (t.has_links()) { const LinkSpec* l=t.find_link(src,dst); if(l) return l->latency_cycles; }
    return fb;
}
bool link_pip(const TopologySpec& t, const std::string& src, const std::string& dst, bool fb) {
    if (t.has_links()) { const LinkSpec* l=t.find_link(src,dst); if(l) return l->pipelined; }
    return fb;
}

} // namespace

void register_builtin_ops(OpRegistry& reg, const ArchConfig& arch,
                           const TopologySpec& topo) {

    // ── delay ─────────────────────────────────────────────────────────────
    reg.register_op("delay", [](const IssueCtx& ctx) {
        auto targets = ctx.engine.find_unit_pool(ctx.inst.unit);
        if (targets.empty()) throw std::runtime_error("delay: unknown unit");
        Cycle lat = static_cast<Cycle>(pget_int(ctx.inst.params,"latency_cycles",10));
        auto res = ctx.scheduler.reserve_unit_pool(targets, lat);
        Event e; e.payload = EventPayload::raw(static_cast<int64_t>(lat));
        schedule_op(ctx, e, res);
    });

    // ── HBM ops — compact DmaData payload ─────────────────────────────────
    auto hbm_op = [arch, topo](const IssueCtx& ctx) {
        auto targets = ctx.engine.find_unit_pool(ctx.inst.unit);
        if (targets.empty()) throw std::runtime_error(ctx.inst.op+": unknown unit");
        const auto& p = ctx.inst.params;
        uint32_t rows=resolve_dim(p,"rows",arch), cols=resolve_dim(p,"cols",arch);
        uint32_t len=resolve_dim(p,"length",arch);
        uint64_t bytes = (rows&&cols)
            ? static_cast<uint64_t>(rows)*cols*dtype_bytes(arch.systolic.precision)
            : static_cast<uint64_t>(len)*dtype_bytes(arch.systolic.precision);
        ctx.engine.add_hbm_bytes(bytes);
        double   bw  = link_bpc(topo,arch,"HBM","dma",arch.hbm_bytes_per_cycle()*arch.dma.channels);
        uint32_t lat = link_lat(topo,"HBM","dma",arch.hbm.latency_cycles);
        bool     pip = link_pip(topo,"HBM","dma",arch.hbm.pipelined);
        Cycle band   = static_cast<Cycle>(std::ceil(static_cast<double>(bytes)/bw));
        Cycle occ    = pip ? band : static_cast<Cycle>(lat)+band;
        auto res = ctx.scheduler.reserve_unit_pool(targets, occ);
        Event e; e.payload = EventPayload::dma(bytes, false);
        schedule_op(ctx, e, res);
    };
    reg.register_op("dma_load",         hbm_op);
    reg.register_op("dma_store",        hbm_op);
    reg.register_op("embedding_lookup", hbm_op);

    // ── dma_stage — compact DmaData payload ───────────────────────────────
    reg.register_op("dma_stage", [arch, topo](const IssueCtx& ctx) {
        auto targets = ctx.engine.find_unit_pool(ctx.inst.unit);
        if (targets.empty()) throw std::runtime_error("dma_stage: unknown unit");
        const auto& p = ctx.inst.params;
        uint32_t rows=resolve_dim(p,"rows",arch), cols=resolve_dim(p,"cols",arch);
        uint32_t len=resolve_dim(p,"length",arch);
        uint64_t elems=(rows&&cols)?static_cast<uint64_t>(rows)*cols:len;
        uint64_t bytes=elems*dtype_bytes(arch.systolic.precision);
        double arch_bpc=static_cast<double>(arch.systolic.rows?arch.systolic.rows:1);
        double bw=link_bpc(topo,arch,"dma","ibuf",arch_bpc);
        Cycle lat=static_cast<Cycle>(std::ceil(static_cast<double>(elems)/bw));
        auto res=ctx.scheduler.reserve_unit_pool(targets,lat);
        Event e; e.payload = EventPayload::dma(bytes, true);
        schedule_op(ctx, e, res);
    });

    // ── access_core ops — compact AccData payload ─────────────────────────
    auto access_bw=[arch,topo]()->double{
        return link_bpc(topo,arch,"obuf","access_core",
                        static_cast<double>(arch.access_core.bandwidth));
    };

    reg.register_op("init_fill", [arch,access_bw](const IssueCtx& ctx) {
        auto targets=ctx.engine.find_unit_pool(ctx.inst.unit);
        if(targets.empty()) throw std::runtime_error("init_fill: unknown unit");
        const auto& p=ctx.inst.params;
        uint32_t rows=resolve_dim(p,"rows",arch), cols=resolve_dim(p,"cols",arch);
        uint32_t len=resolve_dim(p,"length",arch);
        uint64_t elems=(rows&&cols)?static_cast<uint64_t>(rows)*cols:len;
        std::string iv=pget_str(p,"init_value");
        float fv=(iv=="-inf")?-std::numeric_limits<float>::infinity()
                             :static_cast<float>(pget_dbl(p,"init_value",0.0));
        Cycle lat=static_cast<Cycle>(std::ceil(static_cast<double>(elems)/access_bw()));
        auto res=ctx.scheduler.reserve_unit_pool(targets,lat);
        Event e; e.payload=EventPayload::acc(elems,fv,true);
        schedule_op(ctx,e,res);
    });

    auto make_access=[arch,access_bw](bool use_rc){
        return [arch,access_bw,use_rc](const IssueCtx& ctx){
            auto targets=ctx.engine.find_unit_pool(ctx.inst.unit);
            if(targets.empty()) throw std::runtime_error("access: unknown unit");
            const auto& p=ctx.inst.params;
            uint64_t elems=0;
            if(use_rc){
                uint32_t ir=resolve_dim(p,"input_rows",arch);
                uint32_t ic=resolve_dim(p,"input_cols",arch);
                elems=static_cast<uint64_t>(ir)*ic;
            } else {
                uint32_t rows=resolve_dim(p,"rows",arch),cols=resolve_dim(p,"cols",arch);
                uint32_t len=resolve_dim(p,"length",arch);
                elems=(rows&&cols)?static_cast<uint64_t>(rows)*cols:len;
            }
            Cycle lat=static_cast<Cycle>(std::ceil(static_cast<double>(elems)/access_bw()));
            auto res=ctx.scheduler.reserve_unit_pool(targets,lat);
            Event e; e.payload=EventPayload::acc(elems);
            schedule_op(ctx,e,res);
        };
    };
    reg.register_op("sram_copy",  make_access(false));
    reg.register_op("transpose",  make_access(true));

    // scatter/gather with indirect-access latency penalty
    auto make_scatter_gather=[arch,access_bw](double penalty){
        return [arch,access_bw,penalty](const IssueCtx& ctx){
            auto targets=ctx.engine.find_unit_pool(ctx.inst.unit);
            if(targets.empty()) throw std::runtime_error("scatter/gather: unknown unit");
            const auto& p=ctx.inst.params;
            uint32_t rows=resolve_dim(p,"rows",arch),cols=resolve_dim(p,"cols",arch);
            uint32_t len=resolve_dim(p,"length",arch);
            uint64_t elems=(rows&&cols)?static_cast<uint64_t>(rows)*cols:len;
            Cycle lat=static_cast<Cycle>(std::ceil(penalty*elems/access_bw()));
            auto res=ctx.scheduler.reserve_unit_pool(targets,lat);
            Event e; e.payload=EventPayload::acc(elems);
            schedule_op(ctx,e,res);
        };
    };
    reg.register_op("scatter",           make_scatter_gather(1.5));
    reg.register_op("gather",            make_scatter_gather(2.0));
    reg.register_op("select_last_token", make_scatter_gather(1.0));
    reg.register_op("gather_select",     make_scatter_gather(1.0));

    reg.register_op("kv_stage_release",[](const IssueCtx& ctx){
        auto targets=ctx.engine.find_unit_pool(ctx.inst.unit);
        if(targets.empty()) throw std::runtime_error("kv_stage_release: unknown unit");
        auto res=ctx.scheduler.reserve_unit_pool(targets,0);
        Event e; e.payload=EventPayload::raw(0);
        schedule_op(ctx,e,res);
    });

    // ── gemm — compact GemmData payload ───────────────────────────────────
    reg.register_op("gemm",[arch,topo](const IssueCtx& ctx){
        auto targets=ctx.engine.find_unit_pool("systolic");
        if(targets.empty()) throw std::runtime_error("gemm: systolic not found");
        const auto& p=ctx.inst.params;
        uint32_t M=resolve_dim(p,"M",arch,arch.systolic.rows);
        uint32_t K=resolve_dim(p,"K",arch,arch.systolic.d_head);
        uint32_t N=resolve_dim(p,"N",arch,arch.systolic.cols);
        ctx.engine.add_macs(static_cast<uint64_t>(M)*K*N);
        Cycle lat=systolic_gemm_latency(arch.systolic,M,K,N);
        uint64_t buf_bytes=0; uint32_t spill=0;
        if(arch.model_sram){
            buf_bytes=(static_cast<uint64_t>(M)*K+static_cast<uint64_t>(K)*N+static_cast<uint64_t>(M)*N)
                      *dtype_bytes(arch.systolic.precision);
            spill=link_lat(topo,"HBM","dma",arch.hbm.latency_cycles);
        }
        auto res=ctx.scheduler.reserve_unit_pool(targets,lat);
        Event e; e.payload=EventPayload::gemm(M,K,N,buf_bytes,spill);
        schedule_op(ctx,e,res);
    });

    // ── vector ops — all share compact VecData payload ────────────────────
    auto make_vec=[arch](uint32_t passes, uint32_t exp_ops){
        return [arch,passes,exp_ops](const IssueCtx& ctx){
            const auto& p=ctx.inst.params;
            uint32_t rows=resolve_dim(p,"rows",arch),cols=resolve_dim(p,"cols",arch);
            uint32_t len=resolve_dim(p,"length",arch);
            EventPayload::VecData vd;
            vd.rows=rows; vd.cols=cols; vd.passes=passes; vd.exp_ops=exp_ops;
            vd.elements=(rows&&cols)?static_cast<uint64_t>(rows)*cols:len;
            Cycle lat=static_cast<Cycle>(0);
            if(vd.elements&&arch.vector_core.simd_width){
                Cycle g=static_cast<Cycle>(std::ceil(static_cast<double>(vd.elements)/arch.vector_core.simd_width));
                lat=passes*g + exp_ops*arch.vector_core.exp_latency*g;
            }
            issue_vector(ctx, vd, lat);
        };
    };

    reg.register_op("scale",           make_vec(1,0));
    reg.register_op("rowmax",          make_vec(1,0));
    reg.register_op("row_reduce_sum",  make_vec(1,0));
    reg.register_op("square",         make_vec(1,0));
    reg.register_op("add_epsilon",    make_vec(1,0));
    reg.register_op("rsqrt",          make_vec(1,1));
    reg.register_op("norm_scale",     make_vec(1,0));
    reg.register_op("exp_shift",      make_vec(1,1));
    reg.register_op("accumulate",     make_vec(1,0));
    reg.register_op("normalize",      make_vec(1,0));
    reg.register_op("causal_mask",    make_vec(1,0));
    reg.register_op("rope",           make_vec(2,0));
    reg.register_op("rope_pair_split",make_vec(1,0));
    reg.register_op("rope_rotate",    make_vec(2,0));
    reg.register_op("rope_store",     make_vec(1,0));
    reg.register_op("rmsnorm",        make_vec(2,0));
    reg.register_op("silu",           make_vec(1,1));
    reg.register_op("elementwise_mul",make_vec(1,0));
    reg.register_op("silu_mul",       make_vec(2,1));
    reg.register_op("residual_add",   make_vec(1,0));
    reg.register_op("softmax",        make_vec(3,1));
    reg.register_op("sample_token",   make_vec(1,0));
    reg.register_op("sample_top1",    make_vec(1,0));
    reg.register_op("token_feedback", make_vec(1,0));

    // attention_merge, update_rowmax, update_rowsum, logsumexp
    // — same compact VecData, elements derived differently
    reg.register_op("attention_merge",[arch](const IssueCtx& ctx){
        const auto& p=ctx.inst.params;
        uint32_t rows=resolve_dim(p,"rows",arch),cols=resolve_dim(p,"cols",arch);
        uint32_t kv=static_cast<uint32_t>(pget_int(p,"kv_tiles",1));
        uint64_t in_el=static_cast<uint64_t>(pget_int(p,"input_elements",0));
        uint64_t out_el=static_cast<uint64_t>(pget_int(p,"output_elements",0));
        if(!in_el) in_el=static_cast<uint64_t>(rows)*cols*kv;
        if(!out_el) out_el=static_cast<uint64_t>(rows)*cols;
        EventPayload::VecData vd; vd.rows=rows; vd.cols=cols;
        vd.elements=in_el+out_el; vd.passes=1; vd.exp_ops=0;
        Cycle lat=0;
        if(vd.elements&&arch.vector_core.simd_width){
            Cycle g=static_cast<Cycle>(std::ceil(static_cast<double>(vd.elements)/arch.vector_core.simd_width));
            lat=g;
        }
        issue_vector(ctx,vd,lat);
    });


    reg.register_op("update_rowmax",[arch](const IssueCtx& ctx){
        uint32_t len=resolve_dim(ctx.inst.params,"length",arch);
        EventPayload::VecData vd; vd.elements=len; vd.passes=1; vd.exp_ops=1;
        Cycle g=arch.vector_core.simd_width?
            static_cast<Cycle>(std::ceil(static_cast<double>(len)/arch.vector_core.simd_width)):0;
        issue_vector(ctx,vd,g+arch.vector_core.exp_latency*g);
    });
    reg.register_op("update_rowsum",[arch](const IssueCtx& ctx){
        const auto& p=ctx.inst.params;
        uint32_t rows=resolve_dim(p,"rows",arch),cols=resolve_dim(p,"cols",arch);
        EventPayload::VecData vd; vd.elements=static_cast<uint64_t>(rows)*cols;
        vd.rows=rows; vd.cols=cols; vd.passes=1; vd.exp_ops=0;
        Cycle g=arch.vector_core.simd_width?
            static_cast<Cycle>(std::ceil(static_cast<double>(vd.elements)/arch.vector_core.simd_width)):0;
        issue_vector(ctx,vd,g);
    });
    reg.register_op("logsumexp",[arch](const IssueCtx& ctx){
        uint32_t len=resolve_dim(ctx.inst.params,"length",arch);
        EventPayload::VecData vd; vd.elements=len; vd.passes=1; vd.exp_ops=1;
        Cycle g=arch.vector_core.simd_width?
            static_cast<Cycle>(std::ceil(static_cast<double>(len)/arch.vector_core.simd_width)):0;
        issue_vector(ctx,vd,g+arch.vector_core.exp_latency*g);
    });
}

} // namespace sim
