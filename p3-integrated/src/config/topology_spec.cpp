#include "config/topology_spec.h"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <stdexcept>

namespace sim {

// ---------------------------------------------------------------------------
// find_link — O(n) scan over the links vector.
// In practice n < 20, so linear search beats a hash map and avoids the
// overhead of hashing std::pair<string,string>.
// ---------------------------------------------------------------------------
const LinkSpec* TopologySpec::find_link(const std::string& src,
                                         const std::string& dst) const {
    for (const auto& l : links)
        if (l.src == src && l.dst == dst)
            return &l;
    return nullptr;
}

// ---------------------------------------------------------------------------
// from_arch_config — produce the default topology implied by ArchConfig.
//
// This encodes every hardcoded bandwidth assumption that used to live in
// op_handlers.cpp, making them explicit and overridable.
// ---------------------------------------------------------------------------
TopologySpec TopologySpec::from_arch_config(const ArchConfig& arch) {
    TopologySpec t;
    t.clock_ghz           = arch.clock_ghz;
    t.structural_k_tiling = arch.structural_k_tiling;
    t.model_sram          = arch.model_sram;
    t.stage_double_buffer = arch.stage_double_buffer;

    // ── Unit specs (one per pool) ───────────────────────────────────────────
    {
        UnitSpec s;
        s.type  = "systolic";
        s.name  = "systolic";
        s.count = arch.systolic_units;
        s.params["rows"]               = static_cast<int64_t>(arch.systolic.rows);
        s.params["cols"]               = static_cast<int64_t>(arch.systolic.cols);
        s.params["precision"]          = arch.systolic.precision;
        s.params["bidirectional"]      = arch.systolic.bidirectional;
        s.params["d_head"]             = static_cast<int64_t>(arch.systolic.d_head);
        s.params["dataflow"]           = arch.systolic.dataflow;
        s.params["weight_load_cycles"] = static_cast<int64_t>(arch.systolic.weight_load_cycles);
        s.params["weight_double_buffer"] = arch.systolic.weight_double_buffer;
        t.units.push_back(std::move(s));
    }
    {
        UnitSpec s;
        s.type  = "dma";
        s.name  = "dma";
        s.count = arch.dma.channels;
        t.units.push_back(std::move(s));
    }
    {
        UnitSpec s;
        s.type  = "vector";
        s.name  = "vector_core";
        s.count = arch.vector_cores;
        s.params["simd_width"]  = static_cast<int64_t>(arch.vector_core.simd_width);
        s.params["exp_latency"] = static_cast<int64_t>(arch.vector_core.exp_latency);
        t.units.push_back(std::move(s));
    }
    {
        UnitSpec s;
        s.type  = "access";
        s.name  = "access_core";
        s.count = arch.access_cores;
        s.params["bandwidth"] = static_cast<int64_t>(arch.access_core.bandwidth);
        t.units.push_back(std::move(s));
    }

    // ── Link specs — every hardcoded bandwidth assumption, now explicit ─────

    // HBM → DMA: off-chip external memory interface
    {
        LinkSpec l;
        l.src             = "HBM";
        l.dst             = "dma";
        l.bandwidth_tb_s  = arch.hbm.bandwidth_tb_s * arch.dma.channels;
        l.latency_cycles  = arch.hbm.latency_cycles;
        l.pipelined       = arch.hbm.pipelined;
        t.links.push_back(l);
    }

    // DMA → IBUF (staging into systolic operand bus):
    // bandwidth = array_rows lanes × dtype_bytes per cycle (wide operand bus)
    {
        const uint32_t dbytes = (arch.systolic.precision == "FP8") ? 1 :
                                (arch.systolic.precision == "FP32") ? 4 : 2;
        LinkSpec l;
        l.src = "dma";
        l.dst = "ibuf";
        l.bandwidth_bytes_per_cycle =
            static_cast<double>(arch.systolic.rows) * dbytes;
        l.latency_cycles = 0;
        t.links.push_back(l);
    }

    // IBUF → Systolic (same bus as DMA→IBUF staging)
    {
        const uint32_t dbytes = (arch.systolic.precision == "FP8") ? 1 :
                                (arch.systolic.precision == "FP32") ? 4 : 2;
        LinkSpec l;
        l.src = "ibuf";
        l.dst = "systolic";
        l.bandwidth_bytes_per_cycle =
            static_cast<double>(arch.systolic.rows) * dbytes;
        t.links.push_back(l);
    }

    // Systolic → OBUF: result bus, symmetrical with input bus
    {
        const uint32_t dbytes = (arch.systolic.precision == "FP8") ? 1 :
                                (arch.systolic.precision == "FP32") ? 4 : 2;
        LinkSpec l;
        l.src = "systolic";
        l.dst = "obuf";
        l.bandwidth_bytes_per_cycle =
            static_cast<double>(arch.systolic.cols) * dbytes;
        t.links.push_back(l);
    }

    // OBUF ↔ Access core (transpose, scatter-gather, copy)
    {
        const uint32_t dbytes = (arch.systolic.precision == "FP8") ? 1 :
                                (arch.systolic.precision == "FP32") ? 4 : 2;
        LinkSpec fwd, rev;
        fwd.src = "obuf";         fwd.dst = "access_core";
        fwd.bandwidth_bytes_per_cycle =
            static_cast<double>(arch.access_core.bandwidth) * dbytes;
        rev.src = "access_core";  rev.dst = "ibuf";
        rev.bandwidth_bytes_per_cycle = fwd.bandwidth_bytes_per_cycle;
        t.links.push_back(fwd);
        t.links.push_back(rev);
    }

    // OBUF ↔ Vector core (elementwise, reduction, softmax)
    {
        const uint32_t dbytes = (arch.systolic.precision == "FP8") ? 1 :
                                (arch.systolic.precision == "FP32") ? 4 : 2;
        LinkSpec fwd, rev;
        fwd.src = "obuf";        fwd.dst = "vector_core";
        fwd.bandwidth_bytes_per_cycle =
            static_cast<double>(arch.vector_core.simd_width) * dbytes;
        rev.src = "vector_core"; rev.dst = "obuf";
        rev.bandwidth_bytes_per_cycle = fwd.bandwidth_bytes_per_cycle;
        t.links.push_back(fwd);
        t.links.push_back(rev);
    }

    return t;
}

// ---------------------------------------------------------------------------
// YAML loading helpers
// ---------------------------------------------------------------------------
namespace {

ParamMap node_to_parammap(const YAML::Node& n) {
    ParamMap m;
    if (!n || !n.IsMap()) return m;
    for (const auto& kv : n) {
        const std::string k = kv.first.as<std::string>();
        const std::string v = kv.second.Scalar();
        if (v == "true")  { m[k] = true;  continue; }
        if (v == "false") { m[k] = false; continue; }
        try { size_t p; int64_t i = std::stoll(v, &p); if (p==v.size()) { m[k]=i; continue; } } catch (...) {}
        try { size_t p; double  d = std::stod(v,  &p); if (p==v.size()) { m[k]=d; continue; } } catch (...) {}
        m[k] = v;
    }
    return m;
}

TopologySpec from_node(const YAML::Node& root) {
    TopologySpec t;
    if (root["clock_ghz"]) t.clock_ghz = root["clock_ghz"].as<double>();
    if (root["structural_k_tiling"]) t.structural_k_tiling = root["structural_k_tiling"].as<bool>();
    if (root["model_sram"])          t.model_sram           = root["model_sram"].as<bool>();
    if (root["stage_double_buffer"]) t.stage_double_buffer  = root["stage_double_buffer"].as<bool>();

    // Units
    if (root["units"] && root["units"].IsSequence()) {
        for (const auto& n : root["units"]) {
            UnitSpec s;
            if (n["type"])   s.type   = n["type"].as<std::string>();
            if (n["name"])   s.name   = n["name"].as<std::string>();
            if (n["count"])  s.count  = n["count"].as<uint32_t>();
            if (n["params"]) s.params = node_to_parammap(n["params"]);
            t.units.push_back(std::move(s));
        }
    }

    // Links
    if (root["links"] && root["links"].IsSequence()) {
        for (const auto& n : root["links"]) {
            LinkSpec l;
            if (n["src"])           l.src           = n["src"].as<std::string>();
            if (n["dst"])           l.dst           = n["dst"].as<std::string>();
            if (n["bandwidth_tb_s"]) l.bandwidth_tb_s = n["bandwidth_tb_s"].as<double>();
            if (n["bandwidth_bytes_per_cycle"])
                l.bandwidth_bytes_per_cycle = n["bandwidth_bytes_per_cycle"].as<double>();
            if (n["latency_cycles"]) l.latency_cycles = n["latency_cycles"].as<uint32_t>();
            if (n["pipelined"])      l.pipelined       = n["pipelined"].as<bool>();
            t.links.push_back(l);
        }
    }

    // Multi-chip (ASTRA-sim 2.0 stub)
    if (root["multi_chip"]) {
        const auto& mc = root["multi_chip"];
        if (mc["chip_count"])     t.multi_chip.chip_count     = mc["chip_count"].as<uint32_t>();
        if (mc["topology"])       t.multi_chip.topology       = mc["topology"].as<std::string>();
        if (mc["bandwidth_gb_s"]) t.multi_chip.bandwidth_gb_s = mc["bandwidth_gb_s"].as<double>();
        if (mc["latency_us"])     t.multi_chip.latency_us     = mc["latency_us"].as<double>();
    }

    return t;
}

} // namespace

TopologySpec TopologySpec::from_yaml_file(const std::string& path) {
    return from_node(YAML::LoadFile(path));
}
TopologySpec TopologySpec::from_yaml_string(const std::string& yaml) {
    return from_node(YAML::Load(yaml));
}

} // namespace sim
