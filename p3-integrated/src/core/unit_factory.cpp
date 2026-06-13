#include "core/unit_factory.h"
#include "units/access_unit.h"
#include "units/delay_unit.h"
#include "units/dma_unit.h"
#include "units/systolic_unit.h"
#include "units/vector_unit.h"
#include <stdexcept>

namespace sim {

std::unique_ptr<Unit> UnitFactory::create(const UnitSpec& spec,
                                           uint32_t index,
                                           const ArchConfig& arch) {
    const std::string name = spec.name + "_" + std::to_string(index);
    const ParamMap&   p    = spec.params;

    // Helper: read a param with fallback to a default value
    auto pi = [&](const std::string& k, int64_t def) -> int64_t {
        return pget_int(p, k, def);
    };
    auto ps = [&](const std::string& k, const std::string& def) -> std::string {
        return pget_str(p, k, def);
    };
    auto pb = [&](const std::string& k, bool def) -> bool {
        return pget_bool(p, k, def);
    };

    if (spec.type == "systolic") {
        // Build a SystolicConfig from the UnitSpec params, falling back to
        // the ArchConfig.systolic defaults for any param not specified.
        SystolicConfig sc;
        sc.rows                = static_cast<uint32_t>(pi("rows",  arch.systolic.rows));
        sc.cols                = static_cast<uint32_t>(pi("cols",  arch.systolic.cols));
        sc.precision           = ps("precision",  arch.systolic.precision);
        sc.bidirectional       = pb("bidirectional", arch.systolic.bidirectional);
        sc.d_head              = static_cast<uint32_t>(pi("d_head", arch.systolic.d_head));
        sc.dataflow            = ps("dataflow",   arch.systolic.dataflow);
        sc.weight_load_cycles  = static_cast<uint32_t>(pi("weight_load_cycles",
                                     arch.systolic.weight_load_cycles));
        sc.weight_double_buffer = pb("weight_double_buffer",
                                     arch.systolic.weight_double_buffer);
        return std::make_unique<SystolicUnit>(name, sc);
    }

    if (spec.type == "dma") {
        // DmaUnit takes the full ArchConfig (it needs HBM + systolic params).
        // TODO: When TopologySpec fully replaces ArchConfig, pass link bandwidths here.
        return std::make_unique<DmaUnit>(name, arch);
    }

    if (spec.type == "vector") {
        VectorCoreConfig vc;
        vc.simd_width  = static_cast<uint32_t>(pi("simd_width",  arch.vector_core.simd_width));
        vc.exp_latency = static_cast<uint32_t>(pi("exp_latency", arch.vector_core.exp_latency));
        return std::make_unique<VectorUnit>(name, vc);
    }

    if (spec.type == "access") {
        AccessCoreConfig ac;
        ac.bandwidth = static_cast<uint32_t>(pi("bandwidth", arch.access_core.bandwidth));
        return std::make_unique<AccessUnit>(name, ac);
    }

    if (spec.type == "delay") {
        return std::make_unique<DelayUnit>(name, 10u);  // default 10-cycle latency
    }

    throw std::runtime_error(
        "UnitFactory::create: unknown unit type \"" + spec.type + "\" "
        "for unit \"" + spec.name + "\".  "
        "Register the type by adding a case to unit_factory.cpp.");
}

} // namespace sim
