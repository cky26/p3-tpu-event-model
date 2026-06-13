#include "schedule/builder.h"
#include <utility>

namespace sim {

InstructionId Builder::add(std::string op,
                            std::string unit,
                            std::string label,
                            ParamMap    params,
                            std::vector<InstructionId> deps,
                            NodeKind    kind) {
    Instruction inst;
    inst.id   = next++;
    inst.op   = std::move(op);
    inst.unit = std::move(unit);
    // Auto-infer kind from op name; use the caller's override if they
    // explicitly passed something other than the default COMPUTE.
    inst.kind = (kind != NodeKind::COMPUTE)
        ? kind
        : infer_node_kind(inst.op);   // uses the string value after assignment

    if (minimal) {
        // Drop trace-only metadata (labels + string params) to save host RAM.
        // Timing model reads only numeric params so this is timing-neutral.
        for (auto& kv : params)
            if (!kv.second.is_string() || kv.first == "init_value")
                inst.params[kv.first] = std::move(kv.second);
        inst.params.shrink();
    } else {
        inst.label  = std::move(label);
        inst.params = std::move(params);
        inst.params.shrink();
    }

    inst.depends_on = std::move(deps);
    out.push_back(std::move(inst));
    return out.back().id;
}

Schedule Builder::finish() {
    Schedule s;
    s.instructions = std::move(out);
    out.clear();
    next = 0;
    s.validate();
    return s;
}

} // namespace sim
