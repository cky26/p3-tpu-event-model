#pragma once
#include "schedule/schedule.h"
#include <string>
#include <vector>

namespace sim {

// ---------------------------------------------------------------------------
// Builder — programmatic schedule construction.
//
// Promoted from the anonymous namespace in llama_schedule.cpp so any team
// can use it.  NodeKind is now inferred automatically from the op name via
// infer_node_kind(), so builder callers get correctly-typed instructions
// without any extra effort.
//
//   Builder b;
//   b.minimal = !trace;
//   auto load = b.add("dma_load", "dma", "load W",
//                     {{"rows",128},{"cols",256}});
//   // load.kind == NodeKind::MEMORY  (auto-inferred)
//
//   auto gemm = b.add("gemm", "systolic", "W*x",
//                     {{"M",1},{"K",256},{"N",128}}, {load});
//   // gemm.kind == NodeKind::COMPUTE  (auto-inferred)
//
//   Schedule s = b.finish();
// ---------------------------------------------------------------------------
struct Builder {
    std::vector<Instruction> out;
    InstructionId            next    = 0;
    bool                     minimal = false;

    // Append one instruction.
    // NodeKind is inferred from op via infer_node_kind().
    // Pass an explicit kind to override (e.g. a custom op the table misses).
    InstructionId add(std::string op,
                      std::string unit,
                      std::string label,
                      ParamMap    params = {},
                      std::vector<InstructionId> deps = {},
                      NodeKind    kind   = NodeKind::COMPUTE);

    // Consume and return a validated Schedule; resets the builder.
    Schedule finish();
};

} // namespace sim
