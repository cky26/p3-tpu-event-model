#include "doctest/doctest.h"
#include "schedule/instruction.h"
#include "schedule/builder.h"
#include "schedule/schedule.h"

using namespace sim;

// ── infer_node_kind ────────────────────────────────────────────────────────

TEST_CASE("infer_node_kind: compute ops") {
    CHECK(infer_node_kind("gemm")          == NodeKind::COMPUTE);
    CHECK(infer_node_kind("scale")         == NodeKind::COMPUTE);
    CHECK(infer_node_kind("rowmax")        == NodeKind::COMPUTE);
    CHECK(infer_node_kind("silu")          == NodeKind::COMPUTE);
    CHECK(infer_node_kind("normalize")     == NodeKind::COMPUTE);
    CHECK(infer_node_kind("softmax")       == NodeKind::COMPUTE);
    CHECK(infer_node_kind("residual_add")  == NodeKind::COMPUTE);
    CHECK(infer_node_kind("rmsnorm")       == NodeKind::COMPUTE);
}

TEST_CASE("infer_node_kind: memory ops") {
    CHECK(infer_node_kind("dma_load")          == NodeKind::MEMORY);
    CHECK(infer_node_kind("dma_store")         == NodeKind::MEMORY);
    CHECK(infer_node_kind("dma_stage")         == NodeKind::MEMORY);
    CHECK(infer_node_kind("sram_copy")         == NodeKind::MEMORY);
    CHECK(infer_node_kind("transpose")         == NodeKind::MEMORY);
    CHECK(infer_node_kind("init_fill")         == NodeKind::MEMORY);
    CHECK(infer_node_kind("embedding_lookup")  == NodeKind::MEMORY);
    CHECK(infer_node_kind("scatter")           == NodeKind::MEMORY);
    CHECK(infer_node_kind("gather")            == NodeKind::MEMORY);
    CHECK(infer_node_kind("kv_stage_release")  == NodeKind::MEMORY);
    CHECK(infer_node_kind("gather_select")     == NodeKind::MEMORY);
    CHECK(infer_node_kind("select_last_token") == NodeKind::MEMORY);
}

TEST_CASE("infer_node_kind: communication ops") {
    CHECK(infer_node_kind("allreduce")      == NodeKind::COMMUNICATION);
    CHECK(infer_node_kind("allgather")      == NodeKind::COMMUNICATION);
    CHECK(infer_node_kind("reduce_scatter") == NodeKind::COMMUNICATION);
    CHECK(infer_node_kind("send")           == NodeKind::COMMUNICATION);
    CHECK(infer_node_kind("recv")           == NodeKind::COMMUNICATION);
}

TEST_CASE("infer_node_kind: unknown op defaults to COMPUTE") {
    CHECK(infer_node_kind("my_custom_op")   == NodeKind::COMPUTE);
    CHECK(infer_node_kind("")               == NodeKind::COMPUTE);
}

TEST_CASE("to_string round-trips") {
    CHECK(std::string(to_string(NodeKind::COMPUTE))       == "compute");
    CHECK(std::string(to_string(NodeKind::MEMORY))        == "memory");
    CHECK(std::string(to_string(NodeKind::COMMUNICATION)) == "communication");
}

// ── Builder auto-assigns kind ──────────────────────────────────────────────

TEST_CASE("Builder auto-assigns NodeKind from op name") {
    Builder b;
    auto load = b.add("dma_load",  "dma",      "load", {{"rows",int64_t(4)},{"cols",int64_t(4)}});
    auto gemm = b.add("gemm",      "systolic", "mma",  {{"M",int64_t(4)},{"K",int64_t(4)},{"N",int64_t(4)}}, {load});
    auto norm = b.add("normalize", "vector_core","n",  {{"rows",int64_t(4)},{"cols",int64_t(4)}},   {gemm});
    Schedule s = b.finish();

    CHECK(s.instructions[0].kind == NodeKind::MEMORY);   // dma_load
    CHECK(s.instructions[1].kind == NodeKind::COMPUTE);  // gemm
    // normalize is a compute op (tested separately below)
}

// Separate test for normalize (avoiding the bogus enum value above)
TEST_CASE("Builder auto-assigns NodeKind normalize = COMPUTE") {
    Builder b;
    auto n = b.add("normalize", "vector_core", "norm", {{"rows",int64_t(1)},{"cols",int64_t(4)}});
    Schedule s = b.finish();
    CHECK(s.instructions[0].kind == NodeKind::COMPUTE);
}

TEST_CASE("Builder respects explicit kind override") {
    Builder b;
    // Force a gemm to be tagged MEMORY (nonsensical but tests the override)
    auto id = b.add("gemm", "systolic", "gemm",
                    {{"M",int64_t(1)},{"K",int64_t(4)},{"N",int64_t(4)}}, {}, NodeKind::MEMORY);
    Schedule s = b.finish();
    CHECK(s.instructions[0].kind == NodeKind::MEMORY);
}

TEST_CASE("Builder scatter/gather tagged MEMORY") {
    Builder b;
    auto sc = b.add("scatter", "access_core", "sc", {{"rows",int64_t(8)},{"cols",int64_t(1)}});
    auto ga = b.add("gather",  "access_core", "ga", {{"rows",int64_t(8)},{"cols",int64_t(1)}}, {sc});
    Schedule s = b.finish();
    CHECK(s.instructions[0].kind == NodeKind::MEMORY);  // scatter
    CHECK(s.instructions[1].kind == NodeKind::MEMORY);  // gather
}

// ── Schedule NodeKind breakdown ────────────────────────────────────────────

TEST_CASE("Schedule instruction kind counts") {
    Builder b;
    b.add("dma_load",  "dma",         "l1", {{"rows",int64_t(4)},{"cols",int64_t(4)}});
    b.add("dma_stage", "dma",         "l2", {{"rows",int64_t(4)},{"cols",int64_t(4)}}, {0});
    b.add("gemm",      "systolic",    "l3", {{"M",int64_t(4)},{"K",int64_t(4)},{"N",int64_t(4)}}, {1});
    b.add("scale",     "vector_core", "l4", {{"rows",int64_t(4)},{"cols",int64_t(4)}}, {2});
    b.add("dma_store", "dma",         "l5", {{"rows",int64_t(4)},{"cols",int64_t(4)}}, {3});
    Schedule s = b.finish();

    uint64_t compute = 0, memory = 0, comm = 0;
    for (const auto& inst : s.instructions) {
        if (inst.kind == NodeKind::COMPUTE)       compute++;
        else if (inst.kind == NodeKind::MEMORY)   memory++;
        else                                       comm++;
    }
    CHECK(compute == 2);  // gemm + scale
    CHECK(memory  == 3);  // dma_load + dma_stage + dma_store
    CHECK(comm    == 0);
}

// ── YAML round-trip ────────────────────────────────────────────────────────

TEST_CASE("YAML schedule without 'kind' field: inferred from op") {
    const std::string yaml = R"(
schedule:
  - id: 0
    op: dma_load
    unit: dma
    params: { rows: 4, cols: 4 }
  - id: 1
    op: gemm
    unit: systolic
    params: { M: 4, K: 4, N: 4 }
    depends_on: [0]
)";
    Schedule s = Schedule::from_yaml_string(yaml);
    CHECK(s.instructions[0].kind == NodeKind::MEMORY);   // inferred
    CHECK(s.instructions[1].kind == NodeKind::COMPUTE);  // inferred
}

TEST_CASE("YAML schedule with explicit 'kind' field overrides inference") {
    const std::string yaml = R"(
schedule:
  - id: 0
    op: gemm
    unit: systolic
    kind: memory
    params: { M: 4, K: 4, N: 4 }
)";
    Schedule s = Schedule::from_yaml_string(yaml);
    CHECK(s.instructions[0].kind == NodeKind::MEMORY);  // explicit override
}

TEST_CASE("YAML schedule 'kind: communication' parsed") {
    const std::string yaml = R"(
schedule:
  - id: 0
    op: allreduce
    unit: dma
    kind: communication
    params: { elements: 1024 }
)";
    Schedule s = Schedule::from_yaml_string(yaml);
    CHECK(s.instructions[0].kind == NodeKind::COMMUNICATION);
}
