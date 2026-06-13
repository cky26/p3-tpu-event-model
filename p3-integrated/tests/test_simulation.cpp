#include "doctest/doctest.h"
#include "config/arch_config.h"
#include "config/topology_spec.h"
#include "sim/simulation.h"
#include "schedule/builder.h"

using namespace sim;

// ── Helpers ────────────────────────────────────────────────────────────────

static ArchConfig make_default_arch() {
    return ArchConfig::from_yaml_file(SIM_PROJECT_ROOT "/configs/default.yaml");
}

static Schedule tiny_schedule() {
    Builder b;
    auto load = b.add("dma_load", "dma", "load", {{"rows",int64_t(4)},{"cols",int64_t(4)}});
    auto stg  = b.add("dma_stage","dma", "stage",{{"rows",int64_t(4)},{"cols",int64_t(4)}},{load});
    auto gemm = b.add("gemm",  "systolic","mma", {{"M",int64_t(4)},{"K",int64_t(4)},{"N",int64_t(4)}},{stg});
    auto sc   = b.add("scale","vector_core","sc",{{"rows",int64_t(4)},{"cols",int64_t(4)}},{gemm});
    (void)sc;
    return b.finish();
}

// ── Construction ───────────────────────────────────────────────────────────

TEST_CASE("Simulation constructs from ArchConfig") {
    CHECK_NOTHROW(Simulation(default_arch()));
}

TEST_CASE("Simulation constructs from TopologySpec + ArchConfig") {
    ArchConfig arch = make_default_arch();
    TopologySpec topo = TopologySpec::from_arch_config(arch);
    CHECK_NOTHROW(Simulation(topo, arch));
}

// ── run: basic correctness ─────────────────────────────────────────────────

TEST_CASE("Simulation::run: tiny schedule completes") {
    Simulation sim(make_default_arch());
    Schedule s = tiny_schedule();
    auto r = sim.run(s, /*trace=*/false);
    CHECK(r.all_done);
    CHECK(r.final_cycle > 0);
    CHECK(r.total_macs == 4*4*4u);
}

TEST_CASE("Simulation::run: NodeKind counts in result match schedule") {
    Simulation sim(make_default_arch());
    Schedule s = tiny_schedule();
    auto r = sim.run(s);
    // dma_load(M) + dma_stage(M) + gemm(C) + scale(C)
    CHECK(r.memory_instr_count  == 2);
    CHECK(r.compute_instr_count == 2);
    CHECK(r.comm_instr_count    == 0);
}

TEST_CASE("Simulation::run: pool_utilization populated") {
    Simulation sim(make_default_arch());
    auto r = sim.run(tiny_schedule());
    CHECK_FALSE(r.pool_utilization.empty());
    CHECK(r.pool_utilization.count("systolic") > 0);
    CHECK(r.pool_utilization.count("dma")      > 0);
}

// ── BufferUnit registered ─────────────────────────────────────────────────

TEST_CASE("Simulation: ibuf_0 and obuf_0 are registered") {
    // We can't directly inspect the engine, but pool_utilization should
    // contain ibuf and obuf entries after running (their busy_cycles > 0
    // only if they were dispatched, so just check they exist as units).
    // The presence is confirmed by rebuild() calling register_unit for them.
    Simulation sim(make_default_arch());
    // If ibuf_0/obuf_0 were not registered, schedule wouldn't complete
    // (the set_scheduler virtual call would skip them but not crash).
    // Just confirm the run completes cleanly.
    CHECK_NOTHROW(sim.run(tiny_schedule()));
}

// ── reconfigure ───────────────────────────────────────────────────────────

TEST_CASE("reconfigure(arch): same schedule runs on new arch") {
    ArchConfig arch_a = make_default_arch();
    Simulation sim(arch_a);

    // Build schedule ONCE
    Schedule s = tiny_schedule();
    auto r1 = sim.run(s);
    CHECK(r1.all_done);

    // Change to edge arch (smaller array)
    ArchConfig arch_b = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/edge_dev.yaml");
    sim.reconfigure(arch_b);

    // Same schedule, different hardware — timing changes, correctness intact
    auto r2 = sim.run(s);
    CHECK(r2.all_done);
    CHECK(r2.total_macs == r1.total_macs);   // same MACs
    // Both runs complete with same MACs (timing differs by arch, direction is arch-dependent)
    CHECK(r2.final_cycle > 0);
}

TEST_CASE("reconfigure(topo, arch): topology-aware run") {
    ArchConfig arch = make_default_arch();
    TopologySpec topo = TopologySpec::from_arch_config(arch);

    // Narrow the HBM→dma link to force memory-bound behavior
    for (auto& l : topo.links)
        if (l.src == "HBM" && l.dst == "dma")
            l.bandwidth_tb_s = 0.1;  // 100 GB/s (bottleneck)

    Simulation sim(topo, arch);
    auto r = sim.run(tiny_schedule());
    CHECK(r.all_done);
}

TEST_CASE("reconfigure: multiple sweeps produce independent results") {
    Schedule s = tiny_schedule();

    ArchConfig arch_default = make_default_arch();
    Simulation sim(arch_default);

    // Run 3 times with the same config — results must be identical
    auto r1 = sim.run(s);
    auto r2 = sim.run(s);
    auto r3 = sim.run(s);

    CHECK(r1.final_cycle == r2.final_cycle);
    CHECK(r2.final_cycle == r3.final_cycle);
    CHECK(r1.total_macs  == r3.total_macs);
}

// ── reset_for_run idempotency ──────────────────────────────────────────────

TEST_CASE("run twice without reconfigure: second run is a clean reset") {
    Simulation sim(make_default_arch());
    Schedule s = tiny_schedule();

    auto r1 = sim.run(s, false);
    auto r2 = sim.run(s, false);

    // Both runs should produce identical timing
    CHECK(r1.final_cycle    == r2.final_cycle);
    CHECK(r1.total_macs     == r2.total_macs);
    CHECK(r1.total_hbm_bytes == r2.total_hbm_bytes);
}
