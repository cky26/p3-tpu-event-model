#include "doctest/doctest.h"
#include "config/topology_spec.h"
#include "config/arch_config.h"

using namespace sim;

// ── find_link ──────────────────────────────────────────────────────────────

TEST_CASE("find_link: returns nullptr when no links defined") {
    TopologySpec t;
    CHECK(t.find_link("HBM", "dma") == nullptr);
}

TEST_CASE("find_link: finds correct link by src+dst") {
    TopologySpec t;
    LinkSpec l1; l1.src="HBM";  l1.dst="dma";          l1.bandwidth_tb_s=2.0;
    LinkSpec l2; l2.src="dma";  l2.dst="ibuf";          l2.bandwidth_bytes_per_cycle=512;
    LinkSpec l3; l3.src="ibuf"; l3.dst="systolic";      l3.bandwidth_bytes_per_cycle=256;
    t.links = {l1, l2, l3};

    const LinkSpec* found = t.find_link("dma", "ibuf");
    REQUIRE(found != nullptr);
    CHECK(found->bandwidth_bytes_per_cycle == doctest::Approx(512));
}

TEST_CASE("find_link: returns nullptr for unknown pair") {
    TopologySpec t;
    LinkSpec l; l.src="HBM"; l.dst="dma"; l.bandwidth_tb_s=2.0;
    t.links = {l};
    CHECK(t.find_link("dma", "HBM") == nullptr);   // reverse direction
    CHECK(t.find_link("ibuf","systolic") == nullptr); // not present
}

// ── has_links ──────────────────────────────────────────────────────────────

TEST_CASE("has_links: false when empty") {
    TopologySpec t;
    CHECK_FALSE(t.has_links());
}

TEST_CASE("has_links: true when at least one link") {
    TopologySpec t;
    LinkSpec l; l.src="A"; l.dst="B";
    t.links = {l};
    CHECK(t.has_links());
}

// ── bandwidth_bpc ──────────────────────────────────────────────────────────

TEST_CASE("LinkSpec bandwidth_bpc: prefers bpc over tb_s") {
    LinkSpec l;
    l.bandwidth_bytes_per_cycle = 512;
    l.bandwidth_tb_s = 99.0;   // ignored when bpc is set
    CHECK(l.bandwidth_bpc(1.0) == doctest::Approx(512));
    CHECK(l.bandwidth_bpc(2.0) == doctest::Approx(512));
}

TEST_CASE("LinkSpec bandwidth_bpc: converts tb_s at given clock") {
    LinkSpec l;
    l.bandwidth_tb_s = 2.0;  // 2 TB/s
    // At 1 GHz: 2e12 / 1e9 = 2000 B/cyc
    CHECK(l.bandwidth_bpc(1.0) == doctest::Approx(2000));
    // At 2 GHz: 2e12 / 2e9 = 1000 B/cyc
    CHECK(l.bandwidth_bpc(2.0) == doctest::Approx(1000));
}

TEST_CASE("LinkSpec bandwidth_bpc: zero when neither specified") {
    LinkSpec l;
    CHECK(l.bandwidth_bpc(1.0) == doctest::Approx(0.0));
}

// ── from_arch_config ───────────────────────────────────────────────────────

TEST_CASE("from_arch_config: produces HBM->dma link") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TopologySpec t = TopologySpec::from_arch_config(arch);

    const LinkSpec* l = t.find_link("HBM", "dma");
    REQUIRE(l != nullptr);
    CHECK(l->bandwidth_tb_s  == doctest::Approx(arch.hbm.bandwidth_tb_s * arch.dma.channels));
    CHECK(l->latency_cycles  == arch.hbm.latency_cycles);
    CHECK(l->pipelined       == arch.hbm.pipelined);
}

TEST_CASE("from_arch_config: produces dma->ibuf link") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TopologySpec t = TopologySpec::from_arch_config(arch);

    const LinkSpec* l = t.find_link("dma", "ibuf");
    REQUIRE(l != nullptr);
    // bandwidth = systolic.rows * dtype_bytes (BF16 = 2)
    const double expected = static_cast<double>(arch.systolic.rows) * 2.0;
    CHECK(l->bandwidth_bytes_per_cycle == doctest::Approx(expected));
}

TEST_CASE("from_arch_config: produces obuf->vector_core link") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TopologySpec t = TopologySpec::from_arch_config(arch);

    const LinkSpec* l = t.find_link("obuf", "vector_core");
    REQUIRE(l != nullptr);
    CHECK(l->bandwidth_bytes_per_cycle > 0);
}

TEST_CASE("from_arch_config: all expected links present") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TopologySpec t = TopologySpec::from_arch_config(arch);
    CHECK(t.has_links());
    CHECK(t.find_link("HBM",          "dma")         != nullptr);
    CHECK(t.find_link("dma",          "ibuf")         != nullptr);
    CHECK(t.find_link("ibuf",         "systolic")     != nullptr);
    CHECK(t.find_link("systolic",     "obuf")         != nullptr);
    CHECK(t.find_link("obuf",         "access_core")  != nullptr);
    CHECK(t.find_link("access_core",  "ibuf")         != nullptr);
    CHECK(t.find_link("obuf",         "vector_core")  != nullptr);
    CHECK(t.find_link("vector_core",  "obuf")         != nullptr);
}

TEST_CASE("from_arch_config: clock_ghz matches arch") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TopologySpec t = TopologySpec::from_arch_config(arch);
    CHECK(t.clock_ghz == doctest::Approx(arch.clock_ghz));
}

// ── YAML loading ───────────────────────────────────────────────────────────

TEST_CASE("TopologySpec from_yaml_file: default topology") {
    TopologySpec t = TopologySpec::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/topologies/default.yaml");
    CHECK(t.clock_ghz > 0.0);
    CHECK(t.has_links());
    CHECK(t.find_link("HBM", "dma") != nullptr);
    CHECK_FALSE(t.units.empty());
}
