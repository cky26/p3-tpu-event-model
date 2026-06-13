#include "schedule/builder.h"
#include "doctest/doctest.h"
#include "schedule/workload_registry.h"
#include "config/arch_config.h"

using namespace sim;

// ── Minimal IScheduleSource for testing ───────────────────────────────────

struct TwoInstrSource : IScheduleSource {
    std::string path_;
    explicit TwoInstrSource(const std::string& p) : path_(p) {}

    Schedule build(const ArchConfig& arch, bool minimal) override {
        Builder b;
        b.minimal = minimal;
        auto load = b.add("dma_load", "dma", "load",
                          {{"rows", int64_t(4)}, {"cols", int64_t(4)}});
        auto gemm = b.add("gemm", "systolic", "mma",
                          {{"M",int64_t(4)},{"K",int64_t(4)},{"N",int64_t(4)}}, {load});
        (void)gemm;
        return b.finish();
    }
    std::string describe() const override { return "two_instr:" + path_; }
};

// ── WorkloadRegistry tests ─────────────────────────────────────────────────

TEST_CASE("WorkloadRegistry: has() returns false before registration") {
    WorkloadRegistry reg;
    CHECK_FALSE(reg.has("--my-flag"));
}

TEST_CASE("WorkloadRegistry: register_type + has") {
    WorkloadRegistry reg;
    reg.register_type("--two-instr",
        [](const std::string& p){ return std::make_unique<TwoInstrSource>(p); });
    CHECK(reg.has("--two-instr"));
    CHECK_FALSE(reg.has("--other"));
}

TEST_CASE("WorkloadRegistry: load returns correct source") {
    WorkloadRegistry reg;
    reg.register_type("--two-instr",
        [](const std::string& p){ return std::make_unique<TwoInstrSource>(p); });

    auto source = reg.load("--two-instr", "some/path.yaml");
    REQUIRE(source != nullptr);
    CHECK(source->describe() == "two_instr:some/path.yaml");
}

TEST_CASE("WorkloadRegistry: load throws for unknown flag") {
    WorkloadRegistry reg;
    CHECK_THROWS_AS(reg.load("--nonexistent", "x"), std::runtime_error);
}

TEST_CASE("WorkloadRegistry: overwrite silently on re-register") {
    WorkloadRegistry reg;
    int calls = 0;
    reg.register_type("--flag",
        [&calls](const std::string& p){
            calls++;
            return std::make_unique<TwoInstrSource>(p);
        });
    reg.register_type("--flag",   // overwrite
        [](const std::string& p){ return std::make_unique<TwoInstrSource>("overwritten"); });

    auto src = reg.load("--flag", "x");
    CHECK(src->describe() == "two_instr:overwritten");
}

// ── IScheduleSource contract ───────────────────────────────────────────────

TEST_CASE("IScheduleSource::build produces a valid Schedule") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TwoInstrSource src("path");
    Schedule s = src.build(arch, false);

    REQUIRE(s.instructions.size() == 2);
    CHECK(s.instructions[0].kind == NodeKind::MEMORY);   // dma_load
    CHECK(s.instructions[1].kind == NodeKind::COMPUTE);  // gemm
}

TEST_CASE("IScheduleSource::build minimal=true drops labels") {
    ArchConfig arch = ArchConfig::from_yaml_file(
        SIM_PROJECT_ROOT "/configs/default.yaml");
    TwoInstrSource src("path");
    Schedule s = src.build(arch, /*minimal=*/true);

    for (const auto& inst : s.instructions)
        CHECK(inst.label.empty());
}

TEST_CASE("WorkloadRegistry::global is a singleton") {
    // global() should return the same registry across calls
    WorkloadRegistry& r1 = WorkloadRegistry::global();
    WorkloadRegistry& r2 = WorkloadRegistry::global();
    CHECK(&r1 == &r2);
}
