#pragma once
#include "config/arch_config.h"
#include "schedule/schedule.h"
#include <memory>
#include <string>

namespace sim {

// ---------------------------------------------------------------------------
// IScheduleSource — plug-in interface for anything that produces a Schedule.
//
// Any team (compiler team, scheduler team, workload team) implements this
// interface.  sim_main and Simulation know only this interface — they never
// import LlamaScheduleConfig, WorkloadGemm, or any other concrete type.
//
// Contract:
//   build() is called once per simulation run.  It receives the full
//   ArchConfig so the builder can adapt tile sizes, precision bytes, SRAM
//   capacity limits, etc. to the hardware being simulated.
//
//   minimal=true signals that trace-only metadata (labels, buffer-name
//   strings) should be omitted to reduce host RAM on large schedules.
//   This is timing-neutral: the timing model reads only numeric params.
//
// Implementing a new source:
//   1. Derive from IScheduleSource.
//   2. Store whatever config your builder needs in the constructor.
//   3. Implement build() to populate and return a Schedule using Builder.
//   4. Register with WorkloadRegistry::global().register_type("--my-flag", factory).
//
// Example skeleton:
//   class MyModelSource : public IScheduleSource {
//   public:
//       explicit MyModelSource(const std::string& path) { /* load config */ }
//       Schedule build(const ArchConfig& arch, bool minimal) override {
//           Builder b;
//           b.minimal = minimal;
//           // ... b.add(...) calls ...
//           return b.finish();
//       }
//       std::string describe() const override { return "my_model ..."; }
//   };
// ---------------------------------------------------------------------------
class IScheduleSource {
public:
    virtual ~IScheduleSource() = default;

    // Produce a simulation-ready Schedule for the given hardware topology.
    // arch    — the hardware config the schedule will run on
    // minimal — drop trace-only metadata to save host RAM (timing-neutral)
    virtual Schedule build(const ArchConfig& arch, bool minimal) = 0;

    // One-line description printed in the "pre-processing start" banner.
    virtual std::string describe() const = 0;
};

} // namespace sim
