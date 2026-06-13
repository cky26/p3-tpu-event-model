#pragma once
#include "schedule/schedule_source.h"
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace sim {

// ---------------------------------------------------------------------------
// WorkloadRegistry — maps CLI flags to IScheduleSource factories.
//
// This decouples sim_main (and Simulation) from every concrete workload type.
// Adding a new workload requires zero changes to sim_main: register the flag
// and factory once, and the CLI accepts it automatically.
//
// Registration (call once at startup, e.g. in main before arg parsing):
//
//   WorkloadRegistry::global().register_type(
//       "--my-model",
//       [](const std::string& path) {
//           return std::make_unique<MyModelSource>(path);
//       });
//
// Loading (in sim_main after arg parsing):
//
//   auto source = WorkloadRegistry::global().load("--my-model", path);
//   Schedule sched = source->build(arch, !trace);
//
// The registry is a plain singleton (no static-init ordering issues because
// register_type() is always called explicitly before load()).
// ---------------------------------------------------------------------------
class WorkloadRegistry {
public:
    // Factory: given a file path, construct the appropriate IScheduleSource.
    using Factory =
        std::function<std::unique_ptr<IScheduleSource>(const std::string& path)>;

    // Register a new source type under a CLI flag (e.g. "--llama-workload").
    // Overwrites silently if the flag is already registered — intentional, so
    // tests can swap implementations.
    void register_type(const std::string& flag, Factory factory) {
        factories_[flag] = std::move(factory);
    }

    // True if flag has been registered.
    bool has(const std::string& flag) const {
        return factories_.count(flag) > 0;
    }

    // Instantiate the source for `flag`, loading its config from `path`.
    // Throws std::runtime_error if flag is not registered.
    std::unique_ptr<IScheduleSource> load(const std::string& flag,
                                          const std::string& path) const {
        auto it = factories_.find(flag);
        if (it == factories_.end())
            throw std::runtime_error(
                "WorkloadRegistry: unknown workload flag \"" + flag + "\"");
        return it->second(path);
    }

    // Process-wide singleton.  All registration and loading goes through this.
    static WorkloadRegistry& global() {
        static WorkloadRegistry instance;
        return instance;
    }

private:
    std::unordered_map<std::string, Factory> factories_;
};

} // namespace sim
