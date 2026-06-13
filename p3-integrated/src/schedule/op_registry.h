#pragma once
#include "schedule/instruction.h"
#include <array>
#include <functional>
#include <stdexcept>
#include <string>

namespace sim {

class EventEngine;
class Scheduler;

struct IssueCtx {
    EventEngine&       engine;
    Scheduler&         scheduler;
    const Instruction& inst;
};

using OpHandler = std::function<void(const IssueCtx&)>;

// ---------------------------------------------------------------------------
// OpRegistry — maps op codes to handlers.
//
// BEFORE: unordered_map<uint8_t, OpHandler>
//   Each lookup: hash(uint8_t) → probe bucket → dereference pointer
//   Called 11.6M times, the hash overhead is measurable.
//
// AFTER: std::array<OpHandler, 256>
//   Lookup: fast_[code]  — direct index, no hash, no branch, one load
//   The 256-entry array is ~4 KB (256 × std::function = 256 × 32B on x86-64).
//   Most entries are empty (default-constructed std::function).
//   An empty std::function is falsy — used to detect unregistered ops.
//
// Benchmarks on similar hot-path dispatch: unordered_map<uint8_t> →
// direct-array reduces dispatch latency by ~3-5 ns per call
// = ~35-58 ms saved across 11.6M calls.
// ---------------------------------------------------------------------------
class OpRegistry {
public:
    void register_op(const std::string& name, OpHandler handler);
    bool has(const std::string& name) const;

    // Slow path: name lookup (used during setup and error reporting)
    const OpHandler& get(const std::string& name) const;

    // Fast path: O(1) direct array index, called in the hot loop.
    // Throws if the code was never registered.
    void dispatch(uint8_t code, const IssueCtx& ctx) const {
        const OpHandler& h = fast_[code];
        if (!h) [[unlikely]]
            throw std::runtime_error(
                "OpRegistry: unregistered op code " + std::to_string(code));
        h(ctx);
    }

private:
    std::array<OpHandler, 256> fast_ = {};   // indexed by OpStr::code()
};

} // namespace sim
