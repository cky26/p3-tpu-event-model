#pragma once
#include "config/arch_config.h"
#include "schedule/instruction.h"   // ParamMap
#include <cstdint>
#include <string>
#include <vector>

namespace sim {

// ---------------------------------------------------------------------------
// ASTRA-sim paper insight (ISPASS 2020 / 2023):
//
//   ASTRA-sim models distributed training with three explicit layers:
//     Workload  → computation graph  (our: Schedule / IScheduleSource)
//     System    → execution engine    (our: Simulation)
//     Network   → topology + links    (our: TopologySpec ← THIS FILE)
//
//   The network layer describes WHAT IS CONNECTED TO WHAT and at what
//   bandwidth.  It is separate from the compute parameters of each unit.
//   This lets you reconfigure connections independently of unit capability.
//
//   ASTRA-sim 2.0 extends this to multi-chip hierarchical topologies
//   (ring, mesh, torus, fat-tree) and disaggregated memory systems.
//   The ChipLinkSpec at the bottom of this file is the stub for that.
//
// Single-chip analogy:
//   Instead of "which NPU connects to which NIC at what bandwidth",
//   we describe "which functional unit connects to which at what bandwidth":
//
//     HBM ──[2 TB/s]──► dma ──[512 B/cyc]──► ibuf ──[256 B/cyc]──► systolic
//     systolic ──[256 B/cyc]──► obuf ──[128 B/cyc]──► vector_core
//     obuf ◄──[128 B/cyc]── vector_core
//     obuf ↔ access_core ↔ ibuf
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// LinkSpec — one directed connection between two named units.
//
// src and dst are logical unit-pool names ("systolic", "dma", "ibuf") or the
// special token "HBM" (off-chip external memory).
//
// Bandwidth can be given in TB/s (for HBM-style links, clock-dependent) or
// bytes/cycle (for on-chip links, clock-independent).  bandwidth_bpc()
// returns bytes/cycle regardless of which was specified.
// ---------------------------------------------------------------------------
struct LinkSpec {
    std::string src;
    std::string dst;

    // External memory links: specify bandwidth_tb_s + latency_cycles + pipelined
    double   bandwidth_tb_s        = 0.0;   // > 0 → use this; converts to bpc
    uint32_t latency_cycles        = 0;
    bool     pipelined             = true;

    // On-chip links: specify bandwidth_bytes_per_cycle (clock-independent)
    double   bandwidth_bytes_per_cycle = 0.0;  // > 0 → use this directly

    // Returns bytes/cycle for this link at the given clock.
    // Prefers bandwidth_bytes_per_cycle if set; falls back to bandwidth_tb_s.
    double bandwidth_bpc(double clock_ghz) const {
        if (bandwidth_bytes_per_cycle > 0.0)
            return bandwidth_bytes_per_cycle;
        if (bandwidth_tb_s > 0.0 && clock_ghz > 0.0)
            return (bandwidth_tb_s * 1e12) / (clock_ghz * 1e9);
        return 0.0;
    }
};

// ---------------------------------------------------------------------------
// UnitSpec — one hardware unit pool, described generically.
//
// type   → drives UnitFactory ("systolic", "dma", "vector", "access", "sram")
// name   → logical pool name used in schedules ("systolic", "dma", ...)
// count  → number of physical instances (systolic_0..count-1)
// params → unit-specific configuration
// ---------------------------------------------------------------------------
struct UnitSpec {
    std::string type;
    std::string name;
    uint32_t    count = 1;
    ParamMap    params;
};

// ---------------------------------------------------------------------------
// ChipLinkSpec — inter-chip topology (ASTRA-sim 2.0 multi-chip, STUB).
//
// Not yet wired to the simulation engine.  Described here so the topology
// YAML can capture multi-chip configs for future extension.
//
// ASTRA-sim models these as: Ring, Fully-Connected, Switch building blocks
// stacked into multi-dimensional hierarchies (Ring×Ring = 2D torus, etc.)
// ---------------------------------------------------------------------------
struct ChipLinkSpec {
    uint32_t    chip_count     = 1;
    std::string topology       = "ring";  // ring|mesh|torus|fully_connected
    double      bandwidth_gb_s = 0.0;     // per-link bandwidth
    double      latency_us     = 0.0;     // per-hop latency
    // TODO: when implementing, add collective algorithm selection
    //   std::string collective_algo = "ring";  // ring|tree|halving_doubling
};

// ---------------------------------------------------------------------------
// TopologySpec — the complete hardware topology graph.
//
// This separates WHAT EXISTS (units[]) and HOW THEY CONNECT (links[])
// from HOW GOOD each unit is (ArchConfig).
//
// Reconfiguring connections means editing links[].
// Reconfiguring compute power means editing ArchConfig or UnitSpec.params.
// Both can be done independently.
// ---------------------------------------------------------------------------
struct TopologySpec {
    double clock_ghz = 1.0;

    // Hardware units (pools).  If empty, Simulation falls back to ArchConfig.
    std::vector<UnitSpec> units;

    // Directed data-path connections.
    std::vector<LinkSpec> links;

    // ── Modeling knobs (mirror ArchConfig; override when using TopologySpec) ──
    bool structural_k_tiling = false;
    bool model_sram           = false;
    bool stage_double_buffer  = false;

    // ── Multi-chip extension stub (ASTRA-sim 2.0 inspired) ─────────────────
    ChipLinkSpec multi_chip;   // populated when chip_count > 1

    // ── Lookup ──────────────────────────────────────────────────────────────

    // Returns the link from src→dst, or nullptr if none is defined.
    // Op handlers call this to get connection bandwidth instead of reading
    // arch params directly.
    const LinkSpec* find_link(const std::string& src,
                               const std::string& dst) const;

    // True if at least one link is defined (i.e., topology was explicitly set).
    bool has_links() const { return !links.empty(); }

    // ── Construction ────────────────────────────────────────────────────────

    // Derive a default topology from an ArchConfig.
    // Produces the same connectivity the hardcoded op handlers assumed before
    // TopologySpec existed.  Use this for backward compatibility.
    static TopologySpec from_arch_config(const ArchConfig& arch);

    // Load from a YAML topology file.
    static TopologySpec from_yaml_file(const std::string& path);
    static TopologySpec from_yaml_string(const std::string& yaml);
};

} // namespace sim
