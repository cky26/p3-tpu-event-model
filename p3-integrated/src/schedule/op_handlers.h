#pragma once
#include "config/arch_config.h"
#include "config/topology_spec.h"
#include "schedule/op_registry.h"
#include <cstdint>
#include <string>

namespace sim {

// Register all built-in op handlers.
//
// topo is used to look up per-link bandwidth (HBM↔DMA, IBUF↔Systolic, etc.)
// so that op handlers reflect the actual topology, not hardcoded assumptions.
//
// When topo.has_links() is false, handlers fall back to reading bandwidth
// directly from arch — preserving backward compatibility with code that
// constructs Simulation from ArchConfig only.
void register_builtin_ops(OpRegistry& registry,
                           const ArchConfig& arch,
                           const TopologySpec& topo);

uint32_t resolve_dim(const ParamMap& params, const std::string& key,
                     const ArchConfig& arch, uint32_t def = 0);
uint32_t dtype_bytes(const std::string& precision);

} // namespace sim
