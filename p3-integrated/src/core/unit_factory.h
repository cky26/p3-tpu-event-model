#pragma once
#include "config/topology_spec.h"
#include "core/unit.h"
#include <memory>
#include <stdexcept>
#include <string>

namespace sim {

// ---------------------------------------------------------------------------
// UnitFactory — creates hardware Unit instances from a UnitSpec.
//
// This removes the hardcoded unit-creation loop from Simulation::rebuild(),
// so adding a new unit type means:
//   1. Create the unit .h/.cpp as before.
//   2. Add one case to UnitFactory::create().
//   3. Nothing else — Simulation::rebuild() loops generically over topology.units.
//
// Previously rebuild() was:
//   for (int i = 0; i < arch.systolic_units; i++)
//       engine.register_unit(make_unique<SystolicUnit>("systolic_" + i, arch.systolic));
//   for (int i = 0; i < arch.vector_cores; i++)
//       engine.register_unit(make_unique<VectorUnit>("vector_core_" + i, arch.vector_core));
//   ...
//
// Now it is:
//   for (const auto& spec : topo.units)
//       for (uint32_t i = 0; i < spec.count; i++)
//           engine.register_unit(UnitFactory::create(spec, i));
// ---------------------------------------------------------------------------
class UnitFactory {
public:
    // Create one physical unit instance from a UnitSpec.
    // index is the pool index (0-based), used to form the physical name
    // e.g. UnitSpec{name="systolic", count=4} → "systolic_0" .. "systolic_3"
    static std::unique_ptr<Unit> create(const UnitSpec& spec, uint32_t index,
                                         const ArchConfig& arch);
};

} // namespace sim
