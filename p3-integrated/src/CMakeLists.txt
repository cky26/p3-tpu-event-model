# Single library that holds the whole simulator.
# To add a new source file, append it to SIM_CORE_SOURCES — nothing else to touch.
set(SIM_CORE_SOURCES
    # ── core engine ─────────────────────────────────────────────────────────
    core/event_engine.cpp
    core/logger.cpp

    # ── configuration ────────────────────────────────────────────────────────
    config/arch_config.cpp
    config/topology_spec.cpp          # TopologySpec: explicit on-chip link graph

    # ── schedule IR ──────────────────────────────────────────────────────────
    schedule/schedule.cpp             # parses NodeKind from YAML
    schedule/builder.cpp              # public Builder (was private in llama_schedule.cpp)
    schedule/schedule_index.cpp       # CSR index for O(1) schedule reuse across sweeps
    schedule/op_registry.cpp          # 256-entry array dispatch (was unordered_map)
    schedule/op_handlers.cpp          # topology-aware bandwidth; scatter/gather ops
    schedule/scheduler.cpp            # CSR hot loop; uses ScheduleIndex (no copy)
    schedule/tiler.cpp
    schedule/llama_schedule.cpp

    # ── hardware units ────────────────────────────────────────────────────────
    units/printing_unit.cpp
    units/delay_unit.cpp
    units/systolic_unit.cpp
    units/dma_unit.cpp
    units/vector_unit.cpp
    units/access_unit.cpp
    units/buffer_unit.cpp             # SRAM banking model (now instantiated)

    # ── infrastructure ────────────────────────────────────────────────────────
    core/unit_factory.cpp             # creates Unit instances from TopologySpec
    sim/simulation.cpp                # Simulation facade with reconfigure()
)

add_library(sim_core STATIC ${SIM_CORE_SOURCES})

target_include_directories(sim_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(sim_core
    PUBLIC yaml-cpp::yaml-cpp
)
