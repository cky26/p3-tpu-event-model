# Single test binary. To add a test: create tests/test_<thing>.cpp and add it below.
set(SIM_TEST_SOURCES
    doctest_main.cpp

    # ── existing tests ────────────────────────────────────────────────────────
    test_event_engine.cpp
    test_config.cpp
    test_schedule.cpp
    test_dummy_units.cpp
    test_fa2_schedule.cpp
    test_llama_schedule.cpp

    # ── new tests ─────────────────────────────────────────────────────────────
    test_node_kind.cpp          # NodeKind inference, Builder tagging, YAML round-trip
    test_topology.cpp           # TopologySpec link lookup, from_arch_config
    test_workload_registry.cpp  # WorkloadRegistry register/load/IScheduleSource contract
    test_simulation.cpp         # Simulation reconfigure(), reset, sweep, BufferUnit
)

add_executable(unit_tests ${SIM_TEST_SOURCES})
target_link_libraries(unit_tests PRIVATE sim_core doctest::doctest)

target_compile_definitions(unit_tests PRIVATE
    SIM_PROJECT_ROOT="${CMAKE_SOURCE_DIR}"
)

add_test(NAME unit_tests COMMAND unit_tests
         WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
