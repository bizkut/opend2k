# RL environment (docs/rl-training-plan.md), included by CMakeLists.txt when D2K_BUILD_RL is ON:
# SDL-free skirmish data loading and the vectorized environment on top of d2k_core (d2k_rl), its
# C ABI as a shared library loaded by tools/rl with ctypes (d2k_rl_c), the headless throughput
# benchmark (d2k_bench) and the environment test (rl_env_test).

find_package(Threads REQUIRED)

# Engine revision stamp (d2k_engine_rev): the git tree ids of src/game and src/formats plus a
# "+dirty" flag, regenerated at every build so checkpoints record which simulation they came from.
set(D2K_RL_GEN_DIR "${CMAKE_BINARY_DIR}/generated/rl")
add_custom_target(d2k_rl_rev
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${D2K_RL_GEN_DIR}/engine_rev.hpp
            -P ${CMAKE_SOURCE_DIR}/cmake/RLRev.cmake
    BYPRODUCTS ${D2K_RL_GEN_DIR}/engine_rev.hpp
    COMMENT "RL engine revision stamp")

add_library(d2k_rl STATIC src/rl/sim_data.cpp src/rl/env.cpp src/rl/scripted.cpp)
add_dependencies(d2k_rl d2k_rl_rev)
target_include_directories(d2k_rl PRIVATE ${D2K_RL_GEN_DIR})
target_link_libraries(d2k_rl PUBLIC d2k_core Threads::Threads)
set_target_properties(d2k_rl d2k_core d2k_lua d2k_lzma PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(d2k_rl_c SHARED src/rl/d2k_rl_c.cpp)
target_link_libraries(d2k_rl_c PRIVATE d2k_rl)
set_target_properties(d2k_rl_c PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)  # the C ABI, without dllexport markup

add_executable(d2k_bench src/rl/bench.cpp)
target_link_libraries(d2k_bench PRIVATE d2k_rl)

add_executable(rl_env_test tests/rl_env_test.cpp)
target_link_libraries(rl_env_test PRIVATE d2k_rl_c d2k_rl)
target_compile_definitions(rl_env_test PRIVATE D2K_GAME_DATA_DIR="${D2K_TEST_DATA_DIR_FWD}")
add_test(NAME rl_env_test COMMAND rl_env_test)

foreach(t d2k_rl d2k_rl_c d2k_bench)
    d2k_project_options(${t})
    d2k_warnings(${t})
endforeach()
d2k_project_options(rl_env_test)
