# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file nntile/tests/tile/CMakeLists.txt
# Tests for TileGraph operations
#
# @version 2.0.0

if(BUILD_COVERAGE)
    setup_target_for_coverage_lcov(NAME coverage_tile
        EXECUTABLE ctest -R tests_tile_
        LCOV_ARGS --no-external
        GENHTML_ARGS --prefix ${PROJECT_SOURCE_DIR})
endif()

set(TESTS_TILE_CATCH2
    "adam_step"
    "adamw_step"
    "add"
    "add_fiber"
    "add_fiber_inplace"
    "add_inplace"
    "add_slice"
    "add_slice_inplace"
    "clear"
    "copy"
    "copy_intersection"
    "embedding"
    "embedding_backward"
    "fill"
    "gelu"
    "gelu_backward"
    "gelu_inplace"
    "gemm"
    "gelutanh"
    "gelutanh_backward"
    "gelutanh_inplace"
    "hypot"
    "hypot_inplace"
    "hypot_scalar_inverse"
    "logsumexp"
    "mask_scalar"
    "maxsumexp"
    "multiply"
    "multiply_fiber"
    "multiply_fiber_inplace"
    "multiply_inplace"
    "multiply_slice"
    "norm"
    "norm_fiber"
    "norm_fiber_inplace"
    "norm_slice"
    "norm_slice_inplace"
    "randn"
    "relu"
    "relu_backward"
    "relu_inplace"
    "rope"
    "rope_backward"
    "scale"
    "scale_fiber"
    "scale_inplace"
    "scale_slice"
    "sgd_step"
    "silu"
    "silu_backward"
    "silu_inplace"
    "softmax"
    "softmax_inplace"
    "subtract_indexed_outputs"
    "sum"
    "sum_fiber"
    "sum_slice"
    "sumprod_fiber"
    "sumprod_slice"
    "total_sum_accum"
    "transpose"
)

set(TESTS_TILE_ROOT_CATCH2
    "append_tensor_graph_phase"
    "chunked_big"
    "chunked_staged_probe"
    "chunked_swap_conv_randn_ab"
    "add_mixed_tile"
    "tile_graph"
    "execution_driver"
    "execution_daemon"
    "remote_execution_driver"
    "phase_session"
    "simulate_graph"
    "context_workers"
    "compiler_plugin"
)


foreach(test IN LISTS TESTS_TILE_CATCH2)
    add_test_set(TARGET_NAME tests_tile_ops_${test}
        EXEC_NAME test_${test}
        SOURCES ops/${test}.cc
        LINK_LIBRARIES nntile::nntile Catch2::Catch2WithMain
        COV_ENABLE ${BUILD_COVERAGE}
        COV_NAME coverage_tile_ops_${test}
        COV_GLOBAL coverage_tile coverage
    )
    target_include_directories(tests_tile_ops_${test} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..)
endforeach()

foreach(test IN LISTS TESTS_TILE_ROOT_CATCH2)
    # The wire framing only: tier0, the libraries and no runtime. The
    # simulated graph, the context over a worker description and the
    # compiler seam: tier1, a runtime without hardware. With the CUDA kind
    # the seam's binary adds a case that executes the plugin's tiles on a
    # device; it returns early where the host has none, as nnhaul_simulate's
    # device-gated cases do, so the binary passes without hardware there.
    set(_tile_labels "")
    if(test STREQUAL "remote_execution_driver")
        set(_tile_labels "tier0")
    elseif(test STREQUAL "simulate_graph" OR test STREQUAL "context_workers"
        OR test STREQUAL "compiler_plugin")
        set(_tile_labels "tier1")
    endif()
    add_test_set(TARGET_NAME tests_tile_${test}
        EXEC_NAME test_${test}
        SOURCES ${test}.cc
        LINK_LIBRARIES nntile::nntile Catch2::Catch2WithMain
        COV_ENABLE ${BUILD_COVERAGE}
        COV_NAME coverage_tile_${test}
        COV_GLOBAL coverage_tile coverage
    )
    if(_tile_labels)
        set_tests_properties(tests_tile_${test} PROPERTIES
            LABELS "${_tile_labels}")
    endif()
    target_include_directories(tests_tile_${test} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..)
endforeach()

# The daemon suite includes a deliberate 11 s idle-session case and
# concurrent start/stop stress.
set_tests_properties(tests_tile_execution_daemon PROPERTIES TIMEOUT 120)
# The phase suite re-execs a census child and runs the FP16/BF16 cases.
set_tests_properties(tests_tile_phase_session PROPERTIES TIMEOUT 120)
# The chunked big-tile graph test re-execs itself for the deep-chunk
# ladder mode (two full legs).
set_tests_properties(tests_tile_chunked_big PROPERTIES TIMEOUT 120)
# The adversarial staging probes run multiple tight-cap sessions and a
# contiguous-mode child process.
set_tests_properties(tests_tile_chunked_staged_probe PROPERTIES TIMEOUT 300)

# The compiler plugins of tests_tile_compiler_plugin: the example plugin,
# nine the loader must refuse, one that ends the process as it opens, and
# two that ask what the header says of the loader (its lock while a plugin
# runs, and a plugin with no token), each the same source built with
# another NNTILE_TEST_COMPILER_FAULT. They link the shared nntile the test
# links: a plugin lowers with the library its host runs; the one that
# stands for a plugin with a copy of its own only defines another
# library's token. The last one links nothing, to have no token: it takes
# the include directories of nntile::nntile, and not its library
# (LINKS_NOTHING). That name is the tree's target's and the installed
# package's: a build of the tests against an installed package has no
# target of the plain name. The test reads each library's path, and is
# built once they are. The test opens the example itself to read its
# counts.
function(nntile_compiler_test_module name fault)
    add_library(nntile_test_compiler_${name} SHARED
        compiler_plugin_module.cc)
    if("${ARGN}" STREQUAL "LINKS_NOTHING")
        target_include_directories(nntile_test_compiler_${name} PRIVATE
            $<TARGET_PROPERTY:nntile::nntile,INTERFACE_INCLUDE_DIRECTORIES>)
    else()
        target_link_libraries(nntile_test_compiler_${name} PRIVATE nntile::nntile)
    endif()
    target_compile_definitions(nntile_test_compiler_${name} PRIVATE
        "NNTILE_TEST_COMPILER_FAULT=${fault}")
    set_target_properties(nntile_test_compiler_${name} PROPERTIES
        OUTPUT_NAME "nntile_compiler_${name}" PREFIX "")
    string(TOUPPER "${name}" _plugin_define)
    target_compile_definitions(tests_tile_compiler_plugin PRIVATE
        "NNTILE_TEST_COMPILER_${_plugin_define}=\"$<TARGET_FILE:nntile_test_compiler_${name}>\"")
    add_dependencies(tests_tile_compiler_plugin
        nntile_test_compiler_${name})
endfunction()
target_link_libraries(tests_tile_compiler_plugin PRIVATE ${CMAKE_DL_LIBS})
nntile_compiler_test_module(plugin 0)
nntile_compiler_test_module(bad_version 1)
nntile_compiler_test_module(bad_nocreate 2)
nntile_compiler_test_module(bad_none 3)
nntile_compiler_test_module(bad_throws 4)
nntile_compiler_test_module(bad_throws_int 5)
nntile_compiler_test_module(bad_version_throws 6)
nntile_compiler_test_module(bad_own_library 7)
nntile_compiler_test_module(bad_identity_throws 8)
nntile_compiler_test_module(bad_noentries 9)
nntile_compiler_test_module(bad_init_throws 10)
nntile_compiler_test_module(probes_the_lock 11)
# The plugin already loaded that the probes call back for.
target_compile_definitions(nntile_test_compiler_probes_the_lock PRIVATE
    "NNTILE_TEST_COMPILER_OTHER=\"$<TARGET_FILE:nntile_test_compiler_plugin>\"")
nntile_compiler_test_module(hides_the_token 12 LINKS_NOTHING)
