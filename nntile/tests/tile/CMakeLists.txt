# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file nntile/tests/tile_graph/CMakeLists.txt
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
    # simulated graph and the context over a worker description: tier1,
    # a runtime without hardware.
    set(_tile_labels "")
    if(test STREQUAL "remote_execution_driver")
        set(_tile_labels "tier0")
    elseif(test STREQUAL "simulate_graph" OR test STREQUAL "context_workers")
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
