# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file nntile/tests/nnhaul/CMakeLists.txt
# Kernel-versus-wrapper comparisons on the NNHaul backend. These test the
# nntile side of the integration (nntile + nnhaul), not NNHaul alone.
# They exist only in a build with the CUDA device kind: their harness
# includes the vendor header and they execute CUDA codelets.
#
# @version 2.0.0

if(NOT NNTILE_ENABLE_CUDA)
    return()
endif()

function(nnhaul_wrapper_test name)
    set(target "tests_nnhaul_${name}")
    add_executable(${target} "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cc")
    target_link_libraries(${target} PRIVATE nntile::nntile CUDA::cudart
        CUDA::cublas)
    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror -Wpedantic>)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES
        TIMEOUT 120
        LABELS "NNHAUL;SUBSYSTEM_KERNEL"
        ENVIRONMENT "NNHAUL_PROFILE_PATH=${CMAKE_CURRENT_BINARY_DIR}/${target}.profile;NNHAUL_SIMULATE=0;NNHAUL_SIM_PEERS=all")
endfunction()

set(NNHAUL_WRAPPER_TESTS
    "add"
    "add_inplace"
    "add_slice_inplace"
    "clear"
    "copy"
    "fill"
    "gelu"
    "gelu_inplace"
    "gelutanh"
    "gelutanh_inplace"
    "hypot"
    "hypot_inplace"
    "mask_scalar"
    "maxsumexp"
    "multiply"
    "multiply_inplace"
    "norm"
    "norm_fiber"
    "norm_fiber_inplace"
    "norm_slice_inplace"
    "relu"
    "relu_inplace"
    "scale"
    "scale_inplace"
    "silu"
    "silu_inplace"
    "softmax_inplace"
    "subcopy"
    "sum"
    "sum_slice"
    "sumprod_slice"
    "swap_two_axes"
    "transpose"
)


foreach(name IN LISTS NNHAUL_WRAPPER_TESTS)
    nnhaul_wrapper_test(${name})
endforeach()

# The vendor umbrella <nntile/cuda.hh> and the engine's <nnhaul/cuda.hh>
# compile the way a CUDA codelet includes them. No device work. CUDA-only
# like the wrapper tests, because it includes vendor headers.
add_executable(tests_nnhaul_cuda_header cuda_header.cc)
target_link_libraries(tests_nnhaul_cuda_header PRIVATE nntile::nntile
    CUDA::cudart CUDA::cublas)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tests_nnhaul_cuda_header PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror -Wpedantic>)
endif()
add_test(NAME tests_nnhaul_cuda_header COMMAND tests_nnhaul_cuda_header)
set_tests_properties(tests_nnhaul_cuda_header PROPERTIES
    TIMEOUT 60
    LABELS "NNHAUL;SUBSYSTEM_KERNEL")
