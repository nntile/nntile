# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file cmake/tests/pip-cuda/CMakeLists.txt
# The configure of cmake/NNTilePreferPipCuda.cmake over package trees of
# its own.
#
# @version 2.0.0

# A configure of this directory runs the module where the tree includes
# it, after the CUDA toolkit is found, against two directories holding
# empty files named as the pip nvidia-* packages name their libraries.
# The paths are a scenario's to give, as cache entries on the command
# line or as NVIDIA_* environment variables. tools/test_cmake_options.sh
# runs the scenarios; its output is what the scenarios read.

cmake_minimum_required(VERSION 3.24)
project(NNTilePipCudaTest LANGUAGES NONE)

set(_pip "${CMAKE_CURRENT_BINARY_DIR}/nvidia")
file(MAKE_DIRECTORY "${_pip}/cublas/lib" "${_pip}/cublas/include"
    "${_pip}/cuda_runtime/lib" "${_pip}/cuda_runtime/include")
file(TOUCH "${_pip}/cublas/lib/libcublas.so.12"
    "${_pip}/cublas/lib/libcublasLt.so.12"
    "${_pip}/cuda_runtime/lib/libcudart.so.12")

include("${CMAKE_CURRENT_LIST_DIR}/../../NNTilePreferPipCuda.cmake")

message(STATUS "pip-cuda test: scenario ${SCENARIO}")
foreach(_name cublas cublasLt cudart)
    if(TARGET CUDA::${_name})
        message(STATUS "pip-cuda test: CUDA::${_name} is a target")
    else()
        message(STATUS "pip-cuda test: CUDA::${_name} is no target")
    endif()
endforeach()
