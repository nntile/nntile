# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file CMakeLists.txt
# Top-level CMake (unified nntile package).
#
# @version 2.0.0

cmake_minimum_required(VERSION 3.24)
message(STATUS "Using CMake ${CMAKE_VERSION}")

project(NNTile VERSION 2.0.0 LANGUAGES CXX C)

# NNHAUL_ROOT is a build option here, and CMake's own name for the root of
# a search for the package nnhaul (its <PACKAGENAME>_ROOT, in the upper
# case under CMP0144). With the policy unset, find_package(nnhaul) warns
# while the option names a directory or the environment variable of the
# name is set, and searches under neither. The option configure puts the
# root on CMAKE_PREFIX_PATH itself, as a prefix asked for, so that the
# installed nntile package's find_dependency(nnhaul) finds the engine
# there whatever the policy. Set to NEW, CMake searches under the option's
# value too, and says nothing.
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()

# Installed shared libraries resolve their siblings (libnnhaul beside
# libnntile) without LD_LIBRARY_PATH.
if(UNIX AND NOT APPLE)
    if(NOT CMAKE_INSTALL_RPATH MATCHES "\\$ORIGIN")
        if(DEFINED CMAKE_INSTALL_RPATH AND NOT CMAKE_INSTALL_RPATH STREQUAL "")
            set(CMAKE_INSTALL_RPATH "$ORIGIN;${CMAKE_INSTALL_RPATH}")
        else()
            set(CMAKE_INSTALL_RPATH "$ORIGIN")
        endif()
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# NNTile 2.0 has exactly one runtime, NNHaul, and its codelets are
# chunked-only. CUDA is its one device kind. NNTILE_ENABLE_CUDA=OFF keeps
# the vendor-free core (the planner, the checker, the simulator and the
# test tree) and builds no device kind and no CUDA kernel, so such a build
# plans and simulates but cannot execute a device codelet. NNTile 2.0 has
# one torch_nntile stack: classic nntile kernels and models. There is no
# ATen-on-nntile dispatch family to select.

# The build options, every one AUTO by default: cmake/NNTileOptions.cmake
# says what each is, how AUTO deduces it and what a value given does. The
# switches: BUILD_SHARED_LIBS, BUILD_LIBNNTILE, BUILD_TESTING,
# BUILD_COVERAGE, NNTILE_ENABLE_CUDA, NNTILE_CUDA_FROM_PIP (where the CUDA
# toolkit is found), BUILD_LIBTORCH_NNTILE, BUILD_TORCH_NNTILE,
# TORCH_NNTILE_WHEEL_REPAIR, and the fetched nlohmann_json's install,
# JSON_Install (where the library is fetched). The parameters:
# CMAKE_CUDA_ARCHITECTURES (where the CUDA language is enabled), the
# NVIDIA_* paths (where the toolkit is found), NNTILE_PREFIX and
# TORCH_NNTILE_PREFIX, the wheel's version and directory (where the wheel
# is built), NNHAUL_ROOT, the embedded nnhaul's, and the Catch2 tag
# (where none is installed and the tree fetches it). The library's prefix
# asked for is on CMAKE_PREFIX_PATH from the moment the installed library
# is looked for, so that the package under it finds its dependencies
# there too. The libraries are shared:
# BUILD_SHARED_LIBS=OFF stops the configure. The configure enables the CUDA
# language when the device kind is built, and includes CTest once
# BUILD_TESTING is resolved. Tests are added only for the components that
# are built.
include(NNTileOptions)
nntile_configure_options()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED TRUE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

macro(nntile_apply_common_includes target)
    # BUILD_INTERFACE only: install export uses INSTALL_INTERFACE on
    # libnntile.
    target_include_directories(${target} PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/nntile/include>"
        "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>"
    )
    target_include_directories(${target} PRIVATE
        "${PROJECT_SOURCE_DIR}/external"
    )
    target_link_libraries(${target} PUBLIC
        "$<BUILD_INTERFACE:nnhaul>"
        "$<INSTALL_INTERFACE:nnhaul::nnhaul>")
endmacro()

macro(nntile_propagation_scope target out_var)
    get_target_property(_imported ${target} IMPORTED)
    if(_imported)
        set(${out_var} INTERFACE)
    else()
        set(${out_var} PUBLIC)
    endif()
endmacro()

macro(nntile_apply_cuda target)
    nntile_propagation_scope(${target} _scope)
    if(NNTILE_LINK_CUDA)
        target_link_libraries(${target} ${_scope} CUDA::cublas)
    endif()
endmacro()

# nlohmann_json, installed with NNTile so find_dependency(nlohmann_json)
# works for the consumers of the package.
add_subdirectory("external")

# NNTILE_USE_CUDA reaches the sources through nntile/defs.h; NNTILE_LINK_CUDA
# puts cuBLAS on the link line of libnntile and its tests.
set(NNTILE_USE_CUDA ${NNTILE_ENABLE_CUDA})
set(NNTILE_LINK_CUDA ${NNTILE_ENABLE_CUDA})

# A layered build (BUILD_LIBNNTILE=OFF) has the installed nntile package
# found by the option configure already, before NNTileBackends.cmake
# decides to vendor the in-tree engine; otherwise the imported
# nnhaul::nnhaul target collides with the in-tree alias from
# add_subdirectory(nnhaul).
include("${PROJECT_SOURCE_DIR}/cmake/NNTileBackends.cmake")

# An external NNHAUL_ROOT is not copied into this install prefix, so the
# install-verification test must not demand its headers/library there.
set(NNTILE_NNHAUL_EXTERNAL FALSE)
if(NOT NNHAUL_ROOT STREQUAL "")
    set(NNTILE_NNHAUL_EXTERNAL TRUE)
endif()

if(BUILD_COVERAGE)
    include(CodeCoverage)
    append_coverage_compiler_flags()
    set(COVERAGE_EXCLUDES "${PROJECT_SOURCE_DIR}/nntile/tests/*"
        "${PROJECT_BINARY_DIR}/nntile/tests/*")
    setup_target_for_coverage_lcov(NAME coverage
        EXECUTABLE ctest
        LCOV_ARGS --no-external
        GENHTML_ARGS --prefix ${PROJECT_SOURCE_DIR})
endif()

# LibTorch is required for libtorch_nntile (found by the option configure
# when it could be built; REQUIRED here, so that a LibTorch that is
# there at the configure and gone at this point is named).
if(BUILD_LIBTORCH_NNTILE)
    find_package(Torch REQUIRED)
    message(STATUS "LibTorch found: ${TORCH_INSTALL_PREFIX}")
endif()

if(BUILD_LIBNNTILE)
    add_subdirectory(nntile)
endif()

if(BUILD_LIBTORCH_NNTILE)
    if(NOT TARGET nntile AND NOT TARGET nntile::nntile)
        find_package(nntile REQUIRED CONFIG HINTS "${NNTILE_PREFIX}")
    endif()
    add_subdirectory(torch_nntile)
endif()

# Wheel against installed libs only (no libtorch_nntile rebuild).
if(BUILD_TORCH_NNTILE AND NOT BUILD_LIBTORCH_NNTILE)
    if(NOT TARGET torch_nntile AND NOT TARGET torch_nntile::torch_nntile)
        find_package(torch_nntile REQUIRED CONFIG HINTS "${TORCH_NNTILE_PREFIX}" "${NNTILE_PREFIX}")
    endif()
    include("${PROJECT_SOURCE_DIR}/torch_nntile/cmake/TorchNntileWheel.cmake")
endif()

# C++ tests follow BUILD_TESTING. In-tree builds add nntile/tests from
# nntile/CMakeLists.txt; a layered build with BUILD_LIBNNTILE=OFF links the
# same suite against an installed prefix. The torch bridge keeps its own
# C++ suite (model/submodule forward+backward smoke); the Python suite is
# forward-only for those bindings.
if(BUILD_TESTING)
    if(NOT BUILD_LIBNNTILE)
        if(NOT TARGET nntile AND NOT TARGET nntile::nntile)
            find_package(nntile REQUIRED CONFIG HINTS "${NNTILE_PREFIX}")
        endif()
        add_subdirectory(
            "${PROJECT_SOURCE_DIR}/nntile/tests"
            "${PROJECT_BINARY_DIR}/nntile/tests")
    endif()
    if(BUILD_LIBTORCH_NNTILE OR BUILD_TORCH_NNTILE)
        add_subdirectory(
            "${PROJECT_SOURCE_DIR}/torch_nntile/tests"
            "${PROJECT_BINARY_DIR}/torch_nntile/tests")
    endif()
endif()
