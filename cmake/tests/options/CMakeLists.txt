# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file cmake/tests/options/CMakeLists.txt
# The NNTile configure of cmake/NNTileOptions.cmake under facts of its own.
#
# @version 2.0.0

# A configure of this directory runs the tree's option configure exactly as
# CMakeLists.txt does, with the probes replaced: every fact of the machine
# is a FACT_* argument and every option's resolved value is checked against
# its EXPECT_* argument. tools/test_cmake_options.sh runs the scenarios. By
# hand:
#   cmake -S cmake/tests/options -B build-options-test \
#     -DSCENARIO=example -DFACT_CUDA_COMPILER=ON -DFACT_TORCH=ON \
#     -DFACT_PYTHON=ON -DEXPECT_NNTILE_ENABLE_CUDA=ON \
#     -DEXPECT_BUILD_TORCH_NNTILE=ON -DCUDAToolkit_ROOT=<a CUDA toolkit>
# A scenario that must fail ends in FATAL_ERROR; the script reads the
# message. TEST_ENCLOSING=ON gives BUILD_COVERAGE a value as an enclosing
# project would, before the configure; TEST_ENCLOSING_VARIABLE=ON leaves
# BUILD_LIBTORCH_NNTILE as a variable in scope, the other way to give one;
# TEST_ENCLOSING_BAD=ON leaves BUILD_TESTING one that is none of the three.
# Of the declaration order: TEST_PARAMETER_ORDER=ON declares, before the
# configure, a parameter whose code reads one of its switches, and
# TEST_PARAMETER_CHECK_ORDER=ON one whose check does;
# TEST_RIGHT_ORDER=ON declares, after it, an option after the one it
# reads, the order the tree keeps; TEST_WRONG_ORDER=ON one before the
# option it reads, and TEST_WRONG_AUTO_IF=ON one whose AUTO_IF does. Of a
# declaration: TEST_TWICE=ON declares one the configure declared already,
# and TEST_NO_RESOLVE=ON a parameter without the code that gives its
# value. TEST_PIP_TWICE=ON includes the pip rule a second time, as the
# engine's directory does where the tree has read it. TEST_NOT_ONE_OF=ON
# gives a parameter, as an enclosing project
# would, a value; NOT_ONE_OF is the value. TEST_ENGINE_ARCHITECTURES=ON
# declares the architecture list as the nnhaul directory does where it
# enables the CUDA language. Where the wheel is built, the version it
# takes is printed.
#
# The CUDA language is not enabled here: enable_language is replaced by one
# that says it ran. CXX is, as the tree's configure has it loaded: with no
# language CMake searches no multiarch directory, and its FindCUDAToolkit
# (which looks for librt where the CUDA language is not enabled) would find
# none and warn. What else the device kind needs of the toolkit is the
# real configure's (nntile_enable_cuda_language runs), over a toolkit of the
# scenario's own, CUDAToolkit_ROOT: a tree with a version file, the header
# and libcudart that FindCUDAToolkit asks for, and libcublas where the
# scenario puts it.

cmake_minimum_required(VERSION 3.24)
project(NNTileOptionsTest LANGUAGES CXX)

include("${CMAKE_CURRENT_LIST_DIR}/../../NNTileOptions.cmake")

# The configure finds the pip CUDA module through PROJECT_SOURCE_DIR, as
# the tree does, and reads the NVIDIA_* paths, NNTILE_PREFIX,
# TORCH_NNTILE_PREFIX and NNHAUL_ROOT from the environment: this project
# stands where the tree's does, and no path of the machine's is read here
# (cmake/tests/pip-cuda runs the pip rule over trees of its own). The
# environment is cleared of them, the two prefixes and the root excepted
# where TEST_ENVIRONMENT_PREFIXES=ON: the scenario sets them itself.
set(PROJECT_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../..")
foreach(_var IN ITEMS NVIDIA_CUBLAS_LIBRARY_PATH
        NVIDIA_CUBLAS_INCLUDE_PATH NVIDIA_CUDA_RUNTIME_LIBRARY_PATH
        NVIDIA_CUDA_RUNTIME_INCLUDE_PATH NNTILE_CUDA_FROM_PIP)
    unset(ENV{${_var}})
endforeach()
if(NOT TEST_ENVIRONMENT_PREFIXES)
    unset(ENV{NNTILE_PREFIX})
    unset(ENV{TORCH_NNTILE_PREFIX})
    unset(ENV{NNHAUL_ROOT})
endif()

# The probes, replaced. The facts are the ones the real probes set, and
# each says that it ran: a scenario reads what was looked for. Where the
# scenario names a prefix (FACT_PREFIX_ON_PATH for the library's,
# FACT_BRIDGE_PREFIX_ON_PATH for the bridge's), the probe checks that it is
# on CMAKE_PREFIX_PATH already: the configure puts an asked one there
# before the installed package is looked for, under which its package
# config finds what it depends on. FACT_INSTALLED_NNTILE_STOPPED=ON: the
# package's config is there and stopped at a dependency it did not find,
# as find_dependency leaves one.
# FACT_BRIDGE_PACKAGE_DIRECTORY_IN_CACHE=ON: the bridge's package directory
# is in the cache as a configure before leaves it (the real find_package
# writes one); nothing in this configure looked for it unless the probe runs.
function(_options_test_prefix_on_path _what _prefix)
    if(NOT "${_prefix}" STREQUAL "" AND NOT "${_prefix}" IN_LIST CMAKE_PREFIX_PATH)
        message(FATAL_ERROR "options test: the installed ${_what} was "
            "looked for with '${_prefix}' not on CMAKE_PREFIX_PATH, which "
            "is '${CMAKE_PREFIX_PATH}'")
    endif()
endfunction()

function(nntile_probe_installed_nntile)
    message(STATUS "options test: the probe ran: installed nntile")
    _options_test_prefix_on_path(nntile "${FACT_PREFIX_ON_PATH}")
    if(FACT_INSTALLED_NNTILE_STOPPED)
        set(nntile_DIR "/fact/nntile/lib/cmake/nntile" PARENT_SCOPE)
        set(nntile_NOT_FOUND_MESSAGE "stopped by the test" PARENT_SCOPE)
    elseif(FACT_INSTALLED_NNTILE)
        set(nntile_FOUND TRUE PARENT_SCOPE)
        set(nntile_DIR "/fact/nntile/lib/cmake/nntile" PARENT_SCOPE)
        set(NNTILE_BUILT_WITH_CUDA "${FACT_INSTALLED_NNTILE_CUDA}" PARENT_SCOPE)
    endif()
endfunction()

function(nntile_probe_cuda_compiler)
    message(STATUS "options test: the probe ran: cuda")
    if(FACT_CUDA_COMPILER)
        set(NNTILE_CUDA_COMPILER "/fact/nvcc" PARENT_SCOPE)
    endif()
endfunction()

macro(enable_language)
    message(STATUS "options test: the CUDA language was enabled")
    set(FACT_CUDA_LANGUAGE_ENABLED ON)
endmacro()

function(nntile_probe_torch)
    message(STATUS "options test: the probe ran: torch")
    if(FACT_TORCH)
        set(Torch_FOUND TRUE PARENT_SCOPE)
    endif()
endfunction()

function(nntile_probe_installed_torch_nntile)
    message(STATUS "options test: the probe ran: installed torch_nntile")
    _options_test_prefix_on_path(bridge "${FACT_BRIDGE_PREFIX_ON_PATH}")
    if(FACT_INSTALLED_TORCH_NNTILE_STOPPED)
        set(torch_nntile_DIR "/fact/torch_nntile/lib/cmake/torch_nntile" PARENT_SCOPE)
        set(torch_nntile_NOT_FOUND_MESSAGE "stopped by the test" PARENT_SCOPE)
    elseif(FACT_INSTALLED_TORCH_NNTILE)
        set(torch_nntile_FOUND TRUE PARENT_SCOPE)
        set(torch_nntile_DIR "/fact/torch_nntile/lib/cmake/torch_nntile" PARENT_SCOPE)
    endif()
endfunction()

# The package directory a configure before left in the cache. The probe
# above, where it runs, makes a variable of the name that stands over it.
if(FACT_BRIDGE_PACKAGE_DIRECTORY_IN_CACHE)
    set(torch_nntile_DIR "/fact/torch_nntile/lib/cmake/torch_nntile"
        CACHE PATH "left in the cache by a configure before" FORCE)
endif()

function(nntile_probe_python)
    message(STATUS "options test: the probe ran: python")
    if(FACT_PYTHON)
        set(Python3_Interpreter_FOUND TRUE PARENT_SCOPE)
    endif()
endfunction()

if(TEST_ENCLOSING)
    nntile_set_option(BUILD_COVERAGE ON)
endif()
if(TEST_ENCLOSING_VARIABLE)
    set(BUILD_LIBTORCH_NNTILE OFF)
endif()
if(TEST_ENCLOSING_BAD)
    set(BUILD_TESTING MAYBE)
endif()

# TEST_PARAMETER_ORDER=ON declares, first, a parameter whose code reads a
# switch the configure declares after it: the resolver reads the
# declarations in their order.
if(TEST_PARAMETER_ORDER)
    nntile_option(NNTILE_TEST_EARLY "a parameter whose code reads a switch"
        PARAMETER RESOLVE [==[set(NNTILE_TEST_EARLY "${BUILD_TESTING}")]==])
endif()
# TEST_PARAMETER_CHECK_ORDER=ON declares, first, a parameter whose check
# does.
if(TEST_PARAMETER_CHECK_ORDER)
    nntile_option(NNTILE_TEST_EARLY_CHECK "a parameter whose check reads a switch"
        PARAMETER RESOLVE [==[set(NNTILE_TEST_EARLY_CHECK "x")]==]
        CHECK [==[
            if(NOT BUILD_TESTING)
                set(_unfit "the tests are off")
            endif()
        ]==])
endif()

nntile_configure_options()

# TEST_PIP_TWICE=ON includes the pip rule a second time, as the engine's
# directory does in a build where the tree has read it: once in a
# configure, a second include is nothing.
if(TEST_PIP_TWICE)
    include("${PROJECT_SOURCE_DIR}/cmake/NNTilePreferPipCuda.cmake")
endif()
if(TEST_WRONG_ORDER)
    nntile_option(NNTILE_TEST_FIRST "the first of two"
        REQUIRES NNTILE_TEST_SECOND "the second")
    nntile_option(NNTILE_TEST_SECOND "the second of two")
    nntile_resolve_options()
    message(FATAL_ERROR "options test: an option read one declared with it")
endif()
if(TEST_RIGHT_ORDER)
    nntile_option(NNTILE_TEST_SECOND "the second of two")
    nntile_option(NNTILE_TEST_FIRST "the first of two"
        REQUIRES NNTILE_TEST_SECOND "the second")
    nntile_resolve_options()
endif()
if(TEST_WRONG_AUTO_IF)
    nntile_option(NNTILE_TEST_AUTO "on only beside another"
        AUTO_IF NNTILE_TEST_LATE "the other option is off")
    nntile_option(NNTILE_TEST_LATE "the other option")
    nntile_resolve_options()
    message(FATAL_ERROR "options test: an option read one declared after it")
endif()
if(TEST_TWICE)
    nntile_option(BUILD_LIBNNTILE "declared again")
    nntile_resolve_options()
    message(FATAL_ERROR "options test: an option was declared twice")
endif()
if(TEST_NO_RESOLVE)
    nntile_option(NNTILE_TEST_VALUE "a parameter with no code" PARAMETER)
    nntile_resolve_options()
    message(FATAL_ERROR "options test: a parameter was declared with no code")
endif()
if(NOT_ONE_OF)
    # Given by this project, as an enclosing one gives a value.
    nntile_set_option(NNTILE_TEST_CHOICE "${NOT_ONE_OF}")
endif()
if(TEST_NOT_ONE_OF)
    nntile_option(NNTILE_TEST_CHOICE "one of two" PARAMETER ONE_OF FIRST SECOND
        RESOLVE [==[set(NNTILE_TEST_CHOICE FIRST)]==])
    nntile_resolve_options()
endif()
if(TEST_ENGINE_ARCHITECTURES)
    # As nnhaul/CMakeLists.txt does where it enables the CUDA language.
    nntile_cuda_architectures(75 "the one the engine's suites are built for")
    message(STATUS "options test: the architectures are ${CMAKE_CUDA_ARCHITECTURES}")
endif()

if(BUILD_TORCH_NNTILE)
    # As torch_nntile/cmake/TorchNntileWheel.cmake does, where the wheel is
    # built.
    nntile_configure_wheel_options()
    message(STATUS "options test: the wheel version is ${TORCH_NNTILE_WHEEL_VERSION}")
endif()
# What a prefix asked for put there, and nothing else: the scenarios give
# CMAKE_PREFIX_PATH empty.
message(STATUS "options test: CMAKE_PREFIX_PATH is '${CMAKE_PREFIX_PATH}'")

get_property(_options GLOBAL PROPERTY NNTILE_OPTIONS)
foreach(_opt IN LISTS _options)
    if(DEFINED EXPECT_${_opt} AND NOT "${${_opt}}" STREQUAL "${EXPECT_${_opt}}")
        message(FATAL_ERROR "options test (${SCENARIO}): ${_opt} resolved "
            "to '${${_opt}}', expected '${EXPECT_${_opt}}'")
    endif()
endforeach()
if(DEFINED EXPECT_CUDA_LANGUAGE AND
   NOT "${FACT_CUDA_LANGUAGE_ENABLED}" STREQUAL "${EXPECT_CUDA_LANGUAGE}")
    message(FATAL_ERROR "options test (${SCENARIO}): the CUDA language was "
        "'${FACT_CUDA_LANGUAGE_ENABLED}', expected '${EXPECT_CUDA_LANGUAGE}'")
endif()
message(STATUS "options test (${SCENARIO}): ok")
