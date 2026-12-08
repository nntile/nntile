# SPDX-License-Identifier: MIT
# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNHaul is a task-based dynamic execution engine: a virtual planner
# builds one plan per batch from a drained snapshot, and a literal
# executor issues exactly the planned operations.
#
# @file CMakeLists.txt
# Top-level build: the libnnhaul target, its install/export rules, and
# the test suites. Works standalone and as an add_subdirectory /
# FetchContent subproject (at AUTO a subproject adds the target alone).
#
# @version 2.0.0

cmake_minimum_required(VERSION 3.18)

# Top-level or subproject. Computed before what a subproject leaves to
# the enclosing project (the standards, PIC, and the CUDA architecture
# list where the enclosing project enabled the language).
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(NNHAUL_IS_TOP_LEVEL ON)
else()
    set(NNHAUL_IS_TOP_LEVEL OFF)
endif()

project(nnhaul VERSION 2.0.0 LANGUAGES CXX)

# The options (cmake/NNTileOptions.cmake): the switches, AUTO (the
# default), ON or OFF, and the two parameters, the library's type and the
# default chunk class. CUDA is the one device kind today, and it is
# opt-out. OFF builds the vendor-free runtime: no device kind is linked,
# it plans, checks and simulates, and a kind may be registered or loaded.
# Configured on its own, AUTO builds the kind when a CUDA compiler is
# there, the suites, the example planner and the install rules, and ON
# without a compiler stops the configure. A subproject of another project
# adds none of the last three at AUTO, and the kind only where that
# project enabled the CUDA language. Embedded in an NNTile build the
# enclosing tree gives the switches their values before it adds this
# directory: the tests follow its BUILD_TESTING, the example planner is
# not built, the package is installed and the CUDA kind follows its
# NNTILE_ENABLE_CUDA; it gives the library's type too, SHARED.
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/NNTileOptions.cmake")
nntile_configure_nnhaul_options()

if(NNHAUL_ENABLE_CUDA)
    # The architecture list is an option, resolved before the language is
    # enabled, so CMake detects none. Where the enclosing configure
    # enabled the language already, CMake has set the list, and none is
    # declared here. This directory enables it on its own, and as a
    # subproject given ON by a project that enabled none: there the list
    # is this directory's default, 75.
    if(NOT CMAKE_CUDA_COMPILER_LOADED)
        nntile_cuda_architectures(75 "the one the engine's suites are built for")
    endif()
    # The CUDA language is what the .cu test suites and an embedder's
    # kernels compile with; the device kind itself speaks the runtime
    # API from C++.
    enable_language(CUDA)
endif()

# ---- the chunk class (runtime configuration) ----
# The chunk size is the engine's page. It is a RUNTIME value, read on
# first use from the NNHAUL_CHUNK_SIZE_MB environment variable (MiB, a
# power of two). The option NNHAUL_DEFAULT_CHUNK_SIZE_MB only fixes the
# DEFAULT used when the env variable is unset; the generated nnhaul/defs.h
# carries the runtime accessors NNTile also reads, so the two sides
# cannot disagree. A value given is checked by the option: a power of two.
# defs.h says which device kind the library was built with, for a
# consumer that has a CUDA switch of its own (the NNTile tree refuses a
# mismatch at its configure time).
if(NNHAUL_ENABLE_CUDA)
    set(NNHAUL_BUILT_WITH_CUDA 1)
else()
    set(NNHAUL_BUILT_WITH_CUDA 0)
endif()
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/defs.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/include/nnhaul/defs.h"
    @ONLY
)
# The public headers are copied into the build tree for consumers. The
# SOURCE tree must win in the engine's own compile lines (the copy is
# configure-time and would otherwise mask edits until a reconfigure).
include_directories(BEFORE "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/nnhaul"
)
# The generated header must be visible to every in-tree consumer,
# including the wrapper tests that include nnhaul/nnhaul.hh through
# nntile's harness without linking the nnhaul target directly.
# Copy the public headers into the build tree so NNHAUL_ROOT may point at
# a build directory (not only at an install prefix).
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/include/nnhaul"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/include")
include_directories("${CMAKE_CURRENT_BINARY_DIR}/include")

if(NNHAUL_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    if(NNHAUL_ENABLE_CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Embedded in NNTile, the switches are the enclosing tree's: the test
# suites follow its BUILD_TESTING and the package is installed with it.
# Standalone, each is an option of this configure. Both are resolved
# above, together with the example planner.

find_package(Threads REQUIRED)
if(NNHAUL_ENABLE_CUDA)
    # The toolkit is the compiler's: with the language enabled, CMake's
    # FindCUDAToolkit reads none other. A thin toolkit has nvcc and no
    # cuBLAS, and the pip nvidia-* packages give theirs where their paths
    # are set, by the rule the NNTile tree reads where it enables the
    # language (cmake/NNTilePreferPipCuda.cmake): the image the jobs run
    # in keeps the CUDA libraries in the pip packages only. The rule is
    # read here too, once in a configure (embedded in the tree, the tree
    # has read it), and with the CMake it is written for, 3.24 and newer:
    # under an older one it finds wrong libraries. The kind needs cuBLAS,
    # and is said so here where none is found, not at the generate step.
    find_package(CUDAToolkit REQUIRED)
    if(NOT CMAKE_VERSION VERSION_LESS 3.24)
        include("${CMAKE_CURRENT_LIST_DIR}/../cmake/NNTilePreferPipCuda.cmake")
    endif()
    if(NOT TARGET CUDA::cublas)
        message(FATAL_ERROR
            "The CUDA device kind needs cuBLAS, and none was found: neither "
            "the toolkit's (CUDAToolkit) nor the pip nvidia-* packages' "
            "(NVIDIA_CUBLAS_LIBRARY_PATH, read with CMake 3.24 and newer). "
            "Give cuBLAS through one of them, pass -DNNHAUL_ENABLE_CUDA=OFF "
            "for a build without the kind, or, in a subproject, have the "
            "enclosing project give it OFF.")
    endif()
endif()

include(GNUInstallDirs)

# The chunk-graph executor (the plan format): the
# one engine of this tree. Sources are flat under src/ in dependency
# order — pools and the binding table, the inventory, the plan and its
# checker, the derivation, the timing pass, the host worker and the
# tracer, the executor, the planner, then the engine and the public API
# over them. All of it is vendor-free: it plans, checks and simulates
# on a machine with no CUDA toolkit. The one device kind
# (src/cuda_backend.cc) is an object target beside it, linked below
# when the kind is built.
# A static archive unless asked otherwise: the option
# NNHAUL_LIBRARY_TYPE (AUTO, STATIC or SHARED), resolved above. The NNTile
# tree gives SHARED, the plain variable it leaves here: one shared engine
# for every consumer. Any other enclosing project, like a configure of
# this directory alone, gets the option, AUTO being STATIC.
add_library(nnhaul ${NNHAUL_LIBRARY_TYPE}
    src/host_pool.cc
    src/sizing.cc
    src/binding_table.cc
    src/inventory.cc
    src/plan.cc
    src/plan_checker.cc
    src/dependency.cc
    src/timing.cc
    src/host_worker.cc
    src/plan_trace.cc
    src/plan_executor.cc
    src/lru_planner.cc
    src/planner_api.cc
    src/plugin_load.cc
    src/worker_api.cc
    src/engine.cc
    src/api.cc
    src/profile.cc
    src/simulate.cc
)
set_target_properties(nnhaul PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(NNHAUL_LIBRARY_TYPE STREQUAL "SHARED")
    target_compile_definitions(nnhaul PRIVATE NNHAUL_BUILT_SHARED=1)
    if(UNIX AND NOT APPLE)
        # Bind the engine's own references inside the DSO: a preloaded copy
        # of another nnhaul must not interpose on its internal symbols.
        target_link_options(nnhaul PRIVATE "-Wl,-Bsymbolic-functions")
    endif()
endif()
target_link_libraries(nnhaul PRIVATE ${CMAKE_DL_LIBS})

# The example planner is the SDK's executable specification: it links only
# nnhaul and includes only public headers. It is the same artifact a third
# party ships.
if(NNHAUL_BUILD_EXAMPLES)
    add_library(nnhaul_example_greedy_planner SHARED
        examples/planner/greedy_planner.cc)
    target_link_libraries(nnhaul_example_greedy_planner PRIVATE nnhaul)
    set_target_properties(nnhaul_example_greedy_planner PROPERTIES
        OUTPUT_NAME "greedy_planner"
        PREFIX "")
endif()
target_compile_features(nnhaul PUBLIC cxx_std_17)
add_library(nnhaul::nnhaul ALIAS nnhaul)
target_include_directories(
    nnhaul
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(
    nnhaul
    PUBLIC
        Threads::Threads
)
if(NNHAUL_ENABLE_CUDA)
    target_link_libraries(
        nnhaul
        PUBLIC
            CUDA::cudart
            CUDA::cublas
    )
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(
        nnhaul
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:CXX>:-Werror>
            $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>
    )
endif()

# The trace metadata block reports the runtime version; PRIVATE
# because only nnhaul's own sources read it.
target_compile_definitions(nnhaul PRIVATE NNHAUL_VERSION="${PROJECT_VERSION}")
# Whether the CUDA device kind is linked into this library: defined
# when it is. The worker registry then registers the kind at its first
# use, and execute mode without any registered kind is refused.
if(NNHAUL_ENABLE_CUDA)
    target_compile_definitions(nnhaul PRIVATE NNHAUL_CUDA_BACKEND=1)
endif()

if(NNHAUL_ENABLE_CUDA)
    # The CUDA device kind: one object target, the only part of the
    # library that includes a vendor header, its objects archived into
    # libnnhaul — the kind itself and its registration in the worker
    # registry. It builds with the library's own settings (the include
    # directories are the directory's).
    add_library(nnhaul_cuda_backend OBJECT
        src/cuda_backend.cc
        src/cuda_backend_reg.cc)
    set_target_properties(nnhaul_cuda_backend PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(nnhaul_cuda_backend PRIVATE
        NNHAUL_VERSION="${PROJECT_VERSION}" NNHAUL_CUDA_BACKEND=1)
    if(NNHAUL_LIBRARY_TYPE STREQUAL "SHARED")
        target_compile_definitions(nnhaul_cuda_backend PRIVATE
            NNHAUL_BUILT_SHARED=1)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(nnhaul_cuda_backend PRIVATE
            -Wall -Wextra -Werror -Wpedantic)
    endif()
    target_link_libraries(nnhaul_cuda_backend PRIVATE
        CUDA::cudart CUDA::cublas)
    # The kind's objects go into the library as sources, not through a
    # link on the object target: a link would put the object target into
    # nnhaul's link interface, and the standalone install and the
    # build-tree export of nnhaul would then name a target that is not
    # exported. The library links the CUDA libraries itself, above.
    target_sources(nnhaul PRIVATE $<TARGET_OBJECTS:nnhaul_cuda_backend>)
endif()

# ---- install / export ----

if(NNHAUL_INSTALL)

include(CMakePackageConfigHelpers)

set(NNHAUL_INSTALL_CMAKEDIR
    "${CMAKE_INSTALL_LIBDIR}/cmake/nnhaul"
    CACHE PATH "CMake package config location for nnhaul")

install(
    TARGETS nnhaul
    EXPORT nnhaulTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/nnhaul"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/include/nnhaul/defs.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/nnhaul"
)

install(
    EXPORT nnhaulTargets
    FILE nnhaulTargets.cmake
    NAMESPACE nnhaul::
    DESTINATION "${NNHAUL_INSTALL_CMAKEDIR}"
)

# The build tree is also usable as NNHAUL_ROOT: nnhaulConfig.cmake is
# generated here, so the targets file must be here too. Without it a
# consumer pointing NNHAUL_ROOT at this directory fails at include().
export(
    EXPORT nnhaulTargets
    FILE "${CMAKE_CURRENT_BINARY_DIR}/nnhaulTargets.cmake"
    NAMESPACE nnhaul::
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/nnhaulConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/nnhaulConfig.cmake"
    INSTALL_DESTINATION "${NNHAUL_INSTALL_CMAKEDIR}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/nnhaulConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/nnhaulConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/nnhaulConfigVersion.cmake"
    DESTINATION "${NNHAUL_INSTALL_CMAKEDIR}"
)

endif() # NNHAUL_INSTALL

# ---- tests ----

if(NNHAUL_BUILD_TESTS)
    if(NNHAUL_IS_TOP_LEVEL)
        enable_testing()
    endif()

    # nnhaul_test(<name> <source> [<tier>]): one executable and one
    # ctest entry. The optional third argument is the test's tier, kept
    # as the ctest label: tier0 needs the libraries and no runtime,
    # tier1 a runtime without hardware. `ctest -L "tier0|tier1"` is the
    # suite of a build without a CUDA device kind. A test without a
    # tier needs a CUDA device and belongs to a GPU runner.
    function(nnhaul_test name source)
        set(_nnhaul_test_target "nnhaul_${name}")
        add_executable(${_nnhaul_test_target} ${source})
        target_link_libraries(${_nnhaul_test_target} PRIVATE nnhaul)
        target_include_directories(
            ${_nnhaul_test_target}
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tests
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(
                ${_nnhaul_test_target}
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                    $<$<COMPILE_LANGUAGE:CXX>:-Werror>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-Wno-pedantic>
            )
        else()
            target_compile_options(
                ${_nnhaul_test_target}
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
            )
        endif()
        add_test(NAME ${_nnhaul_test_target} COMMAND ${_nnhaul_test_target})
        set_tests_properties(${_nnhaul_test_target} PROPERTIES
            TIMEOUT 60
            # Profiling is always on and persists; tests get their own
            # file so they never load or overwrite a developer's profile,
            # and an inherited simulation switch must not change them.
            ENVIRONMENT "NNHAUL_PROFILE_PATH=${CMAKE_CURRENT_BINARY_DIR}/${_nnhaul_test_target}.profile;NNHAUL_SIMULATE=0;NNHAUL_SIM_PEERS=all")
        if(ARGC GREATER 2)
            set_tests_properties(${_nnhaul_test_target} PROPERTIES
                LABELS "${ARGV2}")
        endif()
    endfunction()

    # The suites that need no CUDA device kind, built by every
    # configuration. The unit suites over the engine's own types:
    nnhaul_test(binding_table tests/test_binding_table.cc tier0)
    nnhaul_test(plan_checker tests/test_plan_checker.cc tier0)
    nnhaul_test(dependency tests/test_dependency.cc tier0)
    nnhaul_test(timing tests/test_timing.cc tier0)
    # The simulate-only runtime: its three device-gated cases are
    # compiled only with the CUDA kind.
    nnhaul_test(simulate tests/test_simulate.cc tier1)
    if(NNHAUL_ENABLE_CUDA)
        target_compile_definitions(nnhaul_simulate PRIVATE
            NNHAUL_CUDA_BACKEND=1)
    endif()
    # A planner plugin for its set_planner cases: the knob can load it,
    # and it plans nothing under a name of its own.
    add_library(nnhaul_test_empty_planner SHARED tests/empty_planner.cc)
    target_link_libraries(nnhaul_test_empty_planner PRIVATE nnhaul)
    set_target_properties(nnhaul_test_empty_planner PROPERTIES
        OUTPUT_NAME "empty_planner" PREFIX "")
    target_compile_definitions(nnhaul_simulate PRIVATE
        "NNHAUL_EMPTY_PLANNER=\"$<TARGET_FILE:nnhaul_test_empty_planner>\"")
    add_dependencies(nnhaul_simulate nnhaul_test_empty_planner)
    nnhaul_test(plan_trace tests/test_plan_trace.cc tier0)
    nnhaul_test(lru_planner tests/test_lru_planner.cc tier0)

    # Retained runtime units beside the engine: the worker resolution
    # and setters, the footprint key, the tracer's knob surface, the
    # environment parsers, and the cap's refusals at insert and at
    # acquire (the old subjects that died with the chunk-graph
    # engine — chunked A/B, the plan engine, the old pipeline, the
    # chunk manager, the C-counter memory trace — are deleted with
    # their sources). All but the parsers start a device runtime, so
    # only that one carries a tier.
    nnhaul_test(default_worker tests/test_default_worker.cc)
    nnhaul_test(footprint tests/test_footprint.cc)
    nnhaul_test(trace_knobs tests/test_trace_knobs.cc)
    nnhaul_test(env_robustness tests/test_env_robustness.cc tier0)
    # The two pure sizing rules (src/sizing.hh).
    nnhaul_test(sizing tests/test_sizing.cc tier0)
    nnhaul_test(cap_throw tests/test_cap_throw.cc)

    add_library(nnhaul_test_bad_planner SHARED tests/bad_planner.cc)
    target_link_libraries(nnhaul_test_bad_planner PRIVATE nnhaul)
    set_target_properties(nnhaul_test_bad_planner PROPERTIES
        OUTPUT_NAME "bad_planner" PREFIX "")
    nnhaul_test(planner_version tests/test_planner_version.cc tier0)
    target_link_libraries(nnhaul_planner_version PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(nnhaul_planner_version PRIVATE
        NNHAUL_BAD_PLANNER="$<TARGET_FILE:nnhaul_test_bad_planner>")
    add_dependencies(nnhaul_planner_version nnhaul_test_bad_planner)

    # The worker registry and the NNHAUL_WORKERS loader: the checks
    # over kinds the tests define themselves, and five refusal
    # modules — another API version, a missing entry point, a create
    # that returns no worker, a kind whose name() throws at the loader
    # or at the registry.
    nnhaul_test(worker_registry tests/test_worker_registry.cc tier0)
    nnhaul_test(worker_version tests/test_worker_version.cc tier0)
    function(nnhaul_bad_worker fault number)
        add_library(nnhaul_test_bad_worker_${fault} SHARED
            tests/bad_worker.cc)
        target_link_libraries(nnhaul_test_bad_worker_${fault} PRIVATE nnhaul)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(nnhaul_test_bad_worker_${fault} PRIVATE
                -Wall -Wextra -Werror -Wpedantic)
        endif()
        target_compile_definitions(nnhaul_test_bad_worker_${fault} PRIVATE
            NNHAUL_BAD_WORKER_FAULT=${number})
        set_target_properties(nnhaul_test_bad_worker_${fault} PROPERTIES
            OUTPUT_NAME "bad_worker_${fault}" PREFIX "")
        add_dependencies(nnhaul_worker_version nnhaul_test_bad_worker_${fault})
    endfunction()
    nnhaul_bad_worker(version 1)
    nnhaul_bad_worker(exports 2)
    nnhaul_bad_worker(null 3)
    nnhaul_bad_worker(name 4)
    nnhaul_bad_worker(name_twice 5)
    target_compile_definitions(nnhaul_worker_version PRIVATE
        NNHAUL_BAD_WORKER_VERSION="$<TARGET_FILE:nnhaul_test_bad_worker_version>"
        NNHAUL_BAD_WORKER_EXPORTS="$<TARGET_FILE:nnhaul_test_bad_worker_exports>"
        NNHAUL_BAD_WORKER_NULL="$<TARGET_FILE:nnhaul_test_bad_worker_null>"
        NNHAUL_BAD_WORKER_NAME="$<TARGET_FILE:nnhaul_test_bad_worker_name>"
        NNHAUL_BAD_WORKER_NAME_TWICE="$<TARGET_FILE:nnhaul_test_bad_worker_name_twice>"
        NNHAUL_NO_SUCH_WORKER="$<TARGET_FILE_DIR:nnhaul_test_bad_worker_null>/no_such_worker.so")

    # The null kind: a device kind without hardware (a host worker lane
    # per device node), the test double that proves a kind registers
    # and runs without the engine knowing it. One module serves two
    # tests: linked directly by the one that registers it in the
    # process, and loaded through NNHAUL_WORKERS by the other.
    add_library(nnhaul_test_null_worker SHARED tests/null_backend.cc)
    target_link_libraries(nnhaul_test_null_worker PRIVATE nnhaul)
    target_include_directories(nnhaul_test_null_worker PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set_target_properties(nnhaul_test_null_worker PROPERTIES
        OUTPUT_NAME "null_worker" PREFIX "")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(nnhaul_test_null_worker PRIVATE
            -Wall -Wextra -Werror -Wpedantic)
    endif()
    # Execute mode with no device anywhere. With the CUDA kind the same
    # binary adds the runtime of two kinds, one CUDA node beside one
    # null node, which needs the GPU runner.
    if(NNHAUL_ENABLE_CUDA)
        nnhaul_test(null_backend tests/test_null_backend.cc tier3)
        target_compile_definitions(nnhaul_null_backend PRIVATE
            NNHAUL_CUDA_BACKEND=1)
    else()
        nnhaul_test(null_backend tests/test_null_backend.cc tier1)
    endif()
    target_link_libraries(nnhaul_null_backend PRIVATE nnhaul_test_null_worker)
    add_dependencies(nnhaul_null_backend nnhaul_test_null_worker)
    # The same kind, loaded from the module by the knob.
    nnhaul_test(worker_plugin tests/test_worker_plugin.cc tier1)
    target_compile_definitions(nnhaul_worker_plugin PRIVATE
        NNHAUL_NULL_WORKER="$<TARGET_FILE:nnhaul_test_null_worker>"
        NNHAUL_NO_SUCH_WORKER="$<TARGET_FILE_DIR:nnhaul_test_null_worker>/no_such_worker.so")
    add_dependencies(nnhaul_worker_plugin nnhaul_test_null_worker)
    if(NNHAUL_LIBRARY_TYPE STREQUAL "STATIC")
        # The null kind uses the engine's own classes, so against the
        # static archive its module carries a second copy of the engine,
        # and the loader's identity check refuses it: the suite asserts
        # that refusal instead of loading the module.
        target_compile_definitions(nnhaul_worker_plugin PRIVATE
            NNHAUL_STATIC_HOST=1)
    endif()

    if(TARGET nnhaul_example_greedy_planner)
        nnhaul_test(planner_plugin tests/test_planner_plugin.cc)
        target_include_directories(nnhaul_planner_plugin PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(nnhaul_planner_plugin PRIVATE ${CMAKE_DL_LIBS})
        target_compile_definitions(nnhaul_planner_plugin PRIVATE
            NNHAUL_EXAMPLE_PLANNER="$<TARGET_FILE:nnhaul_example_greedy_planner>")
        add_dependencies(nnhaul_planner_plugin nnhaul_example_greedy_planner)
    endif()

    # The CUDA suites: each calls the CUDA kind — its pinned host
    # memory, its accessors, its lanes, or init() — so each exists only
    # when the kind is built.
    if(NNHAUL_ENABLE_CUDA)
        nnhaul_test(host_pool tests/test_host_pool.cc)
        # The arena cap precedence.
        nnhaul_test(gpu_cap tests/test_gpu_cap.cc)
        # The tracer's lane surface.
        nnhaul_test(trace_lanes tests/test_trace_lanes.cc)
        nnhaul_test(plan_executor tests/test_plan_executor.cu)

        # The multi-device integration suite: the six named
        # cases over the public API, the checker, and the executor,
        # skipping loudly where the host lacks the devices a case needs.
        nnhaul_test(multi_device tests/test_multi_device.cu)

        # The backend conformance suite: one case per backend rule over
        # real lanes, the canaries harness-planted and read back at
        # barriers. Case 4
        # (the static no-readback audit) reads the engine plane's sources
        # at test time, so the source tree rides in as a define.
        nnhaul_test(backend_conformance tests/test_backend_conformance.cu)
        target_compile_definitions(nnhaul_backend_conformance PRIVATE
            NNHAUL_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )

        # The engine's own suites: the smoke test (the end-to-end proof),
        # the depth-2 pipeline test (issue without join, the live-lane
        # late record, the loud third-batch abort), and the old runtime
        # tests whose pinned behaviors survive the new design
        # unmodified (test_cap_throw's census message strings carry the
        # new caller-defect wording).
        nnhaul_test(engine_smoke tests/test_engine_smoke.cc)
        # The same batch, planned by the shipped external planner through
        # NNHAUL_PLANNER: proves the engine accepts and executes a plugin's
        # plan end to end, not only the checker's verdict.
        if(TARGET nnhaul_example_greedy_planner)
            add_test(NAME nnhaul_engine_external_planner
                COMMAND $<TARGET_FILE:nnhaul_engine_smoke>)
            set_tests_properties(nnhaul_engine_external_planner PROPERTIES
                TIMEOUT 60
                ENVIRONMENT "NNHAUL_PLANNER=$<TARGET_FILE:nnhaul_example_greedy_planner>;NNHAUL_PROFILE_PATH=${CMAKE_CURRENT_BINARY_DIR}/nnhaul_engine_external_planner.profile;NNHAUL_SIMULATE=0")
        endif()
        nnhaul_test(pipeline_depth2 tests/test_pipeline_depth2.cc)
        nnhaul_test(cross_batch_survival tests/test_cross_batch_survival.cc)
        nnhaul_test(runtime_cycles tests/test_runtime_cycles.cc)
        nnhaul_test(sgemm tests/test_sgemm.cc)
        nnhaul_test(cpu_gpu_copy tests/test_cpu_gpu_copy.cc)
        nnhaul_test(queue_admission tests/test_queue_admission.cc)
        nnhaul_test(dtd_versions tests/test_dtd_versions.cc)
    endif()

    # Python-driven trace tests over the format-1 dump: the analyzer
    # tooling's acceptance suite over a hand-computed fixture, and the
    # end-to-end pipeline (the trace_lanes workload's dump, validated
    # and cross-checked against its test_hooks sidecar).
    find_program(NNHAUL_PYTHON3 python3)
    if(NNHAUL_PYTHON3)
        add_test(
            NAME trace_analyzer
            COMMAND ${NNHAUL_PYTHON3}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace_analyzer_test.py
        )
        set_tests_properties(trace_analyzer PROPERTIES TIMEOUT 60
            LABELS tier0
            ENVIRONMENT "NNHAUL_PROFILE_PATH=${CMAKE_CURRENT_BINARY_DIR}/trace_analyzer.profile;NNHAUL_SIMULATE=0")
        if(NNHAUL_ENABLE_CUDA)
            add_test(
                NAME trace_pipeline
                COMMAND ${NNHAUL_PYTHON3}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace_pipeline_test.py
                    $<TARGET_FILE:nnhaul_trace_lanes>
                    ${CMAKE_CURRENT_SOURCE_DIR}
            )
            set_tests_properties(trace_pipeline PROPERTIES TIMEOUT 120
                ENVIRONMENT "NNHAUL_PROFILE_PATH=${CMAKE_CURRENT_BINARY_DIR}/trace_pipeline.profile;NNHAUL_SIMULATE=0")
        endif()
    endif()

endif()
