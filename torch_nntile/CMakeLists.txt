# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/CMakeLists.txt
# libtorch_nntile (LibTorch PrivateUse1 + models).
# @version 2.0.0

if(NOT BUILD_LIBTORCH_NNTILE)
    return()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(NOT TARGET nntile AND NOT TARGET nntile::nntile)
    find_package(nntile REQUIRED CONFIG)
endif()

if(NOT Torch_FOUND)
    find_package(Torch REQUIRED)
    message(STATUS "LibTorch found: ${TORCH_INSTALL_PREFIX}")
endif()

set(TORCH_NNTILE_CSRC_COMMON
    csrc/nntile_allocator.cpp
    csrc/nntile_tensor_gc.cpp
    csrc/nntile_tensor_meta.cpp
    csrc/nntile_kernels.cpp
    csrc/nntile_guard.cpp
    csrc/nntile_generator.cpp
    csrc/nntile_hooks.cpp
    csrc/nntile_context.cpp
    csrc/nntile_graph_recorder.cpp
    csrc/nntile_gemm_layout.cpp
    csrc/nntile_add.cpp
    csrc/nntile_narrow.cpp
    csrc/nntile_norm.cpp
)

set(TORCH_NNTILE_CSRC_CLASSIC
    csrc/nntile_executor.cpp
    csrc/nntile_gemm.cpp
    csrc/nntile_add_fiber.cpp
    csrc/nntile_sum_slice.cpp
    csrc/nntile_mm_backward.cpp
    csrc/nntile_cross_entropy.cpp
    csrc/nntile_sgd_step.cpp
    csrc/nntile_adam_step.cpp
    csrc/nntile_rms_norm.cpp
    csrc/nntile_sdpa.cpp
    csrc/nntile_rope.cpp
    csrc/nntile_mse_loss.cpp
    csrc/nntile_nn_classic.cpp
    csrc/nntile_repeat.cpp
    csrc/nntile_transpose.cpp
    csrc/models/deep_relu.cpp
    csrc/models/gpt2.cpp
    csrc/models/gpt_neo.cpp
    csrc/models/gpt_neox.cpp
    csrc/models/llama.cpp
    csrc/models/bert.cpp
    csrc/models/roberta.cpp
    csrc/models/t5.cpp
    csrc/models/mlp_mixer.cpp
)

set(TORCH_NNTILE_CSRC ${TORCH_NNTILE_CSRC_COMMON}
    ${TORCH_NNTILE_CSRC_CLASSIC}
    csrc/nntile_broadcast.cpp)
message(STATUS "libtorch_nntile: classic nntile kernels")
add_library(torch_nntile SHARED ${TORCH_NNTILE_CSRC})
add_library(torch_nntile::torch_nntile ALIAS torch_nntile)
set_target_properties(torch_nntile PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR})

target_include_directories(torch_nntile
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/csrc>"
)
if(TARGET nntile)
    target_link_libraries(torch_nntile PUBLIC
        "$<BUILD_INTERFACE:nntile>"
        "$<INSTALL_INTERFACE:nntile::nntile>"
    )
else()
    target_link_libraries(torch_nntile PUBLIC nntile::nntile)
endif()
target_link_libraries(torch_nntile PUBLIC ${TORCH_LIBRARIES})
set_property(TARGET torch_nntile PROPERTY CXX_STANDARD 17)

# The torch products need a libnntile with the CUDA device kind until
# the simulation wheel exists: every Python entry point starts a real
# runtime. Against the in-tree library the tree's own switch decides;
# against an installed prefix its package config reports the choice.
if(TARGET nntile)
    if(NOT NNTILE_ENABLE_CUDA)
        message(FATAL_ERROR
            "The torch products need a libnntile with the CUDA device "
            "kind, but NNTILE_ENABLE_CUDA is OFF. Build without them "
            "(-DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF, or "
            "the core preset), or build with NNTILE_ENABLE_CUDA=ON.")
    endif()
elseif(DEFINED NNTILE_BUILT_WITH_CUDA AND NOT NNTILE_BUILT_WITH_CUDA)
    message(FATAL_ERROR
        "libtorch_nntile links a libnntile built without the CUDA "
        "device kind; the torch products need it")
endif()
set(TORCH_NNTILE_BUILT_WITH_CUDA ON)
message(STATUS "libtorch_nntile CUDA: ${TORCH_NNTILE_BUILT_WITH_CUDA}")

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/TorchNntileWheel.cmake")

set(_torch_nntile_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/torch_nntile")

install(
    TARGETS torch_nntile
    EXPORT torch_nntileTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/torch_nntile/"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/torch_nntile
    FILES_MATCHING PATTERN "*.hh" PATTERN "*.h"
)

install(
    EXPORT torch_nntileTargets
    FILE torch_nntileTargets.cmake
    NAMESPACE torch_nntile::
    DESTINATION ${_torch_nntile_cmake_dir}
)

configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/torch_nntileConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/torch_nntileConfig.cmake"
    INSTALL_DESTINATION ${_torch_nntile_cmake_dir}
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/torch_nntileConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/torch_nntileConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/torch_nntileConfigVersion.cmake"
    DESTINATION ${_torch_nntile_cmake_dir}
)
