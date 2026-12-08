# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file cmake/NNTilePreferPipCuda.cmake
# Prefer pip nvidia-*-cu12 libraries over system CUDA toolkit copies.
#
# Call after find_package(CUDAToolkit). When NVIDIA_* paths are set
# (typically by torch_nntile/tools/setup_torch_cuda_env.sh), point CUDA::cublas
# / CUDA::cublasLt / optionally CUDA::cudart at those trees so libnntile does
# not link a second copy under /usr/local/cuda/lib64.
#
# The four NVIDIA_* paths and NNTILE_CUDA_FROM_PIP are build options of the
# tree (cmake/NNTileOptions.cmake), and only where the CUDA device kind is
# built, as this file is included there: by the NNTile tree where it
# enables the language, and by the engine's directory (nnhaul/CMakeLists.txt)
# where the tree has not. Once in a configure. With the CMake the tree
# needs, 3.24 and newer: under 3.18 and 3.20 the searches answer wrong
# (find_library's NO_CACHE is not known there, and one search's answer
# serves the next), and 3.21 to 3.23 were not tried.
#
# A path at AUTO is the
# environment variable of its name where it is set, as setup_torch_cuda_env.sh
# sets them, else nothing; a value given is the path used, and it wins over
# the environment. What NNTILE_CUDA_FROM_PIP needs is cuBLAS under
# NVIDIA_CUBLAS_LIBRARY_PATH: at AUTO the option is ON where the path holds
# one and OFF otherwise (its line says so, and the toolkit's cuBLAS is
# linked); given ON without it, the configure stops. NNTILE_CUDA_FROM_PIP
# set in the environment to a spelling a switch takes for true (1, ON,
# YES, TRUE, Y, in any case; cmake/NNTileOptions.cmake,
# _nntile_value_kind) is an ask, and stops the configure where the paths
# do not answer it; any other value there is no ask. The environment's
# values are written into no option's cache entry: the entries stay AUTO.
# @version 2.0.0

include_guard(GLOBAL)

include("${CMAKE_CURRENT_LIST_DIR}/NNTileOptions.cmake")

nntile_option_from_environment(NVIDIA_CUBLAS_LIBRARY_PATH
    "The pip nvidia-cublas-cu12 package's library directory (or the package's root), for NNTILE_CUDA_FROM_PIP")
nntile_option_from_environment(NVIDIA_CUBLAS_INCLUDE_PATH
    "The pip nvidia-cublas-cu12 package's include directory, for NNTILE_CUDA_FROM_PIP")
nntile_option_from_environment(NVIDIA_CUDA_RUNTIME_LIBRARY_PATH
    "The pip nvidia-cuda-runtime-cu12 package's library directory (or the package's root), for NNTILE_CUDA_FROM_PIP")
nntile_option_from_environment(NVIDIA_CUDA_RUNTIME_INCLUDE_PATH
    "The pip nvidia-cuda-runtime-cu12 package's include directory, for NNTILE_CUDA_FROM_PIP")
nntile_resolve_options()

# _nntile_pip_find(<out> <dir> <name>...): the first of the libraries named
#   under the directory, itself or its lib or lib64, or empty. Nothing
#   outside the directory is looked at, so the toolkit's copy is never taken
#   for the pip one. Not cached: the option is resolved on what is there at
#   this configure.
function(_nntile_pip_find out dir first)
    # The variable is left alone before the search: one set already, even
    # to nothing, ends a search that is not cached.
    if(dir)
        find_library(_found NAMES ${first} ${ARGN} HINTS "${dir}"
            NO_DEFAULT_PATH NO_CACHE)
        if(NOT _found)
            find_library(_found NAMES ${first} ${ARGN} PATHS "${dir}"
                PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH NO_CACHE)
        endif()
    endif()
    set(${out} "${_found}" PARENT_SCOPE)
endfunction()

_nntile_pip_find(_nntile_pip_cublas "${NVIDIA_CUBLAS_LIBRARY_PATH}"
    cublas libcublas.so.12)
_nntile_pip_find(_nntile_pip_cublasLt "${NVIDIA_CUBLAS_LIBRARY_PATH}"
    cublasLt libcublasLt.so.12)
_nntile_pip_find(_nntile_pip_cudart "${NVIDIA_CUDA_RUNTIME_LIBRARY_PATH}"
    cudart cudart_static libcudart.so.12)

# The environment's ask: the switch's own spellings of true.
set(_nntile_env_from_pip OFF)
_nntile_value_kind("$ENV{NNTILE_CUDA_FROM_PIP}" _nntile_env_from_pip_kind)
if(_nntile_env_from_pip_kind STREQUAL "ON")
    set(_nntile_env_from_pip ON)
endif()
set(_nntile_pip_need "libcublas.so.12 under NVIDIA_CUBLAS_LIBRARY_PATH, which at AUTO is the environment's where it is set (torch_nntile/tools/setup_torch_cuda_env.sh sets it)")
nntile_option(NNTILE_CUDA_FROM_PIP
    "Link cuBLAS, and cudart where its path is given, from the pip nvidia-* packages instead of the toolkit's copies"
    HINT "Source torch_nntile/tools/setup_torch_cuda_env.sh, or pass -DNNTILE_CUDA_FROM_PIP=OFF."
    REQUIRES _nntile_pip_cublas "${_nntile_pip_need}")
nntile_resolve_options()
nntile_option_given(NNTILE_CUDA_FROM_PIP _nntile_pip_given)
if(NOT NNTILE_CUDA_FROM_PIP)
    # The remedy names who gives the option's value it would change
    # (nntile_give).
    if(_nntile_pip_given STREQUAL "AUTO" AND _nntile_env_from_pip)
        nntile_give(NNTILE_CUDA_FROM_PIP OFF _give_off)
        message(FATAL_ERROR
            "NNTILE_CUDA_FROM_PIP=$ENV{NNTILE_CUDA_FROM_PIP} is in the "
            "environment and cannot be "
            "honoured: NNTILE_CUDA_FROM_PIP needs ${_nntile_pip_need}. "
            "Source torch_nntile/tools/setup_torch_cuda_env.sh, or "
            "${_give_off}.")
    endif()
    return()
endif()

# nntile_pip_cuda_import(<cmake_name> <library> <include dir> <path>): the
#   target CUDA::<cmake_name> at the library. No path given, nothing is
#   looked for. A library not under its path is no need of the option: a
#   warning names it, and the toolkit's copy is linked where there is one.
function(nntile_pip_cuda_import name library include_dir path)
    if(NOT path)
        return()
    endif()
    if(NOT library)
        message(WARNING
            "pip CUDA lib '${name}' not found under ${path}: the toolkit's "
            "copy is linked where there is one")
        return()
    endif()
    if(NOT TARGET CUDA::${name})
        add_library(CUDA::${name} SHARED IMPORTED)
    endif()
    set_property(TARGET CUDA::${name} PROPERTY
        IMPORTED_LOCATION "${library}")
    if(include_dir)
        set_property(TARGET CUDA::${name} APPEND PROPERTY
            INTERFACE_INCLUDE_DIRECTORIES "${include_dir}")
    endif()
    message(STATUS
        "CUDA::${name} -> ${library} (pip nvidia)")
endfunction()

nntile_pip_cuda_import(cublasLt "${_nntile_pip_cublasLt}"
    "${NVIDIA_CUBLAS_INCLUDE_PATH}" "${NVIDIA_CUBLAS_LIBRARY_PATH}")
nntile_pip_cuda_import(cublas "${_nntile_pip_cublas}"
    "${NVIDIA_CUBLAS_INCLUDE_PATH}" "${NVIDIA_CUBLAS_LIBRARY_PATH}")
if(TARGET CUDA::cublas AND TARGET CUDA::cublasLt)
    set_property(TARGET CUDA::cublas APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES CUDA::cublasLt)
endif()
nntile_pip_cuda_import(cudart "${_nntile_pip_cudart}"
    "${NVIDIA_CUDA_RUNTIME_INCLUDE_PATH}" "${NVIDIA_CUDA_RUNTIME_LIBRARY_PATH}")
