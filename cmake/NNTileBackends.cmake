# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNTile 2.0 backend: NNHaul only. libnnhaul is one runtime whose device
# kinds sit behind one provider interface (CUDA is the only kind today);
# every codelet is chunk-addressable.
# The CUDA device kind follows NNTILE_ENABLE_CUDA: OFF builds the
# vendor-free runtime (plan, check, simulate) and links no CUDA library.
#
# Exports the `nnhaul` link target (in-tree subproject or NNHAUL_ROOT).

# The architecture list is an option resolved before the CUDA language is
# enabled (cmake/NNTileOptions.cmake), so the subproject never has one
# detected per build.

# @version 2.0.0

# Where the engine comes from is an option (cmake/NNTileOptions.cmake),
# resolved in the option configure, first of the options: a build directory
# or an install prefix of nnhaul, or empty for the in-tree nnhaul/.

if(NNHAUL_ROOT STREQUAL "")
    if(NOT EXISTS "${PROJECT_SOURCE_DIR}/nnhaul/CMakeLists.txt")
        message(FATAL_ERROR
            "Neither the in-tree nnhaul/ directory nor NNHAUL_ROOT is available.")
    endif()
    # A parent that installs nntile must install the nnhaul headers its
    # public headers include: the installed package does
    # find_dependency(nnhaul), so an nnhaul that is not installed with it
    # would break every consumer. The value is read as the option rule
    # reads one, given on the command line or by the enclosing project
    # (cmake/NNTileOptions.cmake, nntile_value_given). AUTO is the default
    # of the switch, which is ON here. The remedy names who gives the
    # value: one the enclosing project gave, no -D on the command line
    # changes, the enclosing project's being read first.
    nntile_value_given(NNHAUL_INSTALL _engine_install _engine_install_how)
    if(NOT _engine_install_how STREQUAL "")
        if(_engine_install_how STREQUAL "cache")
            set(_engine_install_where "")
            string(CONCAT _engine_install_remedy
                "Leave NNHAUL_INSTALL alone, or pass -DNNHAUL_INSTALL=ON "
                "or -DNNHAUL_INSTALL=AUTO.")
        else()
            set(_engine_install_where " (given by the enclosing project)")
            string(CONCAT _engine_install_remedy
                "Leave NNHAUL_INSTALL alone, or have the enclosing project "
                "give NNHAUL_INSTALL=ON or NNHAUL_INSTALL=AUTO.")
        endif()
        _nntile_value_kind("${_engine_install}" _engine_install_kind)
        if(NOT _engine_install_kind STREQUAL "ON"
                AND NOT _engine_install_kind STREQUAL "AUTO")
            message(FATAL_ERROR
                "NNHAUL_INSTALL=${_engine_install} cannot be honoured in "
                "the NNTile tree${_engine_install_where}: the installed "
                "nntile package does find_dependency(nnhaul), and an nnhaul "
                "that is not installed with it breaks every consumer. "
                "${_engine_install_remedy}")
        endif()
    endif()
    # Embedded builds share ONE engine: libnntile links a shared
    # libnnhaul, so a consumer that also links nnhaul::nnhaul gets the
    # same DSO. Standalone nnhaul stays static. Whatever is given but
    # AUTO and SHARED is refused with the same words: the value is named
    # in the refusal, be it STATIC, empty or misspelled.
    if(NOT TARGET nnhaul::nnhaul)
        nntile_value_given(NNHAUL_LIBRARY_TYPE _library_type _library_type_how)
        if(NOT _library_type_how STREQUAL ""
                AND NOT _library_type MATCHES "^(AUTO|SHARED)$")
            if(_library_type_how STREQUAL "cache")
                set(_library_type_where "")
                string(CONCAT _library_type_remedy
                    "Leave it at AUTO, or pass -DNNHAUL_LIBRARY_TYPE=SHARED.")
            else()
                set(_library_type_where " (given by the enclosing project)")
                string(CONCAT _library_type_remedy
                    "Leave it at AUTO, or have the enclosing project give "
                    "NNHAUL_LIBRARY_TYPE=SHARED.")
            endif()
            message(FATAL_ERROR
                "NNHAUL_LIBRARY_TYPE=${_library_type} cannot be "
                "honoured in the NNTile tree${_library_type_where}: the "
                "embedded nntile builds its engine shared, one libnnhaul "
                "that it and its consumers link (a static copy would give "
                "them a second engine), and builds no other. "
                "${_library_type_remedy}")
        endif()
        set(NNHAUL_LIBRARY_TYPE SHARED)
    endif()
    nntile_set_option(NNHAUL_INSTALL ON)
    if(TARGET nnhaul::nnhaul)
        get_target_property(_nnhaul_existing_type nnhaul::nnhaul TYPE)
        if(_nnhaul_existing_type STREQUAL "STATIC_LIBRARY")
            message(FATAL_ERROR
                "NNTile needs a shared nnhaul::nnhaul; the one in scope "
                "is a static archive, which would give consumers a second "
                "engine.")
        endif()
        if(NOT TARGET nnhaul)
            add_library(nnhaul ALIAS nnhaul::nnhaul)
        endif()
        if(BUILD_LIBNNTILE)
            message(STATUS
                "nnhaul: using the nnhaul::nnhaul target from the enclosing project")
        else()
            # An installed libnntile is linked: its package config imported
            # the engine it was built with.
            message(STATUS
                "nnhaul: using the nnhaul::nnhaul target of the installed libnntile")
        endif()
    else()
        # NNHaul is the only backend: it is always built. Its own test and
        # example switches are not cache switches of this tree: the tree
        # gives them their values before it adds the subdirectory (they
        # follow BUILD_TESTING and NNTILE_ENABLE_CUDA), so the configure
        # surface has no way to look like a backend choice. A cache entry
        # of one of these names is not read, and the configure warns where
        # it says otherwise. An older NNTile forced its own values into the
        # cache as INTERNAL entries; those go.
        foreach(_switch IN ITEMS NNHAUL_BUILD_TESTS NNHAUL_BUILD_EXAMPLES NNHAUL_ENABLE_CUDA)
            get_property(_left CACHE ${_switch} PROPERTY TYPE)
            if(_left STREQUAL "INTERNAL")
                unset(${_switch} CACHE)
            endif()
        endforeach()
        nntile_set_option(NNHAUL_BUILD_TESTS "${BUILD_TESTING}")
        nntile_set_option(NNHAUL_BUILD_EXAMPLES OFF)
        nntile_set_option(NNHAUL_ENABLE_CUDA "${NNTILE_ENABLE_CUDA}")
        add_subdirectory("${PROJECT_SOURCE_DIR}/nnhaul")
        message(STATUS "nnhaul: using the in-tree subproject")
    endif()
else()
    unset(NNHAUL_INCLUDE_DIR CACHE)
    unset(NNHAUL_LIBRARY CACHE)
    find_path(NNHAUL_INCLUDE_DIR nnhaul/nnhaul.hh
        HINTS "${NNHAUL_ROOT}/include" "${NNHAUL_ROOT}/../include"
              "${NNHAUL_ROOT}/nnhaul/include"
              "${NNHAUL_ROOT}/nnhaul/../include")
    find_library(NNHAUL_LIBRARY nnhaul
        HINTS "${NNHAUL_ROOT}" "${NNHAUL_ROOT}/lib"
              "${NNHAUL_ROOT}/nnhaul")
    if(NOT NNHAUL_INCLUDE_DIR OR NOT NNHAUL_LIBRARY)
        message(FATAL_ERROR
            "libnnhaul was not found under NNHAUL_ROOT=${NNHAUL_ROOT}.")
    endif()
    if(NNHAUL_LIBRARY MATCHES "\\.a$")
        message(FATAL_ERROR
            "NNHAUL_ROOT=${NNHAUL_ROOT} holds a static libnnhaul. The "
            "embedded nntile links a shared libnnhaul so consumers get one "
            "engine; point NNHAUL_ROOT at a shared build/install, or drop "
            "NNHAUL_ROOT to use the in-tree shared nnhaul.")
    endif()
    if(NNTILE_ENABLE_CUDA)
        find_package(CUDAToolkit REQUIRED)
    endif()
    get_filename_component(_nnhaul_libdir "${NNHAUL_LIBRARY}" DIRECTORY)
    list(APPEND CMAKE_INSTALL_RPATH "${_nnhaul_libdir}")
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_RPATH}")
    add_library(nnhaul UNKNOWN IMPORTED)
    set_target_properties(nnhaul PROPERTIES
        IMPORTED_LOCATION "${NNHAUL_LIBRARY}")
    target_include_directories(nnhaul INTERFACE
        "${NNHAUL_INCLUDE_DIR}")
    if(NNTILE_ENABLE_CUDA)
        target_include_directories(nnhaul INTERFACE
            ${CUDAToolkit_INCLUDE_DIRS})
    endif()
    # defs.h carries the configured chunk class; linking a libnnhaul built
    # with a different one would dispatch with mismatched chunk arithmetic.
    set(_nnhaul_defs_include)
    if(EXISTS "${NNHAUL_ROOT}/include/nnhaul/defs.h")
        set(_nnhaul_defs_include "${NNHAUL_ROOT}/include")
    elseif(EXISTS "${NNHAUL_ROOT}/nnhaul/include/nnhaul/defs.h")
        set(_nnhaul_defs_include "${NNHAUL_ROOT}/nnhaul/include")
    elseif(EXISTS "${NNHAUL_ROOT}/../include/nnhaul/defs.h")
        set(_nnhaul_defs_include "${NNHAUL_ROOT}/../include")
    else()
        message(FATAL_ERROR
            "NNHAUL_ROOT=${NNHAUL_ROOT} has no include/nnhaul/defs.h. "
            "Point it at a nnhaul build directory or install prefix; the "
            "generated defs.h carries the chunk class and must match.")
    endif()
    target_include_directories(nnhaul INTERFACE
        "${_nnhaul_defs_include}")
    # The library's device kind must fit the tree's switch. defs.h says
    # which kind a libnnhaul was built with (one older than that line was
    # built with the CUDA kind, as every build then was). This tree's CUDA
    # kernels are useless over a library that has no CUDA kind: the build
    # would succeed, and the first executing init() would refuse. A tree
    # without the kernels over a library that has the kind plans and
    # simulates, and runs no CUDA body: said, not refused.
    file(STRINGS "${_nnhaul_defs_include}/nnhaul/defs.h" _nnhaul_kind_line
        REGEX "^#define NNHAUL_BUILT_WITH_CUDA [01]")
    if(_nnhaul_kind_line)
        if(_nnhaul_kind_line MATCHES " 1$")
            set(_nnhaul_cuda_kind ON)
        else()
            set(_nnhaul_cuda_kind OFF)
        endif()
        if(NNTILE_ENABLE_CUDA AND NOT _nnhaul_cuda_kind)
            message(FATAL_ERROR
                "NNHAUL_ROOT=${NNHAUL_ROOT} holds a libnnhaul built "
                "without the CUDA device kind, but NNTILE_ENABLE_CUDA is "
                "ON: an executing runtime would find no CUDA kind. Build "
                "the two with the same switch, or drop NNHAUL_ROOT to use "
                "the in-tree nnhaul.")
        elseif(NOT NNTILE_ENABLE_CUDA AND _nnhaul_cuda_kind)
            message(STATUS
                "nnhaul: the external libnnhaul has the CUDA device kind, "
                "which this build (NNTILE_ENABLE_CUDA=OFF) does not use")
        endif()
    endif()
    if(NNTILE_ENABLE_CUDA)
        target_link_libraries(nnhaul INTERFACE
            CUDA::cudart
            CUDA::cublas)
    endif()
endif()
