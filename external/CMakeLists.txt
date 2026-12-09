# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file external/CMakeLists.txt
# External header libraries to be used
#
# @version 1.1.0

include(FetchContent)

if(BUILD_TESTING)
    include(NntileCatch2)
endif()

find_package(nlohmann_json 3.11 CONFIG QUIET GLOBAL)
if(nlohmann_json_FOUND)
    message(STATUS "Using installed nlohmann_json ${nlohmann_json_VERSION}")
    # The switch below is the fetched copy's, and is not declared here: a
    # value given for it is neither used nor refused, and is said so (an
    # older tree forced ON into every build directory).
    get_property(_json_install CACHE JSON_Install PROPERTY VALUE SET)
    if(_json_install)
        get_property(_json_install CACHE JSON_Install PROPERTY VALUE)
        string(TOUPPER "${_json_install}" _json_upper)
        if(NOT _json_upper STREQUAL "AUTO")
            message(STATUS "NNTile option JSON_Install is given as "
                "'${_json_install}' and is not read: nlohmann_json is "
                "installed, and none is fetched to install")
        endif()
    endif()
else()
    # The fetched copy is installed with NNTile: the installed nntile
    # package does find_dependency(nlohmann_json). The library's own
    # switch is an option of the tree here, and OFF cannot be honoured.
    nntile_option(JSON_Install "Install the fetched nlohmann_json with NNTile"
        HINT "Leave JSON_Install alone, or install nlohmann_json yourself.")
    nntile_resolve_options()
    if(NOT JSON_Install)
        message(FATAL_ERROR
            "NNTile option JSON_Install=OFF cannot be honoured while "
            "nlohmann_json is fetched for this build: the installed nntile "
            "package does find_dependency(nlohmann_json), which would find "
            "nothing. Leave JSON_Install alone, or install nlohmann_json "
            "yourself.")
    endif()
    message(STATUS "nlohmann_json not found; FetchContent v3.11.3")
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()
