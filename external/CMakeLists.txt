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
else()
    message(STATUS "nlohmann_json not found; FetchContent v3.11.3")
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()
