cmake_minimum_required(VERSION 3.21)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" MOMOKU_VERSION)
string(STRIP "${MOMOKU_VERSION}" MOMOKU_VERSION)
if(NOT MOMOKU_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "VERSION must use MAJOR.MINOR.PATCH format, got '${MOMOKU_VERSION}'")
endif()

# Force English output to avoid encoding issues
if(WIN32)
    set(ENV{LANG} "en_US.UTF-8")
    set(ENV{LC_ALL} "en_US.UTF-8")
endif()

project(momoku VERSION "${MOMOKU_VERSION}" LANGUAGES CXX)

include(CTest)
include(CheckIPOSupported)

# Generate compile_commands.json for IDE IntelliSense
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The normal release is portable x64. Local benchmarks may opt into the host
# ISA and/or interprocedural optimization through dedicated CMake presets; do
# not make an executable that happens to run on the developer's CPU the
# default distributable artifact.
option(MOMOKU_ENABLE_NATIVE "Optimize generated code for the build machine" OFF)
option(MOMOKU_ENABLE_IPO "Enable interprocedural optimization for Release" OFF)
set(MOMOKU_BUILD_LABEL "portable" CACHE STRING "Short label embedded in benchmark output")

if(MOMOKU_ENABLE_IPO)
    check_ipo_supported(RESULT MOMOKU_IPO_SUPPORTED OUTPUT MOMOKU_IPO_ERROR LANGUAGES CXX)
    if(NOT MOMOKU_IPO_SUPPORTED)
        message(FATAL_ERROR "MOMOKU_ENABLE_IPO was requested but is unsupported: ${MOMOKU_IPO_ERROR}")
    endif()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

# ---- Core engine library ----
add_library(momoku_core STATIC)

target_sources(momoku_core PRIVATE
    src/engine.cpp
    src/eval.cpp
    src/misc.cpp
    src/move.cpp
    src/position.cpp
    src/search.cpp
    src/threads.cpp
    src/time_management.cpp
    src/tt.cpp
)

target_include_directories(momoku_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(momoku_core PRIVATE
    NOMINMAX
)
target_compile_definitions(momoku_core PUBLIC
    "MOMOKU_BUILD_LABEL=\"${MOMOKU_BUILD_LABEL}\""
)

if(MSVC)
    target_compile_options(momoku_core PRIVATE /permissive- /Zc:__cplusplus)
endif()

if(MOMOKU_ENABLE_NATIVE)
    if(MSVC)
        # Zen 5 supports AVX2. Keep this opt-in: /arch:AVX2 is not safe for a
        # portable release binary.
        target_compile_options(momoku_core PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(momoku_core PRIVATE -march=native)
    else()
        message(WARNING "MOMOKU_ENABLE_NATIVE is not implemented for ${CMAKE_CXX_COMPILER_ID}")
    endif()
endif()

# Core uses Windows APIs (VirtualAlloc, etc.)
if (WIN32)
    target_link_libraries(momoku_core PUBLIC
        kernel32
    )
endif()

# ---- UCI-like Gomoku protocol engine ----
add_executable(momoku
    src/uci.cpp
)
target_link_libraries(momoku PRIVATE momoku_core)

if(BUILD_TESTING)
    add_executable(momoku_position_tests
        tests/position_tests.cpp
    )
    target_link_libraries(momoku_position_tests PRIVATE momoku_core)
    target_compile_definitions(momoku_position_tests PRIVATE MOMOKU_TESTING)
    add_test(NAME momoku.position COMMAND momoku_position_tests)

    add_executable(momoku_search_tests
        tests/search_tests.cpp
    )
    target_link_libraries(momoku_search_tests PRIVATE momoku_core)
    add_test(NAME momoku.search COMMAND momoku_search_tests)
endif()

option(MOMOKU_BUILD_BENCH "Build the local performance benchmark" OFF)
if(MOMOKU_BUILD_BENCH)
    add_executable(momoku_bench
        bench/bench.cpp
    )
    target_link_libraries(momoku_bench PRIVATE momoku_core)
endif()

# Keep distributable engine artifacts outside generator-specific CMake trees.
set(MOMOKU_ARTIFACT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build")
set_target_properties(momoku PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${MOMOKU_ARTIFACT_DIRECTORY}/release"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${MOMOKU_ARTIFACT_DIRECTORY}/debug"
    OUTPUT_NAME_RELEASE "momok_${PROJECT_VERSION}_alpha_release"
    OUTPUT_NAME_DEBUG "momok_${PROJECT_VERSION}_alpha_debug"
)
