cmake_minimum_required(VERSION 3.21)

# Force English output to avoid encoding issues
if(WIN32)
    set(ENV{LANG} "en_US.UTF-8")
    set(ENV{LC_ALL} "en_US.UTF-8")
endif()

project(momoku VERSION 0.0.1 LANGUAGES CXX)

include(CTest)

# Generate compile_commands.json for IDE IntelliSense
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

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

if (MSVC)
    target_compile_options(momoku_core PRIVATE /permissive- /Zc:__cplusplus)
endif()

# Core uses Windows APIs (VirtualAlloc, etc.)
if (WIN32)
    target_link_libraries(momoku_core PUBLIC
        kernel32
    )
endif()

# ---- UCI-like Gomoku protocol engine ----
add_executable(momoku
    src/interface/uci/uci.cpp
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

# Release is the artifact consumed by the independent desktop UI.  Keep it at
# the engine repository root so users do not need to know a generator-specific
# build-directory layout.
set_target_properties(momoku PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_NAME_RELEASE "momok_${PROJECT_VERSION}_alpha_release"
)
