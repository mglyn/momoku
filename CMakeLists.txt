cmake_minimum_required(VERSION 3.21)

# Force English output to avoid encoding issues
if(WIN32)
    set(ENV{LANG} "en_US.UTF-8")
    set(ENV{LC_ALL} "en_US.UTF-8")
endif()

project(momoku LANGUAGES CXX)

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
