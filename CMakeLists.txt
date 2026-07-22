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
add_library(momoku_engine STATIC)

target_sources(momoku_engine PRIVATE
    src/engine.cpp
    src/eval.cpp
    src/misc.cpp
    src/move.cpp
    src/position.cpp
    src/search.cpp
    src/threads.cpp
    src/time.cpp
    src/tt.cpp
)

target_compile_definitions(momoku_engine PRIVATE
    NOMINMAX
)

if (MSVC)
    target_compile_options(momoku_engine PRIVATE /permissive- /Zc:__cplusplus)
endif()

# Core uses Windows APIs (VirtualAlloc, etc.)
if (WIN32)
    target_link_libraries(momoku_engine PUBLIC
        kernel32
        user32
    )
endif()

# ---- pisqpipe (no EasyX dependency) ----
add_executable(momoku_pisqpipe
    src/interface/pisqpipe/pisqpipe.cpp
    src/interface/pisqpipe/example.cpp
    src/interface/pisqpipe/main.cpp
)

target_link_libraries(momoku_pisqpipe PRIVATE momoku_engine)

# ---- GUI app target (EasyX + GDI+) ----
if (WIN32)
    # EasyX typically provides graphics.h + a library (name varies by install)
    find_path(EASYX_INCLUDE_DIR
        NAMES graphics.h
        HINTS ENV EASYX_INCLUDE_DIR
        PATH_SUFFIXES Include include
    )

    find_library(EASYX_LIBRARY
        NAMES EasyXa EasyXw easyx graphics
        HINTS ENV EASYX_LIBRARY_DIR
        "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/VS/lib/x64/"
        "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/VS/lib/x86/"
        PATH_SUFFIXES Lib lib
    )

    if (NOT EASYX_INCLUDE_DIR OR NOT EASYX_LIBRARY)
        message(FATAL_ERROR
            "EasyX was not found.\n"
            "Set EASYX_INCLUDE_DIR and EASYX_LIBRARY_DIR env vars, or pass -DEASYX_INCLUDE_DIR=... -DEASYX_LIBRARY=...\n"
            "Found EASYX_INCLUDE_DIR='${EASYX_INCLUDE_DIR}', EASYX_LIBRARY='${EASYX_LIBRARY}'.")
    endif()

    add_executable(momoku_app
        src/main.cpp
        src/interface/GUI/client.cpp
        src/interface/GUI/widget.cpp
    )
    target_link_libraries(momoku_app PRIVATE momoku_engine gdiplus ${EASYX_LIBRARY})
    target_include_directories(momoku_app PRIVATE ${EASYX_INCLUDE_DIR})
endif()

# ---- UCI console app ----
add_executable(momoku_uci
    src/interface/uci/uci.cpp
)
target_link_libraries(momoku_uci PRIVATE momoku_engine)
