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
option(MOMOKU_ENABLE_SANITIZERS "Enable ASan + UBSan on GCC/Clang" OFF)
set(MOMOKU_BUILD_LABEL "portable" CACHE STRING "Short label embedded in benchmark output")

find_package(Threads REQUIRED)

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

target_link_libraries(momoku_core PUBLIC Threads::Threads)

if(MOMOKU_ENABLE_SANITIZERS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(momoku_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(momoku_core PUBLIC -fsanitize=address,undefined)
    else()
        message(WARNING "MOMOKU_ENABLE_SANITIZERS is only implemented for GCC/Clang")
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
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/engine-path-$<CONFIG>.txt" CONTENT "$<TARGET_FILE:momoku>\n")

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

# Keep ISA-specific inference kernels in their own compilation target.
option(MOMOKU_RAPFI_NNUE "Build Rapfi Mix9SVQ value/policy evaluator" OFF)
set(MOMOKU_NNUE_STATIC_LINK ${MOMOKU_RAPFI_NNUE} CACHE INTERNAL "NNUE is linked into the executable")
if(MOMOKU_RAPFI_NNUE)
    enable_language(C)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(MOMOKU_NNUE_ISA "SSE" CACHE STRING "NNUE ISA: SSE, AVX2, AVX2VNNI, AVX2VNNIINT8, AVX512, AVX512VNNI (explicit CPU requirement)")
    set_property(CACHE MOMOKU_NNUE_ISA PROPERTY STRINGS SSE AVX2 AVX2VNNI AVX2VNNIINT8 AVX512 AVX512VNNI)
    if(NOT MOMOKU_NNUE_ISA MATCHES "^(SSE|AVX2|AVX2VNNI|AVX2VNNIINT8|AVX512|AVX512VNNI)$")
        message(FATAL_ERROR "Unsupported MOMOKU_NNUE_ISA")
    endif()
    add_subdirectory(third_party/lz4)
    add_subdirectory(third_party/simde)
    add_library(momoku_nnue STATIC
        src/nnue.cpp
        src/nnue_isa_check.cpp
        src/nnue/network.cpp
        src/nnue/nnue_accumulator.cpp
        src/nnue/weight_stream.cpp
        src/nnue/weights.cpp)
    if(MSVC)
        target_compile_options(momoku_nnue PRIVATE /utf-8 /Zc:__cplusplus)
    endif()
    target_compile_definitions(momoku_nnue PRIVATE MOMOKU_RAPFI_NNUE NOMINMAX USE_SSE)
    # SIMDe does not infer all MSVC ISA capabilities. Match upstream Rapfi's
    # native feature macros as well as its compiler target, avoiding emulation.
    if(MSVC)
        target_compile_definitions(momoku_nnue PRIVATE __SSE3__ __SSSE3__ __SSE4_1__)
    else()
        target_compile_options(momoku_nnue PRIVATE -msse4.1)
    endif()
    if(MOMOKU_NNUE_ISA MATCHES "^(AVX2|AVX2VNNI|AVX2VNNIINT8|AVX512|AVX512VNNI)$")
        target_compile_definitions(momoku_nnue PRIVATE USE_AVX2)
        if(MSVC)
            target_compile_definitions(momoku_nnue PRIVATE __AVX__ __AVX2__ __FMA__)
            if(MOMOKU_NNUE_ISA STREQUAL "AVX2")
                target_compile_options(momoku_nnue PRIVATE /arch:AVX2)
            endif()
        else()
            target_compile_options(momoku_nnue PRIVATE -mavx2 -mfma)
        endif()
    endif()
    if(MOMOKU_NNUE_ISA MATCHES "^AVX2VNNI")
        if(MSVC)
            message(FATAL_ERROR "AVX2VNNI presets require GCC or Clang with GNU-style command-line options")
        endif()
        target_compile_definitions(momoku_nnue PRIVATE USE_VNNI)
        target_compile_options(momoku_nnue PRIVATE -mavxvnni)
        if(MOMOKU_NNUE_ISA STREQUAL "AVX2VNNIINT8")
            target_compile_definitions(momoku_nnue PRIVATE USE_VNNI_INT8)
            target_compile_options(momoku_nnue PRIVATE -mavxvnniint8)
        endif()
    endif()
    if(MOMOKU_NNUE_ISA MATCHES "^AVX512")
        target_compile_definitions(momoku_nnue PRIVATE USE_AVX512)
        if(MSVC)
            target_compile_options(momoku_nnue PRIVATE /arch:AVX512)
            target_compile_definitions(momoku_nnue PRIVATE __AVX512F__ __AVX512DQ__ __AVX512BW__)
        else()
            target_compile_options(momoku_nnue PRIVATE -mavx512f -mavx512dq -mavx512bw)
        endif()
    endif()
    if(MOMOKU_NNUE_ISA STREQUAL "AVX512VNNI")
        target_compile_definitions(momoku_nnue PRIVATE USE_VNNI)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            target_compile_definitions(momoku_nnue PRIVATE __AVX512VNNI__ __AVX512VL__)
        elseif(MSVC)
            target_compile_options(momoku_nnue PRIVATE /clang:-mavx512vnni /clang:-mavx512vl)
        else()
            target_compile_options(momoku_nnue PRIVATE -mavx512vnni -mavx512vl)
        endif()
    endif()
    target_link_libraries(momoku_nnue PRIVATE lz4 simde Threads::Threads)
    if(MOMOKU_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(momoku_nnue PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(momoku_nnue PRIVATE -fsanitize=address,undefined)
    endif()
    target_compile_definitions(momoku_core PUBLIC MOMOKU_RAPFI_NNUE)
    target_link_libraries(momoku_core PUBLIC momoku_nnue)
    set(MOMOKU_NNUE_TEST_WEIGHT "$ENV{MOMOKU_NNUE_WEIGHT}" CACHE FILEPATH "NNUE regression fixture")
    if(BUILD_TESTING)
        add_executable(momoku_nnue_simd_tests tests/nnue_simd_tests.cpp)
        target_include_directories(momoku_nnue_simd_tests PRIVATE src)
        target_link_libraries(momoku_nnue_simd_tests PRIVATE simde)
        get_target_property(NNUE_TEST_OPTIONS momoku_nnue COMPILE_OPTIONS)
        get_target_property(NNUE_TEST_DEFINITIONS momoku_nnue COMPILE_DEFINITIONS)
        target_compile_options(momoku_nnue_simd_tests PRIVATE ${NNUE_TEST_OPTIONS})
        target_compile_definitions(momoku_nnue_simd_tests PRIVATE ${NNUE_TEST_DEFINITIONS})
        if(MOMOKU_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_link_options(momoku_nnue_simd_tests PRIVATE -fsanitize=address,undefined)
        endif()
        add_test(NAME momoku.nnue.simd COMMAND momoku_nnue_simd_tests)
        add_executable(momoku_weight_stream_tests tests/weight_stream_tests.cpp src/nnue/weight_stream.cpp)
        target_include_directories(momoku_weight_stream_tests PRIVATE src)
        target_link_libraries(momoku_weight_stream_tests PRIVATE lz4)
        add_test(NAME momoku.nnue.frames COMMAND momoku_weight_stream_tests)
    endif()
    if(BUILD_TESTING AND EXISTS "${MOMOKU_NNUE_TEST_WEIGHT}")
        add_test(NAME momoku.nnue.search COMMAND momoku_search_tests "${MOMOKU_NNUE_TEST_WEIGHT}" "${MOMOKU_NNUE_ISA}")
    endif()
    set_target_properties(momoku PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${MOMOKU_ARTIFACT_DIRECTORY}/nnue/release"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${MOMOKU_ARTIFACT_DIRECTORY}/nnue/debug"
        OUTPUT_NAME_RELEASE "momok_${PROJECT_VERSION}_nnue_release"
        OUTPUT_NAME_DEBUG "momok_${PROJECT_VERSION}_nnue_debug")
    if(NOT MOMOKU_NNUE_ISA STREQUAL "SSE")
        set_target_properties(momoku PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${MOMOKU_ARTIFACT_DIRECTORY}/nnue/${MOMOKU_NNUE_ISA}/release"
            RUNTIME_OUTPUT_DIRECTORY_DEBUG "${MOMOKU_ARTIFACT_DIRECTORY}/nnue/${MOMOKU_NNUE_ISA}/debug")
    endif()
else()
    target_sources(momoku_core PRIVATE src/nnue.cpp)
endif()

if(BUILD_TESTING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        set(protocol_driver "${CMAKE_CURRENT_SOURCE_DIR}/tests/protocol_replies.py")
        set(protocol_weight_args)
        if(MOMOKU_RAPFI_NNUE AND MOMOKU_NNUE_TEST_WEIGHT)
            list(APPEND protocol_weight_args "${MOMOKU_NNUE_TEST_WEIGHT}")
        endif()
        add_test(NAME momoku.protocol.replies COMMAND "${Python3_EXECUTABLE}"
            "${protocol_driver}" "$<TARGET_FILE:momoku>" ${protocol_weight_args})
        add_test(NAME momoku.protocol.missing_weight COMMAND "${Python3_EXECUTABLE}"
            "${protocol_driver}" "$<TARGET_FILE:momoku>" --check-missing-weight)
        set_tests_properties(momoku.protocol.replies momoku.protocol.missing_weight PROPERTIES TIMEOUT 60)
    endif()
endif()
