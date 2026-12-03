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
    src/nnue.cpp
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

# Keep Rapfi's global C++ symbols isolated from Momoku in a shared library.
option(MOMOKU_RAPFI_NNUE "Build Rapfi Mix9SVQ value/policy evaluator" OFF)
if(MOMOKU_RAPFI_NNUE)
    enable_language(C)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(MOMOKU_NNUE_ISA "SSE" CACHE STRING "NNUE ISA: SSE, AVX2, AVX512, AVX512VNNI (explicit CPU requirement)")
    set_property(CACHE MOMOKU_NNUE_ISA PROPERTY STRINGS SSE AVX2 AVX512 AVX512VNNI)
    if(NOT MOMOKU_NNUE_ISA MATCHES "^(SSE|AVX2|AVX512|AVX512VNNI)$")
        message(FATAL_ERROR "Unsupported MOMOKU_NNUE_ISA")
    endif()
    set(RAPFI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/rapfi/Rapfi" CACHE PATH "Rapfi sources")
    if(NOT EXISTS "${RAPFI_ROOT}/eval/mix9svqnnue.cpp")
        message(FATAL_ERROR "RAPFI_ROOT does not contain Rapfi sources: ${RAPFI_ROOT}")
    endif()
    set(RAPFI_CORE
        "${RAPFI_ROOT}/command/argutils.cpp"
        "${RAPFI_ROOT}/command/benchmark.cpp"
        "${RAPFI_ROOT}/command/command.cpp"
        "${RAPFI_ROOT}/command/dbcommand.cpp"
        "${RAPFI_ROOT}/command/gomocup.cpp"
        "${RAPFI_ROOT}/core/compressor.cpp"
        "${RAPFI_ROOT}/core/hash.cpp"
        "${RAPFI_ROOT}/core/iohelper.cpp"
        "${RAPFI_ROOT}/core/utils.cpp"
        "${RAPFI_ROOT}/core/platform.cpp"
        "${RAPFI_ROOT}/core/version.cpp"
        "${RAPFI_ROOT}/database/dbclient.cpp"
        "${RAPFI_ROOT}/database/dbconfig.cpp"
        "${RAPFI_ROOT}/database/dbutils.cpp"
        "${RAPFI_ROOT}/database/dbtypes.cpp"
        "${RAPFI_ROOT}/database/renlib.cpp"
        "${RAPFI_ROOT}/database/yxdbstorage.cpp"
        "${RAPFI_ROOT}/eval/classicalpolicy.cpp"
        "${RAPFI_ROOT}/eval/eval.cpp"
        "${RAPFI_ROOT}/eval/evalconfig.cpp"
        "${RAPFI_ROOT}/eval/evaluator.cpp"
        "${RAPFI_ROOT}/eval/mix9svqnnue.cpp"
        "${RAPFI_ROOT}/eval/mix10nnue.cpp"
        "${RAPFI_ROOT}/game/board.cpp"
        "${RAPFI_ROOT}/game/movegen.cpp"
        "${RAPFI_ROOT}/game/pattern.cpp"
        "${RAPFI_ROOT}/search/hashtable.cpp"
        "${RAPFI_ROOT}/search/movepick.cpp"
        "${RAPFI_ROOT}/search/opening.cpp"
        "${RAPFI_ROOT}/search/searchcommon.cpp"
        "${RAPFI_ROOT}/search/searchconfig.cpp"
        "${RAPFI_ROOT}/search/searchengine.cpp"
        "${RAPFI_ROOT}/search/searchoutput.cpp"
        "${RAPFI_ROOT}/search/searchthread.cpp"
        "${RAPFI_ROOT}/search/timecontrol.cpp"
        "${RAPFI_ROOT}/search/ab/history.cpp"
        "${RAPFI_ROOT}/search/ab/search.cpp"
        "${RAPFI_ROOT}/search/mcts/node.cpp"
        "${RAPFI_ROOT}/search/mcts/search.cpp"
        "${RAPFI_ROOT}/config.cpp"
        "${RAPFI_ROOT}/internalConfig.cpp"
    )
    add_subdirectory("${RAPFI_ROOT}/external/cpptoml" rapfi-cpptoml)
    add_subdirectory("${RAPFI_ROOT}/external/cxxopts" rapfi-cxxopts)
    add_subdirectory("${RAPFI_ROOT}/external/lz4" rapfi-lz4)
    add_subdirectory("${RAPFI_ROOT}/external/simde" rapfi-simde)
    add_library(momoku_rapfi SHARED src/rapfi_bridge.cpp src/nnue_isa_check.cpp ${RAPFI_CORE})
    set_target_properties(momoku_rapfi PROPERTIES CXX_STANDARD 17)
    if(MSVC)
        target_compile_options(momoku_rapfi PRIVATE /utf-8 /Zc:__cplusplus)
    endif()
    target_include_directories(momoku_rapfi PRIVATE "${RAPFI_ROOT}")
    target_compile_definitions(momoku_rapfi PRIVATE MOMOKU_RAPFI_EXPORT NOMINMAX USE_SSE)
    # SIMDe does not infer all MSVC ISA capabilities. Match upstream Rapfi's
    # native feature macros as well as its compiler target, avoiding emulation.
    if(MSVC)
        target_compile_definitions(momoku_rapfi PRIVATE __SSE3__ __SSSE3__ __SSE4_1__)
    else()
        target_compile_options(momoku_rapfi PRIVATE -msse4.1)
    endif()
    if(MOMOKU_NNUE_ISA MATCHES "^(AVX2|AVX512|AVX512VNNI)$")
        target_compile_definitions(momoku_rapfi PRIVATE USE_AVX2)
        if(MSVC)
            target_compile_definitions(momoku_rapfi PRIVATE __AVX__ __AVX2__ __FMA__)
            if(MOMOKU_NNUE_ISA STREQUAL "AVX2")
                target_compile_options(momoku_rapfi PRIVATE /arch:AVX2)
            endif()
        else()
            target_compile_options(momoku_rapfi PRIVATE -mavx2 -mfma)
        endif()
    endif()
    if(MOMOKU_NNUE_ISA MATCHES "^AVX512")
        target_compile_definitions(momoku_rapfi PRIVATE USE_AVX512)
        if(MSVC)
            target_compile_options(momoku_rapfi PRIVATE /arch:AVX512)
            target_compile_definitions(momoku_rapfi PRIVATE __AVX512F__ __AVX512DQ__ __AVX512BW__)
        else()
            target_compile_options(momoku_rapfi PRIVATE -mavx512f -mavx512dq -mavx512bw)
        endif()
    endif()
    if(MOMOKU_NNUE_ISA STREQUAL "AVX512VNNI")
        target_compile_definitions(momoku_rapfi PRIVATE USE_VNNI)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            target_compile_definitions(momoku_rapfi PRIVATE __AVX512VNNI__ __AVX512VL__)
        elseif(MSVC)
            target_compile_options(momoku_rapfi PRIVATE /clang:-mavx512vnni /clang:-mavx512vl)
        else()
            target_compile_options(momoku_rapfi PRIVATE -mavx512vnni -mavx512vl)
        endif()
    endif()
    target_link_libraries(momoku_rapfi PRIVATE cpptoml cxxopts lz4 simde Threads::Threads)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # Clang emits __atomic_load/store calls for Rapfi's aggregate atomics.
        target_link_libraries(momoku_rapfi PRIVATE atomic)
    endif()
    target_compile_definitions(momoku_core PUBLIC MOMOKU_RAPFI_NNUE)
    target_link_libraries(momoku_core PUBLIC momoku_rapfi)
    set(default_weight "${RAPFI_ROOT}/../Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4")
    if(NOT EXISTS "${default_weight}")
        set(default_weight "")
    endif()
    set(MOMOKU_NNUE_TEST_WEIGHT "${default_weight}" CACHE FILEPATH "NNUE regression fixture")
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
    if(UNIX AND NOT APPLE)
        set_target_properties(momoku PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
        if(BUILD_TESTING)
            set_target_properties(momoku_position_tests momoku_search_tests PROPERTIES BUILD_RPATH "$ORIGIN")
        endif()
        if(MOMOKU_BUILD_BENCH)
            set_target_properties(momoku_bench PROPERTIES BUILD_RPATH "$ORIGIN")
        endif()
    endif()
    add_custom_command(TARGET momoku POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:momoku_rapfi> $<TARGET_FILE_DIR:momoku>)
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
