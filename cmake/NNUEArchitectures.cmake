# SPDX-License-Identifier: GPL-3.0-only
# Like Stockfish's get_native_properties.sh: first supported architecture wins.
# These are build-time choices, not dispatches in the search/NNUE hot path.
include_guard(GLOBAL)

set(MOMOKU_NNUE_ARCHITECTURES AVX512VNNI AVX512 AVX2VNNIINT8 AVX2VNNI AVX2 SSE)

# One table owns CPU requirements, kernel definitions and compiler options.
macro(momoku_arch isa features definitions gnu_options msvc_options msvc_definitions)
    set(MOMOKU_${isa}_FEATURES "${features}")
    set(MOMOKU_${isa}_DEFINITIONS "NOMINMAX;USE_SSE;${definitions}")
    set(MOMOKU_${isa}_GNU_OPTIONS "-msse4.1;${gnu_options}")
    set(MOMOKU_${isa}_MSVC_OPTIONS "${msvc_options}")
    set(MOMOKU_${isa}_MSVC_DEFINITIONS "__SSE3__;__SSSE3__;__SSE4_1__;${msvc_definitions}")
endmacro()

set(sse "ssse3;sse41")
set(avx2 "${sse};avx2;fma")
set(avx512 "${avx2};avx512f;avx512dq;avx512bw")
set(avx2_flags "-mavx2;-mfma")
set(avx512_flags "${avx2_flags};-mavx512f;-mavx512dq;-mavx512bw")
set(avx2_defs "__AVX__;__AVX2__;__FMA__")
set(avx512_defs "${avx2_defs};__AVX512F__;__AVX512DQ__;__AVX512BW__")

momoku_arch(SSE "${sse}" "" "" "" "")
momoku_arch(AVX2 "${avx2}" "USE_AVX2" "${avx2_flags}" "/arch:AVX2" "${avx2_defs}")
momoku_arch(AVX2VNNI "${avx2};avxvnni" "USE_AVX2;USE_VNNI"
    "${avx2_flags};-mavxvnni" "UNSUPPORTED" "")
momoku_arch(AVX2VNNIINT8 "${avx2};avxvnni;avxvnniint8" "USE_AVX2;USE_VNNI;USE_VNNI_INT8"
    "${avx2_flags};-mavxvnni;-mavxvnniint8" "UNSUPPORTED" "")
momoku_arch(AVX512 "${avx512}" "USE_AVX2;USE_AVX512"
    "${avx512_flags}" "/arch:AVX512" "${avx512_defs}")
momoku_arch(AVX512VNNI "${avx512};avx512vl;avx512vnni" "USE_AVX2;USE_AVX512;USE_VNNI"
    "${avx512_flags};-mavx512vnni;-mavx512vl" "/arch:AVX512" "${avx512_defs}")
# /arch:AVX512 (including clang-cl) enables F/CD/BW/DQ/VL as a group.
# GNU-style options above enable only the explicitly listed extensions.
set(MOMOKU_AVX512_MSVC_EXTRA_FEATURES avx512cd avx512vl)
set(MOMOKU_AVX512VNNI_MSVC_EXTRA_FEATURES avx512cd avx512vl)

function(momoku_isa_options isa options definitions)
    set(defs "${MOMOKU_${isa}_DEFINITIONS}")
    if(MSVC)
        set(opts "${MOMOKU_${isa}_MSVC_OPTIONS}")
        list(APPEND defs ${MOMOKU_${isa}_MSVC_DEFINITIONS})
        if(isa STREQUAL "AVX512VNNI")
            if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
                list(APPEND defs __AVX512VNNI__ __AVX512VL__)
            else()
                list(APPEND opts /clang:-mavx512vnni /clang:-mavx512vl)
            endif()
        endif()
    else()
        set(opts "${MOMOKU_${isa}_GNU_OPTIONS}")
    endif()
    list(FILTER opts EXCLUDE REGEX "^$")
    list(FILTER defs EXCLUDE REGEX "^$")
    set(${options} "${opts}" PARENT_SCOPE)
    set(${definitions} "${defs}" PARENT_SCOPE)
endfunction()

function(momoku_cpu_architectures features output)
    set(matches "")
    foreach(isa IN LISTS MOMOKU_NNUE_ARCHITECTURES)
        set(supported TRUE)
        set(required "${MOMOKU_${isa}_FEATURES}")
        if(MSVC)
            list(APPEND required ${MOMOKU_${isa}_MSVC_EXTRA_FEATURES})
        endif()
        foreach(feature IN LISTS required)
            if(NOT feature IN_LIST features)
                set(supported FALSE)
            endif()
        endforeach()
        if(supported)
            list(APPEND matches "${isa}")
        endif()
    endforeach()
    set(${output} "${matches}" PARENT_SCOPE)
endfunction()

function(momoku_msvc_core_options features output)
    momoku_cpu_architectures("${features}" candidates)
    if("AVX2" IN_LIST candidates)
        set(${output} "/arch:AVX2" PARENT_SCOPE)
    else()
        set(${output} "" PARENT_SCOPE)
    endif()
endfunction()

function(momoku_host_features output)
    if(CMAKE_CROSSCOMPILING)
        message(FATAL_ERROR "native NNUE cannot select a cross-compilation target; set MOMOKU_NNUE_ISA explicitly")
    endif()
    # Share one probe between native core flags and NNUE selection, but never
    # persist CPU features across CMake invocations or machines in CMakeCache.
    get_property(detected GLOBAL PROPERTY MOMOKU_HOST_FEATURES SET)
    if(detected)
        get_property(features GLOBAL PROPERTY MOMOKU_HOST_FEATURES)
        set(${output} "${features}" PARENT_SCOPE)
        return()
    endif()
    # Compile a baseline CPUID helper. It checks OS register-state support before
    # advertising AVX/AVX512; it never executes any of the candidate kernels.
    try_run(cpu_run cpu_compile "${CMAKE_BINARY_DIR}/cpu-probe"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cpu_features.cpp"
        RUN_OUTPUT_VARIABLE features)
    if(NOT cpu_compile OR NOT cpu_run EQUAL 0)
        message(FATAL_ERROR "Cannot detect native x86 CPU features; set MOMOKU_NNUE_ISA explicitly")
    endif()
    string(STRIP "${features}" features)
    string(REPLACE " " ";" features "${features}")
    set_property(GLOBAL PROPERTY MOMOKU_HOST_FEATURES "${features}")
    set(${output} "${features}" PARENT_SCOPE)
endfunction()

function(momoku_native_isa output)
    momoku_host_features(features)
    momoku_cpu_architectures("${features}" candidates)
    include(CheckCXXSourceCompiles)
    foreach(isa IN LISTS candidates)
        momoku_isa_options("${isa}" options definitions)
        if(options STREQUAL "UNSUPPORTED")
            continue()
        endif()
        string(JOIN " " CMAKE_REQUIRED_FLAGS ${options})
        set(CMAKE_REQUIRED_DEFINITIONS "")
        foreach(definition IN LISTS definitions)
            list(APPEND CMAKE_REQUIRED_DEFINITIONS "-D${definition}")
        endforeach()
        set(CMAKE_REQUIRED_INCLUDES "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/third_party/simde/include")
        # Compile the real ISA guard and SIMD definitions, not just an accepted
        # compiler flag. Older toolchains may lack the VNNI intrinsics.
        unset(MOMOKU_CAN_BUILD_${isa} CACHE)
        check_cxx_source_compiles("#include \"nnue_isa_check.cpp\"\n#include \"nnue/layers/vec.h\"\nint main() { return 0; }"
            MOMOKU_CAN_BUILD_${isa})
        if(MOMOKU_CAN_BUILD_${isa})
            set(${output} "${isa}" PARENT_SCOPE)
            return()
        endif()
        message(STATUS "NNUE native: ${isa} unavailable with this compiler; trying next architecture")
    endforeach()
    message(FATAL_ERROR "No supported native NNUE architecture (at least SSE4.1 is required)")
endfunction()
