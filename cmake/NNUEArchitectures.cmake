# SPDX-License-Identifier: GPL-3.0-only
# Like Stockfish's get_native_properties.sh: first supported architecture wins.
# These are build-time choices, not dispatches in the search/NNUE hot path.
include_guard(GLOBAL)

set(MOMOKU_NNUE_ARCHITECTURES AVX512VNNI AVX512 AVX2VNNIINT8 AVX2VNNI AVX2 SSE)
set(MOMOKU_NNUE_PORTABLE_ARCHITECTURES SCALAR NEON NEON_DOTPROD WASM_SIMD WASM_SIMD_RELAXED WASM_SCALAR)

# One table owns CPU requirements, kernel definitions, compiler options, and backend source file.
macro(momoku_arch isa features definitions options backend_source)
    set(MOMOKU_${isa}_FEATURES "${features}")
    set(MOMOKU_${isa}_DEFINITIONS "NOMINMAX;USE_SSE;${definitions}")
    set(MOMOKU_${isa}_OPTIONS "-msse4.1;${options}")
    set(MOMOKU_${isa}_BACKEND "${backend_source}")
endmacro()

set(sse "ssse3;sse41")
set(avx2 "${sse};avx2;fma")
set(avx512 "${avx2};avx512f;avx512dq;avx512bw")
set(avx2_flags "-mavx2;-mfma")
set(avx512_flags "${avx2_flags};-mavx512f;-mavx512dq;-mavx512bw")

momoku_arch(SSE "${sse}" "" "" "src/nnue/backends/backend_sse41.cpp")
momoku_arch(AVX2 "${avx2}" "USE_AVX2" "${avx2_flags}" "src/nnue/backends/backend_avx2.cpp")
momoku_arch(AVX2VNNI "${avx2};avxvnni" "USE_AVX2;USE_VNNI" "${avx2_flags};-mavxvnni"
    "src/nnue/backends/backend_avx2.cpp")
momoku_arch(AVX2VNNIINT8 "${avx2};avxvnni;avxvnniint8" "USE_AVX2;USE_VNNI;USE_VNNI_INT8"
    "${avx2_flags};-mavxvnni;-mavxvnniint8" "src/nnue/backends/backend_avx2.cpp")
momoku_arch(AVX512 "${avx512}" "USE_AVX2;USE_AVX512" "${avx512_flags}" "src/nnue/backends/backend_avx512.cpp")
momoku_arch(AVX512VNNI "${avx512};avx512vl;avx512vnni" "USE_AVX2;USE_AVX512;USE_VNNI"
    "${avx512_flags};-mavx512vnni;-mavx512vl" "src/nnue/backends/backend_avx512.cpp")

# Non-x86 and portable backends (selected explicitly via -DMOMOKU_NNUE_ISA=...).
set(MOMOKU_SCALAR_DEFINITIONS "NOMINMAX;MOMOKU_NNUE_ACTIVE_BACKEND_SCALAR")
set(MOMOKU_SCALAR_OPTIONS "")
set(MOMOKU_SCALAR_BACKEND "src/nnue/backends/backend_scalar.cpp")

set(MOMOKU_NEON_DEFINITIONS "NOMINMAX;USE_NEON")
set(MOMOKU_NEON_OPTIONS "")
set(MOMOKU_NEON_BACKEND "src/nnue/backends/backend_neon.cpp")

set(MOMOKU_NEON_DOTPROD_DEFINITIONS "NOMINMAX;USE_NEON;USE_NEON_DOTPROD")
set(MOMOKU_NEON_DOTPROD_OPTIONS "-march=armv8.2-a+dotprod")
set(MOMOKU_NEON_DOTPROD_BACKEND "src/nnue/backends/backend_neon.cpp")

set(MOMOKU_WASM_SIMD_DEFINITIONS "NOMINMAX;USE_WASM_SIMD")
set(MOMOKU_WASM_SIMD_OPTIONS "-msimd128")
set(MOMOKU_WASM_SIMD_BACKEND "src/nnue/backends/backend_wasm.cpp")

set(MOMOKU_WASM_SIMD_RELAXED_DEFINITIONS "NOMINMAX;USE_WASM_SIMD;USE_WASM_SIMD_RELAXED")
set(MOMOKU_WASM_SIMD_RELAXED_OPTIONS "-msimd128;-mrelaxed-simd")
set(MOMOKU_WASM_SIMD_RELAXED_BACKEND "src/nnue/backends/backend_wasm.cpp")

set(MOMOKU_WASM_SCALAR_DEFINITIONS "NOMINMAX;MOMOKU_NNUE_SCALAR;MOMOKU_NNUE_ACTIVE_BACKEND_SCALAR")
set(MOMOKU_WASM_SCALAR_OPTIONS "")
set(MOMOKU_WASM_SCALAR_BACKEND "src/nnue/backends/backend_scalar.cpp")

function(momoku_isa_options isa options definitions)
    set(opts "${MOMOKU_${isa}_OPTIONS}")
    set(defs "${MOMOKU_${isa}_DEFINITIONS}")
    list(FILTER opts EXCLUDE REGEX "^$")
    list(FILTER defs EXCLUDE REGEX "^$")
    set(${options} "${opts}" PARENT_SCOPE)
    set(${definitions} "${defs}" PARENT_SCOPE)
endfunction()

function(momoku_isa_backend isa backend_source)
    set(src "${MOMOKU_${isa}_BACKEND}")
    if(NOT src)
        message(FATAL_ERROR "No NNUE backend source registered for ISA '${isa}'")
    endif()
    set(${backend_source} "${src}" PARENT_SCOPE)
endfunction()

function(momoku_cpu_architectures features output)
    set(matches "")
    foreach(isa IN LISTS MOMOKU_NNUE_ARCHITECTURES)
        set(supported TRUE)
        set(required "${MOMOKU_${isa}_FEATURES}")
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

function(momoku_host_features output)
    if(CMAKE_CROSSCOMPILING)
        message(FATAL_ERROR "native NNUE cannot select a cross-compilation target; set MOMOKU_NNUE_ISA explicitly")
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
    set(${output} "${features}" PARENT_SCOPE)
endfunction()

function(momoku_native_isa output)
    if(CMAKE_CROSSCOMPILING)
        message(FATAL_ERROR "native NNUE cannot select a cross-compilation target; set MOMOKU_NNUE_ISA explicitly")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        include(CheckCXXSourceCompiles)
        set(CMAKE_REQUIRED_FLAGS "-march=native")
        set(CMAKE_REQUIRED_DEFINITIONS "")
        set(CMAKE_REQUIRED_INCLUDES "")
        unset(MOMOKU_CAN_BUILD_NATIVE_NEON_DOTPROD CACHE)
        check_cxx_source_compiles(
            "#include <arm_neon.h>\n#if !defined(__ARM_FEATURE_DOTPROD)\n#error no dotprod\n#endif\nint main(){ int32x4_t a=vdupq_n_s32(0); int8x16_t b=vdupq_n_s8(0); return vgetq_lane_s32(vdotq_s32(a,b,b),0); }"
            MOMOKU_CAN_BUILD_NATIVE_NEON_DOTPROD)
        if(MOMOKU_CAN_BUILD_NATIVE_NEON_DOTPROD)
            set(${output} "NEON_DOTPROD" PARENT_SCOPE)
        else()
            set(${output} "NEON" PARENT_SCOPE)
        endif()
        return()
    endif()
    momoku_host_features(features)
    momoku_cpu_architectures("${features}" candidates)
    include(CheckCXXSourceCompiles)
    file(READ "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/nnue_isa_probe.cpp" probe_source)
    foreach(isa IN LISTS candidates)
        momoku_isa_options("${isa}" options definitions)
        string(JOIN " " CMAKE_REQUIRED_FLAGS ${options})
        set(CMAKE_REQUIRED_DEFINITIONS "")
        foreach(definition IN LISTS definitions)
            list(APPEND CMAKE_REQUIRED_DEFINITIONS "-D${definition}")
        endforeach()
        set(CMAKE_REQUIRED_INCLUDES "")
        # Compile the real ISA probe and intrinsic checks, not just an accepted
        # compiler flag. Older toolchains may lack the VNNI intrinsics.
        unset(MOMOKU_CAN_BUILD_${isa} CACHE)
        check_cxx_source_compiles("${probe_source}" MOMOKU_CAN_BUILD_${isa})
        if(MOMOKU_CAN_BUILD_${isa})
            set(${output} "${isa}" PARENT_SCOPE)
            return()
        endif()
        message(STATUS "NNUE native: ${isa} unavailable with this compiler; trying next architecture")
    endforeach()
    message(FATAL_ERROR "No supported native NNUE architecture (at least SSE4.1 is required)")
endfunction()
