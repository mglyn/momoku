// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "rapfi_bridge.h"

#include <simde/simde-features.h>

// USE_* chooses Rapfi kernels; SIMDE_*_NATIVE chooses actual machine instructions.
// Fail the build instead of silently shipping software-emulated kernels.
#if defined(USE_AVX512)
#if !defined(SIMDE_X86_AVX512F_NATIVE) || !defined(SIMDE_X86_AVX512BW_NATIVE) || !defined(SIMDE_X86_AVX512DQ_NATIVE)
#error "AVX512 NNUE requires native SIMDe AVX512 F/BW/DQ"
#endif
#if defined(USE_VNNI)
#if !defined(SIMDE_X86_AVX512VNNI_NATIVE) || !defined(SIMDE_X86_AVX512VL_NATIVE)
#error "AVX512VNNI NNUE requires native SIMDe AVX512 VNNI/VL"
#endif
const char* momoku_nnue_isa() {
	return "AVX512VNNI F/BW/DQ/VL native";
}
#else
const char* momoku_nnue_isa() {
	return "AVX512 F/BW/DQ native (VNNI off)";
}
#endif
#elif defined(USE_AVX2)
#if !defined(SIMDE_X86_AVX2_NATIVE) || !defined(SIMDE_X86_FMA_NATIVE)
#error "AVX2 NNUE requires native SIMDe AVX2/FMA"
#endif
const char* momoku_nnue_isa() {
	return "AVX2/FMA native (VNNI off)";
}
#else
#if !defined(SIMDE_X86_SSSE3_NATIVE) || !defined(SIMDE_X86_SSE4_1_NATIVE)
#error "SSE NNUE requires native SIMDe SSSE3/SSE4.1"
#endif
const char* momoku_nnue_isa() {
	return "SSE4.1 native";
}
#endif
