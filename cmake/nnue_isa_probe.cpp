// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Compile-time probe used by cmake/NNUEArchitectures.cmake (momoku_native_isa) to verify
// that the active compiler really supports the selected x86-64 NNUE backend intrinsics.

#include <immintrin.h>

int main() {
#if defined(USE_AVX512)
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__)
#error "AVX512 NNUE requires native AVX512 F/BW/DQ"
#endif
	__m512i z = _mm512_setzero_si512();
#if defined(USE_VNNI)
#if !defined(_MSC_VER) && (!defined(__AVX512VNNI__) || !defined(__AVX512VL__))
#error "AVX512VNNI NNUE requires native AVX512 VNNI/VL"
#endif
	z = _mm512_dpbusd_epi32(z, z, z);
	z = _mm512_dpwssd_epi32(z, z, z);
#else
	z = _mm512_maddubs_epi16(z, z);
#endif
	(void)z;
#elif defined(USE_AVX2)
#if !defined(__AVX2__) || (!defined(_MSC_VER) && !defined(__FMA__))
#error "AVX2 NNUE requires native AVX2/FMA"
#endif
	__m256i y = _mm256_setzero_si256();
#if defined(USE_VNNI_INT8)
#if !defined(_MSC_VER) && (!defined(__AVXVNNI__) || !defined(__AVXVNNIINT8__))
#error "AVX2VNNIINT8 NNUE requires native AVX-VNNI and AVX-VNNI-INT8"
#endif
	y = _mm256_dpbusd_avx_epi32(y, y, y);
	y = _mm256_dpbssd_epi32(y, y, y);
	y = _mm256_dpwssd_avx_epi32(y, y, y);
#elif defined(USE_VNNI)
#if !defined(_MSC_VER) && !defined(__AVXVNNI__)
#error "AVX2VNNI NNUE requires native AVX-VNNI"
#endif
	y = _mm256_dpbusd_avx_epi32(y, y, y);
	y = _mm256_dpwssd_avx_epi32(y, y, y);
#else
	y = _mm256_maddubs_epi16(y, y);
#endif
	(void)y;
#else
#if !defined(_MSC_VER) && (!defined(__SSSE3__) || !defined(__SSE4_1__))
#error "SSE NNUE requires native SSSE3/SSE4.1"
#endif
	__m128i x = _mm_setzero_si128();
	x = _mm_max_epi8(_mm_maddubs_epi16(x, x), x);
	(void)x;
#endif
	return 0;
}
