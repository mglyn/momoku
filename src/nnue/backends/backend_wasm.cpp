// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Native WebAssembly SIMD128 (+ optional Relaxed SIMD) Mix9SVQ NNUE backend (zero SIMDe).
// Preserves exact bit-identical integer and IEEE-754 float results across x86 and ARM64 hosts.

#include "../backend.h"

#if !defined(__wasm_simd128__)
#error "backend_wasm.cpp requires WebAssembly SIMD128 (-msimd128)"
#endif
#if defined(USE_WASM_SIMD_RELAXED) && !defined(__wasm_relaxed_simd__)
#error "USE_WASM_SIMD_RELAXED requires -mrelaxed-simd"
#endif

#include <wasm_simd128.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace Momoku::NNUE::backend {
namespace {

#define NNUE_FORCE_INLINE inline __attribute__((always_inline))

#if defined(USE_WASM_SIMD_RELAXED)
constexpr bool HasRelaxedDot = true;
#else
constexpr bool HasRelaxedDot = false;
#endif

template <bool SignedInput> constexpr bool useRelaxedDot4() {
	return HasRelaxedDot && !SignedInput;
}

template <bool SignedInput> constexpr int weightChunkSize() {
	return useRelaxedDot4<SignedInput>() ? 4 : 2;
}

NNUE_FORCE_INLINE v128_t mulhi16Ext(v128_t a, v128_t b) {
	const v128_t lo = wasm_i32x4_extmul_low_i16x8(a, b);
	const v128_t hi = wasm_i32x4_extmul_high_i16x8(a, b);
	return wasm_i16x8_shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15);
}

#if defined(USE_WASM_SIMD_RELAXED)
// Exact signed int16 high-half multiply for all (a, b) != (INT16_MIN, INT16_MIN):
// Writing a*b = H*65536 + L (L in [0, 65535]), relaxed_q15mulr = (a*b + 16384) >> 15 =
// 2*H + floor((L + 16384)/32768), so (q >> 1) equals H for L < 0xC000 and H + 1 for L >= 0xC000.
// Bit 15 of (L & (L << 1)) is 1 iff both bit 15 and bit 14 of L are 1 (i.e. L >= 0xC000),
// so arithmetic right-shift by 15 produces -1 iff L >= 0xC000, else 0 -- zero constant regs.
NNUE_FORCE_INLINE v128_t mulhi16RelaxedNoMinMin(v128_t a, v128_t b) {
	const v128_t q = wasm_i16x8_relaxed_q15mulr(a, b);
	const v128_t l = wasm_i16x8_mul(a, b);
	const v128_t corr = wasm_i16x8_shr(wasm_v128_and(l, wasm_i16x8_shl(l, 1)), 15);
	return wasm_i16x8_add(wasm_i16x8_shr(q, 1), corr);
}
#endif

NNUE_FORCE_INLINE v128_t dot2U7I8Pair(const int8_t* u7, const int8_t* i8) {
#if defined(USE_WASM_SIMD_RELAXED)
	return wasm_i16x8_relaxed_dot_i8x16_i7x16(wasm_v128_load(i8), wasm_v128_load(u7));
#else
	const v128_t s0 = wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(u7 + 0), wasm_i16x8_load8x8(i8 + 0));
	const v128_t s1 = wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(u7 + 8), wasm_i16x8_load8x8(i8 + 8));
	return wasm_i16x8_narrow_i32x4(s0, s1);
#endif
}

#if defined(USE_WASM_SIMD_RELAXED)
NNUE_FORCE_INLINE void dot4U7I8Accum(v128_t& acc, v128_t u7, v128_t i8) {
	acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(i8, u7, acc);
}
#endif

NNUE_FORCE_INLINE void dot2I16Accum(v128_t& acc, v128_t a, v128_t b) {
	acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a, b));
}

template <int Size, bool SignedInput> NNUE_FORCE_INLINE void widenI8ToI16(int16_t out[Size], const int8_t in[Size]) {
	static_assert(Size % 8 == 0);
	for (int i = 0; i < Size; i += 8) {
		const v128_t v = SignedInput ? wasm_i16x8_load8x8(in + i) : wasm_u16x8_load8x8(in + i);
		wasm_v128_store(out + i, v);
	}
}

template <int OutSize, int InSize, int ChunkSize> void transposeChunks(int8_t weight[OutSize * InSize]) {
	static_assert(InSize % ChunkSize == 0);
	int8_t scrambled[OutSize * InSize];
	for (int i = 0; i < OutSize * InSize; ++i) {
		const int offset = i % ChunkSize;
		const int idxChunk = i / ChunkSize;
		const int colChunk = idxChunk % (InSize / ChunkSize);
		const int rowChunk = i / InSize;
		const int dstChunk = colChunk * OutSize + rowChunk;
		scrambled[dstChunk * ChunkSize + offset] = weight[i];
	}
	std::memcpy(weight, scrambled, sizeof(scrambled));
}

template <int DynOut, int DynIn, int ChunkSize, int HyperIn>
void transposeDynamicWeightRows(int8_t* weight, int32_t* bias) {
	using Row = std::array<int8_t, HyperIn>;
	Row rowScrambled[DynOut * DynIn];
	int32_t biasScrambled[DynOut * DynIn];
	for (int i = 0; i < DynOut * DynIn; ++i) {
		const int offset = i % ChunkSize;
		const int idxChunk = i / ChunkSize;
		const int colChunk = idxChunk % (DynIn / ChunkSize);
		const int rowChunk = i / DynIn;
		const int dstIdx = (colChunk * DynOut + rowChunk) * ChunkSize + offset;
		std::memcpy(&rowScrambled[dstIdx], weight + i * HyperIn, sizeof(Row));
		biasScrambled[dstIdx] = bias[i];
	}
	for (int i = 0; i < DynOut * DynIn; ++i) {
		std::memcpy(weight + i * HyperIn, &rowScrambled[i], sizeof(Row));
		bias[i] = biasScrambled[i];
	}
}

template <int Shift, bool NoReLU>
NNUE_FORCE_INLINE v128_t pack4I32ToI8(v128_t v0, v128_t v1, v128_t v2, v128_t v3, v128_t zero) {
	v128_t p01 = wasm_i16x8_narrow_i32x4(v0, v1);
	v128_t p23 = wasm_i16x8_narrow_i32x4(v2, v3);
	if constexpr (Shift > 0) {
		p01 = wasm_i16x8_shr(p01, Shift);
		p23 = wasm_i16x8_shr(p23, Shift);
	}
	v128_t res = wasm_i8x16_narrow_i16x8(p01, p23);
	if constexpr (!NoReLU)
		res = wasm_i8x16_max(res, zero);
	return res;
}

template <int Shift, bool NoReLU> NNUE_FORCE_INLINE v128_t pack2I32ToI8Lo64(v128_t v0, v128_t v1, v128_t zero) {
	v128_t p01 = wasm_i16x8_narrow_i32x4(v0, v1);
	if constexpr (Shift > 0)
		p01 = wasm_i16x8_shr(p01, Shift);
	v128_t res = wasm_i8x16_narrow_i16x8(p01, p01);
	if constexpr (!NoReLU)
		res = wasm_i8x16_max(res, zero);
	return res;
}

template <int Size, int Shift, bool NoReLU>
NNUE_FORCE_INLINE void creluI32ToI8(int8_t out[Size], const int32_t in[Size]) {
	static_assert(Size % 16 == 0);
	const v128_t zero = wasm_i32x4_splat(0);
	for (int i = 0; i < Size; i += 16) {
		const v128_t res = pack4I32ToI8<Shift, NoReLU>(wasm_v128_load(in + i + 0), wasm_v128_load(in + i + 4),
													   wasm_v128_load(in + i + 8), wasm_v128_load(in + i + 12), zero);
		wasm_v128_store(out + i, res);
	}
}

// Computes clamp8(clamp16(u7[2i]*i8[2i] + u7[2i+1]*i8[2i+1]) >> 7) directly into int16_t
// so the downstream ChunkSize=2 dot_i16x8 layer reads pre-widened pairs with zero extend ops.
template <int OutSize>
NNUE_FORCE_INLINE void dot2U7I8ToI16(int16_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 8 == 0);
	const v128_t lo8 = wasm_i16x8_splat(-128);
	const v128_t hi8 = wasm_i16x8_splat(127);
	for (int i = 0; i < OutSize; i += 8) {
		const v128_t d = wasm_i16x8_shr(dot2U7I8Pair(u7 + 2 * i, i8 + 2 * i), 7);
		wasm_v128_store(out + i, wasm_i16x8_min(wasm_i16x8_max(d, lo8), hi8));
	}
}

template <int OutSize, int InSize, int Shift, bool NoReLU>
void linearI16Crelu(int8_t out[OutSize], const int16_t in16[InSize], const int8_t weight[OutSize * InSize],
					const int32_t bias[OutSize]) {
	static_assert(OutSize % 16 == 0 && InSize % 2 == 0);
	constexpr int NumChunks = InSize / 2;
	constexpr int OutBatches = OutSize / 4;
	constexpr int TileJ = (OutBatches % 8 == 0) ? 8 : 4;
	const v128_t zero = wasm_i32x4_splat(0);

	for (int j0 = 0; j0 < OutBatches; j0 += TileJ) {
		v128_t acc[TileJ];
		for (int t = 0; t < TileJ; ++t)
			acc[t] = wasm_v128_load(bias + (j0 + t) * 4);

		for (int i = 0; i < NumChunks; ++i) {
			const v128_t in0 = wasm_v128_load32_splat(in16 + i * 2);
			const int8_t* wBase = weight + i * OutSize * 2 + j0 * 8;
			for (int t = 0; t < TileJ; ++t)
				dot2I16Accum(acc[t], in0, wasm_i16x8_load8x8(wBase + t * 8));
		}

		for (int t = 0; t < TileJ; t += 4) {
			const v128_t res = pack4I32ToI8<Shift, NoReLU>(acc[t + 0], acc[t + 1], acc[t + 2], acc[t + 3], zero);
			wasm_v128_store(out + (j0 + t) * 4, res);
		}
	}
}

template <int OutSize, int InSize, bool SignedInput, int Shift, bool NoReLU>
void linearI8Crelu(int8_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
				   const int32_t bias[OutSize]) {
	static_assert(OutSize % 16 == 0 && InSize % 4 == 0);
	if constexpr (useRelaxedDot4<SignedInput>()) {
#if defined(USE_WASM_SIMD_RELAXED)
		constexpr int NumChunks = InSize / 4;
		constexpr int OutBatches = OutSize / 4;
		constexpr int TileJ = (OutBatches % 8 == 0) ? 8 : 4;
		const v128_t zero = wasm_i32x4_splat(0);

		for (int j0 = 0; j0 < OutBatches; j0 += TileJ) {
			v128_t acc[TileJ];
			for (int t = 0; t < TileJ; ++t)
				acc[t] = wasm_v128_load(bias + (j0 + t) * 4);

			for (int i = 0; i < NumChunks; ++i) {
				const v128_t in0 = wasm_v128_load32_splat(in + i * 4);
				const int8_t* wBase = weight + i * OutSize * 4 + j0 * 16;
				for (int t = 0; t < TileJ; ++t)
					dot4U7I8Accum(acc[t], in0, wasm_v128_load(wBase + t * 16));
			}

			for (int t = 0; t < TileJ; t += 4) {
				const v128_t res = pack4I32ToI8<Shift, NoReLU>(acc[t + 0], acc[t + 1], acc[t + 2], acc[t + 3], zero);
				wasm_v128_store(out + (j0 + t) * 4, res);
			}
		}
#endif
	} else {
		alignas(16) int16_t in16[InSize];
		widenI8ToI16<InSize, SignedInput>(in16, in);
		linearI16Crelu<OutSize, InSize, Shift, NoReLU>(out, in16, weight, bias);
	}
}

template <int OutSize, int InSize, int Shift, bool NoReLU>
void linearI16CreluBatch4(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int16_t* in0Ptr,
						  const int16_t* in1Ptr, const int16_t* in2Ptr, const int16_t* in3Ptr,
						  const int8_t weight[OutSize * InSize], const int32_t bias[OutSize]) {
	static_assert(OutSize % 8 == 0 && InSize % 2 == 0);
	constexpr int NumChunks = InSize / 2;
	constexpr int OutBatches = OutSize / 4;
	const v128_t zero = wasm_i32x4_splat(0);

	for (int j0 = 0; j0 < OutBatches; j0 += 2) {
		v128_t a0 = wasm_v128_load(bias + (j0 + 0) * 4);
		v128_t a1 = wasm_v128_load(bias + (j0 + 1) * 4);
		v128_t b0 = a0, b1 = a1;
		v128_t c0 = a0, c1 = a1;
		v128_t d0 = a0, d1 = a1;

		for (int i = 0; i < NumChunks; ++i) {
			const v128_t x0 = wasm_v128_load32_splat(in0Ptr + i * 2);
			const v128_t x1 = wasm_v128_load32_splat(in1Ptr + i * 2);
			const v128_t x2 = wasm_v128_load32_splat(in2Ptr + i * 2);
			const v128_t x3 = wasm_v128_load32_splat(in3Ptr + i * 2);
			const int8_t* wBase = weight + i * OutSize * 2 + j0 * 8;
			const v128_t w0 = wasm_i16x8_load8x8(wBase + 0);
			dot2I16Accum(a0, x0, w0);
			dot2I16Accum(b0, x1, w0);
			dot2I16Accum(c0, x2, w0);
			dot2I16Accum(d0, x3, w0);
			const v128_t w1 = wasm_i16x8_load8x8(wBase + 8);
			dot2I16Accum(a1, x0, w1);
			dot2I16Accum(b1, x1, w1);
			dot2I16Accum(c1, x2, w1);
			dot2I16Accum(d1, x3, w1);
		}

		wasm_v128_store64_lane(out0 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(a0, a1, zero), 0);
		wasm_v128_store64_lane(out1 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(b0, b1, zero), 0);
		wasm_v128_store64_lane(out2 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(c0, c1, zero), 0);
		wasm_v128_store64_lane(out3 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(d0, d1, zero), 0);
	}
}

#if defined(USE_WASM_SIMD_RELAXED)
template <int OutSize, int InSize, int Shift, bool NoReLU>
void linearU7CreluBatch4Relaxed(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int8_t* in0Ptr,
								const int8_t* in1Ptr, const int8_t* in2Ptr, const int8_t* in3Ptr,
								const int8_t weight[OutSize * InSize], const int32_t bias[OutSize]) {
	static_assert(OutSize % 8 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 4;
	const v128_t zero = wasm_i32x4_splat(0);

	for (int j0 = 0; j0 < OutBatches; j0 += 2) {
		v128_t a0 = wasm_v128_load(bias + (j0 + 0) * 4);
		v128_t a1 = wasm_v128_load(bias + (j0 + 1) * 4);
		v128_t b0 = a0, b1 = a1;
		v128_t c0 = a0, c1 = a1;
		v128_t d0 = a0, d1 = a1;

		for (int i = 0; i < NumChunks; ++i) {
			const v128_t x0 = wasm_v128_load32_splat(in0Ptr + i * 4);
			const v128_t x1 = wasm_v128_load32_splat(in1Ptr + i * 4);
			const v128_t x2 = wasm_v128_load32_splat(in2Ptr + i * 4);
			const v128_t x3 = wasm_v128_load32_splat(in3Ptr + i * 4);
			const int8_t* wBase = weight + i * OutSize * 4 + j0 * 16;
			const v128_t w0 = wasm_v128_load(wBase + 0);
			dot4U7I8Accum(a0, x0, w0);
			dot4U7I8Accum(b0, x1, w0);
			dot4U7I8Accum(c0, x2, w0);
			dot4U7I8Accum(d0, x3, w0);
			const v128_t w1 = wasm_v128_load(wBase + 16);
			dot4U7I8Accum(a1, x0, w1);
			dot4U7I8Accum(b1, x1, w1);
			dot4U7I8Accum(c1, x2, w1);
			dot4U7I8Accum(d1, x3, w1);
		}

		wasm_v128_store64_lane(out0 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(a0, a1, zero), 0);
		wasm_v128_store64_lane(out1 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(b0, b1, zero), 0);
		wasm_v128_store64_lane(out2 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(c0, c1, zero), 0);
		wasm_v128_store64_lane(out3 + j0 * 4, pack2I32ToI8Lo64<Shift, NoReLU>(d0, d1, zero), 0);
	}
}
#endif

inline void linearI8Out4(int32_t out[4], const int8_t in[ValueDim], const int8_t weight[4 * ValueDim],
						 const int32_t bias[4]) {
	v128_t s0 = wasm_i32x4_splat(0);
	v128_t s1 = s0, s2 = s0, s3 = s0;
#if defined(USE_WASM_SIMD_RELAXED)
	for (int j = 0; j < ValueDim; j += 16) {
		const v128_t inv = wasm_v128_load(in + j);
		dot4U7I8Accum(s0, inv, wasm_v128_load(weight + 0 * ValueDim + j));
		dot4U7I8Accum(s1, inv, wasm_v128_load(weight + 1 * ValueDim + j));
		dot4U7I8Accum(s2, inv, wasm_v128_load(weight + 2 * ValueDim + j));
		dot4U7I8Accum(s3, inv, wasm_v128_load(weight + 3 * ValueDim + j));
	}
#else
	for (int j = 0; j < ValueDim; j += 8) {
		const v128_t inv = wasm_u16x8_load8x8(in + j);
		dot2I16Accum(s0, inv, wasm_i16x8_load8x8(weight + 0 * ValueDim + j));
		dot2I16Accum(s1, inv, wasm_i16x8_load8x8(weight + 1 * ValueDim + j));
		dot2I16Accum(s2, inv, wasm_i16x8_load8x8(weight + 2 * ValueDim + j));
		dot2I16Accum(s3, inv, wasm_i16x8_load8x8(weight + 3 * ValueDim + j));
	}
#endif
	const v128_t t0 = wasm_i32x4_shuffle(s0, s1, 0, 4, 2, 6);
	const v128_t t1 = wasm_i32x4_shuffle(s0, s1, 1, 5, 3, 7);
	const v128_t t2 = wasm_i32x4_shuffle(s2, s3, 0, 4, 2, 6);
	const v128_t t3 = wasm_i32x4_shuffle(s2, s3, 1, 5, 3, 7);
	const v128_t p01 = wasm_i32x4_add(t0, t1);
	const v128_t p23 = wasm_i32x4_add(t2, t3);
	const v128_t lo = wasm_i32x4_shuffle(p01, p23, 0, 1, 4, 5);
	const v128_t hi = wasm_i32x4_shuffle(p01, p23, 2, 3, 6, 7);
	const v128_t res = wasm_i32x4_add(wasm_i32x4_add(lo, hi), wasm_v128_load(bias));
	wasm_v128_store(out, res);
}

template <int OutSize, int InSize>
void starBlock(int8_t out[OutSize], const int8_t in[InSize], const StarBlockWeight<OutSize, InSize>& w) {
	alignas(16) int8_t up1[OutSize * 2];
	alignas(16) int8_t up2[OutSize * 2];

	if constexpr (useRelaxedDot4<false>()) {
		linearI8Crelu<OutSize * 2, InSize, false, 7, false>(up1, in, w.value_corner_up1.weight,
															w.value_corner_up1.bias);
		linearI8Crelu<OutSize * 2, InSize, false, 7, true>(up2, in, w.value_corner_up2.weight, w.value_corner_up2.bias);
	} else {
		alignas(16) int16_t in16[InSize];
		widenI8ToI16<InSize, false>(in16, in);
		linearI16Crelu<OutSize * 2, InSize, 7, false>(up1, in16, w.value_corner_up1.weight, w.value_corner_up1.bias);
		linearI16Crelu<OutSize * 2, InSize, 7, true>(up2, in16, w.value_corner_up2.weight, w.value_corner_up2.bias);
	}

	alignas(16) int16_t dotsum16[OutSize];
	dot2U7I8ToI16<OutSize>(dotsum16, up1, up2);

	linearI16Crelu<OutSize, OutSize, 7, false>(out, dotsum16, w.value_corner_down.weight, w.value_corner_down.bias);
}

template <int OutSize, int InSize>
void starBlock4(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int8_t* in0, const int8_t* in1,
				const int8_t* in2, const int8_t* in3, const StarBlockWeight<OutSize, InSize>& w) {
	alignas(16) int8_t up1[4][OutSize * 2];
	alignas(16) int8_t up2[4][OutSize * 2];

	if constexpr (useRelaxedDot4<false>()) {
#if defined(USE_WASM_SIMD_RELAXED)
		linearU7CreluBatch4Relaxed<OutSize * 2, InSize, 7, false>(up1[0], up1[1], up1[2], up1[3], in0, in1, in2, in3,
																  w.value_corner_up1.weight, w.value_corner_up1.bias);
		linearU7CreluBatch4Relaxed<OutSize * 2, InSize, 7, true>(up2[0], up2[1], up2[2], up2[3], in0, in1, in2, in3,
																 w.value_corner_up2.weight, w.value_corner_up2.bias);
#endif
	} else {
		alignas(16) int16_t in16[4][InSize];
		widenI8ToI16<InSize, false>(in16[0], in0);
		widenI8ToI16<InSize, false>(in16[1], in1);
		widenI8ToI16<InSize, false>(in16[2], in2);
		widenI8ToI16<InSize, false>(in16[3], in3);
		linearI16CreluBatch4<OutSize * 2, InSize, 7, false>(up1[0], up1[1], up1[2], up1[3], in16[0], in16[1], in16[2],
															in16[3], w.value_corner_up1.weight,
															w.value_corner_up1.bias);
		linearI16CreluBatch4<OutSize * 2, InSize, 7, true>(up2[0], up2[1], up2[2], up2[3], in16[0], in16[1], in16[2],
														   in16[3], w.value_corner_up2.weight, w.value_corner_up2.bias);
	}

	alignas(16) int16_t dotsum16[4][OutSize];
	for (int k = 0; k < 4; ++k)
		dot2U7I8ToI16<OutSize>(dotsum16[k], up1[k], up2[k]);

	linearI16CreluBatch4<OutSize, OutSize, 7, false>(out0, out1, out2, out3, dotsum16[0], dotsum16[1], dotsum16[2],
													 dotsum16[3], w.value_corner_down.weight, w.value_corner_down.bias);
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType& valueSum) {
	for (int off = 0; off < FeatureDim; off += 4) {
		v128_t acc = wasm_v128_load(valueSum.group[0][0].data() + off);
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[0][1].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[0][2].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[1][0].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[1][1].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[1][2].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[2][0].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[2][1].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[2][2].data() + off));
		wasm_v128_store(global + off, acc);
	}
}

NNUE_FORCE_INLINE float scorePolicy16(v128_t a0, v128_t a1, v128_t a2, v128_t a3, const float* outW, float outBias) {
	const v128_t zero = wasm_i32x4_splat(0);
	const v128_t p0 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a0, zero)), wasm_v128_load(outW + 0));
	const v128_t p1 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a1, zero)), wasm_v128_load(outW + 4));
	const v128_t p2 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a2, zero)), wasm_v128_load(outW + 8));
	const v128_t p3 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a3, zero)), wasm_v128_load(outW + 12));
	const v128_t s4 = wasm_f32x4_add(wasm_f32x4_add(p0, p2), wasm_f32x4_add(p1, p3));
	const v128_t hi = wasm_i32x4_shuffle(s4, s4, 2, 3, 2, 3);
	const v128_t pair = wasm_f32x4_add(s4, hi);
	const float sum = wasm_f32x4_extract_lane(pair, 0) + wasm_f32x4_extract_lane(pair, 1);
	return sum + outBias;
}

NNUE_FORCE_INLINE void accumulateConvExt(const Weight& w, int cx, int cy, const v128_t oldS[4], const v128_t newS[4],
										 std::array<int16_t, FeatDWConvDim>* deltaConv) {
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 4; ++b) {
				const v128_t convW = wasm_v128_load(convWeightBase + b * 8);
				const v128_t delta = wasm_i16x8_sub(mulhi16Ext(convW, newS[b]), mulhi16Ext(convW, oldS[b]));
				int16_t* dst = convPtr + b * 8;
				wasm_v128_store(dst, wasm_i16x8_add(wasm_v128_load(dst), delta));
			}
		}
	}
}

#if defined(USE_WASM_SIMD_RELAXED)
__attribute__((noinline, cold)) void accumulateConvExtCold(const Weight& w, int cx, int cy, const v128_t oldS[4],
														   const v128_t newS[4],
														   std::array<int16_t, FeatDWConvDim>* deltaConv) {
	accumulateConvExt(w, cx, cy, oldS, newS, deltaConv);
}

NNUE_FORCE_INLINE void accumulateConv(const Weight& w, int cx, int cy, const v128_t oldS[4], const v128_t newS[4],
									  std::array<int16_t, FeatDWConvDim>* deltaConv) {
	const v128_t anyNeg = wasm_v128_or(wasm_v128_or(wasm_v128_or(oldS[0], newS[0]), wasm_v128_or(oldS[1], newS[1])),
									   wasm_v128_or(wasm_v128_or(oldS[2], newS[2]), wasm_v128_or(oldS[3], newS[3])));
	if (__builtin_expect(wasm_i16x8_bitmask(anyNeg) != 0, 0)) {
		accumulateConvExtCold(w, cx, cy, oldS, newS, deltaConv);
		return;
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 4; ++b) {
				const v128_t convW = wasm_v128_load(convWeightBase + b * 8);
				const v128_t delta =
					wasm_i16x8_sub(mulhi16RelaxedNoMinMin(convW, newS[b]), mulhi16RelaxedNoMinMin(convW, oldS[b]));
				int16_t* dst = convPtr + b * 8;
				wasm_v128_store(dst, wasm_i16x8_add(wasm_v128_load(dst), delta));
			}
		}
	}
}
#else
NNUE_FORCE_INLINE void accumulateConv(const Weight& w, int cx, int cy, const v128_t oldS[4], const v128_t newS[4],
									  std::array<int16_t, FeatDWConvDim>* deltaConv) {
	accumulateConvExt(w, cx, cy, oldS, newS, deltaConv);
}
#endif

} // namespace

const char* isaName() {
#if defined(USE_WASM_SIMD_RELAXED)
	return "WASM_SIMD128+RELAXED native";
#else
	return "WASM_SIMD128 native";
#endif
}

void preprocessWeights(Weight& w) {
	constexpr int U7Chunk = weightChunkSize<false>();
	constexpr int I8Chunk = weightChunkSize<true>();
	for (int bucketIdx = 0; bucketIdx < NumHeadBucket; ++bucketIdx) {
		auto& b = w.buckets[bucketIdx];
		transposeChunks<PolicyDim * 2, FeatureDim, U7Chunk>(b.policy_pwconv_layer_l1.weight);
		transposeDynamicWeightRows<PolicyPWConvDim, PolicyDim, 2, PolicyDim * 2>(b.policy_pwconv_layer_l2.weight,
																				 b.policy_pwconv_layer_l2.bias);
		transposeChunks<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2, U7Chunk>(
			b.policy_pwconv_layer_l2.weight);

		auto prepStar = [](auto& sb) {
			constexpr int Out = ValueDim;
			constexpr int In = sizeof(sb.value_corner_up1.weight) / (Out * 2);
			transposeChunks<Out * 2, In, U7Chunk>(sb.value_corner_up1.weight);
			transposeChunks<Out * 2, In, U7Chunk>(sb.value_corner_up2.weight);
			transposeChunks<Out, Out, I8Chunk>(sb.value_corner_down.weight);
		};
		prepStar(b.value_corner);
		prepStar(b.value_edge);
		prepStar(b.value_center);
		prepStar(b.value_quad);

		transposeChunks<ValueDim, FeatureDim + ValueDim * 4, U7Chunk>(b.value_l1.weight);
		transposeChunks<ValueDim, ValueDim, U7Chunk>(b.value_l2.weight);
	}
}

void accumInit(const Weight& w, const std::array<uint32_t, 4>* indexTable, std::array<int16_t, FeatureDim>* mapSum,
			   std::array<int16_t, FeatDWConvDim>* mapConv, ValueSumType& valueSum0) {
	const v128_t zero = wasm_i32x4_splat(0);
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			for (int b = 0; b < 8; ++b) {
				v128_t sum = zero;
				for (int dir = 0; dir < 4; ++dir) {
					const int m = dir / 2;
					const int cb = w.mapping_index[m][indexTable[innerIdx][dir]];
					sum = wasm_i16x8_add(sum, wasm_v128_load(w.codebook[m][cb] + b * 8));
				}
				wasm_v128_store(ms + b * 8, sum);
			}

			for (int b = 0; b < 4; ++b) {
				const v128_t feat = wasm_i16x8_shl(wasm_i16x8_max(wasm_v128_load(ms + b * 8), zero), 2);
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const v128_t convW = wasm_v128_load(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 8);
						int16_t* dst = mapConv[outerIdx].data() + b * 8;
						wasm_v128_store(dst, wasm_i16x8_add(wasm_v128_load(dst), mulhi16Ext(convW, feat)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 4; b < 8; ++b) {
				const v128_t feat = wasm_i16x8_max(wasm_v128_load(ms + b * 8), zero);
				const int off0 = (2 * b + 0) * 4;
				const int off1 = (2 * b + 1) * 4;
				wasm_v128_store(vGroup + off0,
								wasm_i32x4_add(wasm_v128_load(vGroup + off0), wasm_i32x4_extend_low_i16x8(feat)));
				wasm_v128_store(vGroup + off1,
								wasm_i32x4_add(wasm_v128_load(vGroup + off1), wasm_i32x4_extend_high_i16x8(feat)));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 0; b < 4; ++b) {
				const v128_t feat = wasm_i16x8_max(wasm_v128_load(mapConv[outerIdx].data() + b * 8), zero);
				const int off0 = (2 * b + 0) * 4;
				const int off1 = (2 * b + 1) * 4;
				wasm_v128_store(vGroup + off0,
								wasm_i32x4_add(wasm_v128_load(vGroup + off0), wasm_i32x4_extend_low_i16x8(feat)));
				wasm_v128_store(vGroup + off1,
								wasm_i32x4_add(wasm_v128_load(vGroup + off1), wasm_i32x4_extend_high_i16x8(feat)));
			}
		}
	}
}

void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerNewCb[4], const OnePointChange* changes, int changeCount,
					   std::array<int16_t, FeatureDim>* mapSum, std::array<int16_t, FeatDWConvDim>* deltaConv,
					   const ValueSumType& valueSumOld, ValueSumType& valueSumNew) {
	const v128_t zero = wasm_i32x4_splat(0);
	std::memcpy(&valueSumNew, &valueSumOld, sizeof(ValueSumType));

	{
		v128_t oldS[4], newS[4];
		const int16_t* oldRow = mapSum[centerOldIdx].data();
		int16_t* newRow = mapSum[centerNewIdx].data();
		const int16_t* cb0 = w.codebook[0][centerNewCb[0]];
		const int16_t* cb1 = w.codebook[0][centerNewCb[1]];
		const int16_t* cb2 = w.codebook[1][centerNewCb[2]];
		const int16_t* cb3 = w.codebook[1][centerNewCb[3]];
		for (int b = 0; b < 4; ++b) {
			const int off = b * 8;
			const v128_t oldV = wasm_v128_load(oldRow + off);
			const v128_t sum01 = wasm_i16x8_add(wasm_v128_load(cb0 + off), wasm_v128_load(cb1 + off));
			const v128_t sum23 = wasm_i16x8_add(wasm_v128_load(cb2 + off), wasm_v128_load(cb3 + off));
			const v128_t cur = wasm_i16x8_add(sum01, sum23);
			wasm_v128_store(newRow + off, cur);
			oldS[b] = wasm_i16x8_shl(wasm_i16x8_max(oldV, zero), 2);
			newS[b] = wasm_i16x8_shl(wasm_i16x8_max(cur, zero), 2);
		}
		int32_t* vGroup = valueSumNew.group[GroupIndex15[centerY]][GroupIndex15[centerX]].data();
		for (int b = 4; b < 8; ++b) {
			const int off = b * 8;
			const v128_t oldV = wasm_v128_load(oldRow + off);
			const v128_t sum01 = wasm_i16x8_add(wasm_v128_load(cb0 + off), wasm_v128_load(cb1 + off));
			const v128_t sum23 = wasm_i16x8_add(wasm_v128_load(cb2 + off), wasm_v128_load(cb3 + off));
			const v128_t cur = wasm_i16x8_add(sum01, sum23);
			wasm_v128_store(newRow + off, cur);
			const v128_t diff = wasm_i16x8_sub(wasm_i16x8_max(cur, zero), wasm_i16x8_max(oldV, zero));
			const int off0 = (2 * b + 0) * 4;
			const int off1 = (2 * b + 1) * 4;
			wasm_v128_store(vGroup + off0,
							wasm_i32x4_add(wasm_v128_load(vGroup + off0), wasm_i32x4_extend_low_i16x8(diff)));
			wasm_v128_store(vGroup + off1,
							wasm_i32x4_add(wasm_v128_load(vGroup + off1), wasm_i32x4_extend_high_i16x8(diff)));
		}
		accumulateConv(w, centerX, centerY, oldS, newS, deltaConv);
	}

	for (int i = 0; i < changeCount; ++i) {
		const OnePointChange& c = changes[i];
		v128_t oldS[4], newS[4];
		const int16_t* oldRow = mapSum[c.oldMapIdx].data();
		int16_t* newRow = mapSum[c.newMapIdx].data();
		const int16_t* oldCb = w.codebook[c.mappingIdx][c.oldCodebookIdx];
		const int16_t* newCb = w.codebook[c.mappingIdx][c.newCodebookIdx];
		for (int b = 0; b < 4; ++b) {
			const int off = b * 8;
			const v128_t oldV = wasm_v128_load(oldRow + off);
			const v128_t newV =
				wasm_i16x8_add(wasm_i16x8_sub(oldV, wasm_v128_load(oldCb + off)), wasm_v128_load(newCb + off));
			wasm_v128_store(newRow + off, newV);
			oldS[b] = wasm_i16x8_shl(wasm_i16x8_max(oldV, zero), 2);
			newS[b] = wasm_i16x8_shl(wasm_i16x8_max(newV, zero), 2);
		}
		int32_t* vGroup = valueSumNew.group[GroupIndex15[c.y]][GroupIndex15[c.x]].data();
		for (int b = 4; b < 8; ++b) {
			const int off = b * 8;
			const v128_t oldV = wasm_v128_load(oldRow + off);
			const v128_t newV =
				wasm_i16x8_add(wasm_i16x8_sub(oldV, wasm_v128_load(oldCb + off)), wasm_v128_load(newCb + off));
			wasm_v128_store(newRow + off, newV);
			const v128_t diff = wasm_i16x8_sub(wasm_i16x8_max(newV, zero), wasm_i16x8_max(oldV, zero));
			const int off0 = (2 * b + 0) * 4;
			const int off1 = (2 * b + 1) * 4;
			wasm_v128_store(vGroup + off0,
							wasm_i32x4_add(wasm_v128_load(vGroup + off0), wasm_i32x4_extend_low_i16x8(diff)));
			wasm_v128_store(vGroup + off1,
							wasm_i32x4_add(wasm_v128_load(vGroup + off1), wasm_i32x4_extend_high_i16x8(diff)));
		}
		accumulateConv(w, c.x, c.y, oldS, newS, deltaConv);
	}
}

int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	const v128_t zero = wasm_i32x4_splat(0);

	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;

		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		v128_t acc[8];
		for (int t = 0; t < 8; ++t)
			acc[t] = wasm_v128_load(vGroup + t * 4);

		const int baseOuter = GroupBaseOuter[g];
		while (mask) {
			const int bit = std::countr_zero(mask);
			mask &= mask - 1;
			const int outerIdx = baseOuter + GroupBitToOuterOff[bit];
			const int oldMapConvIdx = prevOuterTbl[outerIdx];
			curOuterTbl[outerIdx] = static_cast<uint16_t>(newMapConvIdx);
			const int16_t* oldRow = mapConv[oldMapConvIdx].data();
			int16_t* delRow = deltaConv[outerIdx].data();
			int16_t* newRow = mapConv[newMapConvIdx].data();
			for (int b = 0; b < 4; ++b) {
				const int off = b * 8;
				const v128_t oldF = wasm_v128_load(oldRow + off);
				const v128_t delF = wasm_v128_load(delRow + off);
				wasm_v128_store(delRow + off, zero);
				const v128_t newF = wasm_i16x8_add(oldF, delF);
				wasm_v128_store(newRow + off, newF);
				const v128_t df = wasm_i16x8_sub(wasm_i16x8_max(newF, zero), wasm_i16x8_max(oldF, zero));
				acc[2 * b + 0] = wasm_i32x4_add(acc[2 * b + 0], wasm_i32x4_extend_low_i16x8(df));
				acc[2 * b + 1] = wasm_i32x4_add(acc[2 * b + 1], wasm_i32x4_extend_high_i16x8(df));
			}
			++newMapConvIdx;
		}

		for (int t = 0; t < 8; ++t)
			wasm_v128_store(vGroup + t * 4, acc[t]);
	}
	return newMapConvIdx;
}

std::tuple<float, float, float> evalValueHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket) {
	alignas(16) int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	alignas(16) int8_t layer0[FeatureDim + ValueDim * 4];
	creluI32ToI8<FeatureDim, 8, true>(layer0, globalSum);

	alignas(16) int8_t group0[ValueGroupGrid][ValueGroupGrid][FeatureDim];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8<FeatureDim, 5, true>(group0[i][j], valueSum.group[i][j].data());

	alignas(16) int8_t group1[ValueGroupGrid][ValueGroupGrid][ValueDim];
	starBlock4<ValueDim, FeatureDim>(group1[0][0], group1[0][2], group1[2][0], group1[2][2], group0[0][0], group0[0][2],
									 group0[2][0], group0[2][2], bucket.value_corner);
	starBlock4<ValueDim, FeatureDim>(group1[0][1], group1[1][0], group1[1][2], group1[2][1], group0[0][1], group0[1][0],
									 group0[1][2], group0[2][1], bucket.value_edge);
	starBlock<ValueDim, FeatureDim>(group1[1][1], group0[1][1], bucket.value_center);

	alignas(16) int8_t group2[2][2][ValueDim];
	for (int off = 0; off < ValueDim; off += 16) {
		const v128_t v00 = wasm_v128_load(group1[0][0] + off);
		const v128_t v01 = wasm_v128_load(group1[0][1] + off);
		const v128_t v02 = wasm_v128_load(group1[0][2] + off);
		const v128_t v10 = wasm_v128_load(group1[1][0] + off);
		const v128_t v11 = wasm_v128_load(group1[1][1] + off);
		const v128_t v12 = wasm_v128_load(group1[1][2] + off);
		const v128_t v20 = wasm_v128_load(group1[2][0] + off);
		const v128_t v21 = wasm_v128_load(group1[2][1] + off);
		const v128_t v22 = wasm_v128_load(group1[2][2] + off);

		const v128_t a01 = wasm_u8x16_avgr(v00, v01);
		const v128_t a11 = wasm_u8x16_avgr(v10, v11);
		const v128_t b01 = wasm_u8x16_avgr(v01, v02);
		const v128_t b11 = wasm_u8x16_avgr(v11, v12);
		wasm_v128_store(group2[0][0] + off, wasm_u8x16_avgr(a01, a11));
		wasm_v128_store(group2[0][1] + off, wasm_u8x16_avgr(b01, b11));
		wasm_v128_store(group2[1][0] + off, wasm_u8x16_avgr(a11, wasm_u8x16_avgr(v20, v21)));
		wasm_v128_store(group2[1][1] + off, wasm_u8x16_avgr(b11, wasm_u8x16_avgr(v21, v22)));
	}

	starBlock4<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim, layer0 + FeatureDim + 1 * ValueDim,
								   layer0 + FeatureDim + 2 * ValueDim, layer0 + FeatureDim + 3 * ValueDim, group2[0][0],
								   group2[0][1], group2[1][0], group2[1][1], bucket.value_quad);

	alignas(16) int8_t layer1[ValueDim];
	linearI8Crelu<ValueDim, FeatureDim + ValueDim * 4, false, 7, false>(layer1, layer0, bucket.value_l1.weight,
																		bucket.value_l1.bias);

	alignas(16) int8_t layer2[ValueDim];
	linearI8Crelu<ValueDim, ValueDim, false, 7, false>(layer2, layer1, bucket.value_l2.weight, bucket.value_l2.bias);

	alignas(16) int32_t layer3i32[4];
	linearI8Out4(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

void evalPolicyHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket,
					const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
					const int* candidates, int count, float* scores) {
	alignas(16) int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	alignas(16) int8_t layer0[FeatureDim];
	creluI32ToI8<FeatureDim, 8, true>(layer0, globalSum);

	alignas(16) int8_t layer1[PolicyDim * 2];
	linearI8Crelu<PolicyDim * 2, FeatureDim, false, 7, false>(layer1, layer0, bucket.policy_pwconv_layer_l1.weight,
															  bucket.policy_pwconv_layer_l1.bias);

	constexpr int DynWSize = PolicyPWConvDim * PolicyDim;
	constexpr int TotalOut = DynWSize + PolicyPWConvDim;
	constexpr int InDim = PolicyDim * 2;
	constexpr bool Relaxed4 = useRelaxedDot4<false>();
	constexpr int Chunk = weightChunkSize<false>();
	constexpr int NumChunks = InDim / Chunk;
	alignas(16) int16_t pwconvW[DynWSize];
	alignas(16) int32_t pwBias[PolicyPWConvDim];
	const int8_t* l2W = bucket.policy_pwconv_layer_l2.weight;
	const int32_t* l2B = bucket.policy_pwconv_layer_l2.bias;

	alignas(16) int16_t layer1_i16[InDim];
	if constexpr (!Relaxed4)
		widenI8ToI16<InDim, false>(layer1_i16, layer1);

	for (int j0 = 0; j0 < DynWSize / 4; j0 += 8) {
		v128_t acc[8];
		for (int t = 0; t < 8; ++t)
			acc[t] = wasm_v128_load(l2B + (j0 + t) * 4);
		for (int i = 0; i < NumChunks; ++i) {
			if constexpr (Relaxed4) {
#if defined(USE_WASM_SIMD_RELAXED)
				const v128_t in0 = wasm_v128_load32_splat(layer1 + i * 4);
				const int8_t* wBase = l2W + i * TotalOut * 4 + j0 * 16;
				for (int t = 0; t < 8; ++t)
					dot4U7I8Accum(acc[t], in0, wasm_v128_load(wBase + t * 16));
#endif
			} else {
				const v128_t in0 = wasm_v128_load32_splat(layer1_i16 + i * 2);
				const int8_t* wBase = l2W + i * TotalOut * 2 + j0 * 8;
				for (int t = 0; t < 8; ++t)
					dot2I16Accum(acc[t], in0, wasm_i16x8_load8x8(wBase + t * 8));
			}
		}
		for (int t = 0; t < 8; t += 2)
			wasm_v128_store(pwconvW + (j0 + t) * 4, wasm_i16x8_narrow_i32x4(acc[t], acc[t + 1]));
	}
	{
		constexpr int j0 = DynWSize / 4;
		v128_t acc[4];
		for (int t = 0; t < 4; ++t)
			acc[t] = wasm_v128_load(l2B + (j0 + t) * 4);
		for (int i = 0; i < NumChunks; ++i) {
			if constexpr (Relaxed4) {
#if defined(USE_WASM_SIMD_RELAXED)
				const v128_t in0 = wasm_v128_load32_splat(layer1 + i * 4);
				const int8_t* wBase = l2W + i * TotalOut * 4 + j0 * 16;
				for (int t = 0; t < 4; ++t)
					dot4U7I8Accum(acc[t], in0, wasm_v128_load(wBase + t * 16));
#endif
			} else {
				const v128_t in0 = wasm_v128_load32_splat(layer1_i16 + i * 2);
				const int8_t* wBase = l2W + i * TotalOut * 2 + j0 * 8;
				for (int t = 0; t < 4; ++t)
					dot2I16Accum(acc[t], in0, wasm_i16x8_load8x8(wBase + t * 8));
			}
		}
		for (int t = 0; t < 4; ++t)
			wasm_v128_store(pwBias + t * 4, wasm_i32x4_shl(acc[t], 7));
	}

	const float* outW = bucket.policy_output_weight;
	const float outBias = bucket.policy_output_bias;
	const v128_t zero = wasm_i32x4_splat(0);

	int i = 0;
	for (; i + 1 < count; i += 2) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 1]]]].data();

		v128_t a00 = wasm_v128_load(pwBias + 0);
		v128_t a01 = wasm_v128_load(pwBias + 4);
		v128_t a02 = wasm_v128_load(pwBias + 8);
		v128_t a03 = wasm_v128_load(pwBias + 12);
		v128_t a10 = a00, a11 = a01, a12 = a02, a13 = a03;
		for (int c = 0; c < PolicyDim / 2; ++c) {
			const v128_t in0 = wasm_i16x8_max(wasm_v128_load32_splat(p0 + c * 2), zero);
			const v128_t in1 = wasm_i16x8_max(wasm_v128_load32_splat(p1 + c * 2), zero);
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			const v128_t w0 = wasm_v128_load(wBase + 0);
			dot2I16Accum(a00, in0, w0);
			dot2I16Accum(a10, in1, w0);
			const v128_t w1 = wasm_v128_load(wBase + 8);
			dot2I16Accum(a01, in0, w1);
			dot2I16Accum(a11, in1, w1);
			const v128_t w2 = wasm_v128_load(wBase + 16);
			dot2I16Accum(a02, in0, w2);
			dot2I16Accum(a12, in1, w2);
			const v128_t w3 = wasm_v128_load(wBase + 24);
			dot2I16Accum(a03, in0, w3);
			dot2I16Accum(a13, in1, w3);
		}
		scores[i + 0] = scorePolicy16(a00, a01, a02, a03, outW, outBias);
		scores[i + 1] = scorePolicy16(a10, a11, a12, a13, outW, outBias);
	}
	if (i < count) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i]]]].data();
		v128_t a0 = wasm_v128_load(pwBias + 0);
		v128_t a1 = wasm_v128_load(pwBias + 4);
		v128_t a2 = wasm_v128_load(pwBias + 8);
		v128_t a3 = wasm_v128_load(pwBias + 12);
		for (int c = 0; c < PolicyDim / 2; ++c) {
			const v128_t in0 = wasm_i16x8_max(wasm_v128_load32_splat(p0 + c * 2), zero);
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			dot2I16Accum(a0, in0, wasm_v128_load(wBase + 0));
			dot2I16Accum(a1, in0, wasm_v128_load(wBase + 8));
			dot2I16Accum(a2, in0, wasm_v128_load(wBase + 16));
			dot2I16Accum(a3, in0, wasm_v128_load(wBase + 24));
		}
		scores[i] = scorePolicy16(a0, a1, a2, a3, outW, outBias);
	}
}

namespace {

template <int F> inline void sumMix10ValueGroups(int32_t global[F], const mix10::ValueSumType<F>& valueSum) {
	for (int off = 0; off < F; off += 4) {
		v128_t acc = wasm_v128_load(valueSum.group[0][0].data() + off);
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[0][1].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[0][2].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[1][0].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[1][1].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[1][2].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[2][0].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[2][1].data() + off));
		acc = wasm_i32x4_add(acc, wasm_v128_load(valueSum.group[2][2].data() + off));
		wasm_v128_store(global + off, acc);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U8I8Wasm(int8_t out[OutSize], const int8_t u8[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 16 == 0);
	for (int i = 0; i < OutSize; i += 16) {
		const v128_t s0 = wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(u8 + 2 * i + 0), wasm_i16x8_load8x8(i8 + 2 * i + 0));
		const v128_t s1 = wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(u8 + 2 * i + 8), wasm_i16x8_load8x8(i8 + 2 * i + 8));
		const v128_t s2 =
			wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(u8 + 2 * i + 16), wasm_i16x8_load8x8(i8 + 2 * i + 16));
		const v128_t s3 =
			wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(u8 + 2 * i + 24), wasm_i16x8_load8x8(i8 + 2 * i + 24));
		const v128_t d0 = wasm_i16x8_shr(wasm_i16x8_narrow_i32x4(s0, s1), 7);
		const v128_t d1 = wasm_i16x8_shr(wasm_i16x8_narrow_i32x4(s2, s3), 7);
		wasm_v128_store(out + i, wasm_i8x16_narrow_i16x8(d0, d1));
	}
}

template <int F>
NNUE_FORCE_INLINE void
accumulateMix10ConvAndValue(const mix10::Weight<F>& w, int cx, int cy, v128_t oldFeats[F / 8], v128_t newFeats[F / 8],
							std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
	constexpr int NumVecs = F / 8;
	for (int b = 0; b < 4; ++b) {
		oldFeats[b] = wasm_i16x8_shl(oldFeats[b], 2);
		newFeats[b] = wasm_i16x8_shl(newFeats[b], 2);
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 4; ++b) {
				const v128_t convW = wasm_v128_load(convWeightBase + b * 8);
				const v128_t delta = wasm_i16x8_sub(mulhi16Ext(convW, newFeats[b]), mulhi16Ext(convW, oldFeats[b]));
				wasm_v128_store(convPtr + b * 8, wasm_i16x8_add(wasm_v128_load(convPtr + b * 8), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 4; b < NumVecs; ++b) {
		const v128_t diff = wasm_i16x8_sub(newFeats[b], oldFeats[b]);
		wasm_v128_store(vGroup + (2 * b + 0) * 4,
						wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 0) * 4), wasm_i32x4_extend_low_i16x8(diff)));
		wasm_v128_store(vGroup + (2 * b + 1) * 4,
						wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 1) * 4), wasm_i32x4_extend_high_i16x8(diff)));
	}
}

template <int F>
inline void updateMix10SharedSmall(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket) {
	if (valueSum.small_valid)
		return;

	alignas(16) int32_t globalSum[F];
	sumMix10ValueGroups<F>(globalSum, valueSum);

	alignas(16) int8_t layer0[F];
	creluI32ToI8<F, 8, true>(layer0, globalSum);

	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8Crelu<mix10::ValueDim, F, false, 7, false>(layer1, layer0, bucket.value_small_l1.weight,
													   bucket.value_small_l1.bias);
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(
		valueSum.small_value_feature.data(), layer1, bucket.value_small_l2.weight, bucket.value_small_l2.bias);
	valueSum.small_valid = true;
}

template <int F>
inline void updateMix10SharedLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket) {
	if (valueSum.large_valid)
		return;

	updateMix10SharedSmall<F>(valueSum, bucket);

	alignas(16) int8_t group0In[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8<F, 5, true>(group0In[i][j], valueSum.group[i][j].data());

	alignas(16) int8_t gate[F * 2];
	linearI8Crelu<F * 2, mix10::ValueDim, false, 7, true>(gate, valueSum.small_value_feature.data(),
														  bucket.value_gate.weight, bucket.value_gate.bias);

	alignas(16) int8_t group0[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i) {
		for (int j = 0; j < ValueGroupGrid; ++j) {
			dot2U8I8Wasm<F / 2>(group0[i][j], group0In[i][j], gate);
			dot2U8I8Wasm<F / 2>(group0[i][j] + F / 2, group0In[i][j], gate + F);
		}
	}

	alignas(16) int8_t group1[ValueGroupGrid][ValueGroupGrid][mix10::ValueDim];
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[0][0], group0[0][0], bucket.value_corner.weight,
													  bucket.value_corner.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[0][2], group0[0][2], bucket.value_corner.weight,
													  bucket.value_corner.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[2][0], group0[2][0], bucket.value_corner.weight,
													  bucket.value_corner.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[2][2], group0[2][2], bucket.value_corner.weight,
													  bucket.value_corner.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[0][1], group0[0][1], bucket.value_edge.weight,
													  bucket.value_edge.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[1][0], group0[1][0], bucket.value_edge.weight,
													  bucket.value_edge.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[1][2], group0[1][2], bucket.value_edge.weight,
													  bucket.value_edge.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[2][1], group0[2][1], bucket.value_edge.weight,
													  bucket.value_edge.bias);
	linearI8Crelu<mix10::ValueDim, F, true, 7, false>(group1[1][1], group0[1][1], bucket.value_center.weight,
													  bucket.value_center.bias);

	alignas(16) int8_t group2[2][2][mix10::ValueDim];
	for (int off = 0; off < mix10::ValueDim; off += 16) {
		const v128_t v00 = wasm_v128_load(group1[0][0] + off);
		const v128_t v01 = wasm_v128_load(group1[0][1] + off);
		const v128_t v02 = wasm_v128_load(group1[0][2] + off);
		const v128_t v10 = wasm_v128_load(group1[1][0] + off);
		const v128_t v11 = wasm_v128_load(group1[1][1] + off);
		const v128_t v12 = wasm_v128_load(group1[1][2] + off);
		const v128_t v20 = wasm_v128_load(group1[2][0] + off);
		const v128_t v21 = wasm_v128_load(group1[2][1] + off);
		const v128_t v22 = wasm_v128_load(group1[2][2] + off);

		const v128_t a01 = wasm_u8x16_avgr(v00, v01);
		const v128_t a11 = wasm_u8x16_avgr(v10, v11);
		const v128_t b01 = wasm_u8x16_avgr(v01, v02);
		const v128_t b11 = wasm_u8x16_avgr(v11, v12);
		wasm_v128_store(group2[0][0] + off, wasm_u8x16_avgr(a01, a11));
		wasm_v128_store(group2[0][1] + off, wasm_u8x16_avgr(b01, b11));
		wasm_v128_store(group2[1][0] + off, wasm_u8x16_avgr(a11, wasm_u8x16_avgr(v20, v21)));
		wasm_v128_store(group2[1][1] + off, wasm_u8x16_avgr(b11, wasm_u8x16_avgr(v21, v22)));
	}

	alignas(16) int8_t layer0[mix10::ValueDim * 5];
	std::memcpy(layer0, valueSum.small_value_feature.data(), mix10::ValueDim);
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(layer0 + 1 * mix10::ValueDim, group2[0][0],
																	 bucket.value_quad.weight, bucket.value_quad.bias);
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(layer0 + 2 * mix10::ValueDim, group2[0][1],
																	 bucket.value_quad.weight, bucket.value_quad.bias);
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(layer0 + 3 * mix10::ValueDim, group2[1][0],
																	 bucket.value_quad.weight, bucket.value_quad.bias);
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(layer0 + 4 * mix10::ValueDim, group2[1][1],
																	 bucket.value_quad.weight, bucket.value_quad.bias);

	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim * 5, false, 7, false>(layer1, layer0, bucket.value_l1.weight,
																		 bucket.value_l1.bias);
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(valueSum.large_value_feature.data(), layer1,
																	 bucket.value_l2.weight, bucket.value_l2.bias);
	valueSum.large_valid = true;
}

template <int DynOut, int DynIn>
void computeMix10DynamicWeightsWasm(int16_t pwW[DynOut * DynIn], int32_t pwB[DynOut],
									const int8_t layer1[mix10::ValueDim],
									const FCWeight<DynOut*(DynIn + 1), mix10::ValueDim>& fc) {
	constexpr int DynWSize = DynOut * DynIn;
	constexpr int TotalOut = DynWSize + DynOut;
	constexpr int InDim = mix10::ValueDim;
	constexpr bool Relaxed4 = useRelaxedDot4<false>();
	constexpr int Chunk = weightChunkSize<false>();
	constexpr int NumChunks = InDim / Chunk;

	alignas(16) int16_t layer1_i16[InDim];
	if constexpr (!Relaxed4)
		widenI8ToI16<InDim, false>(layer1_i16, layer1);

	for (int j0 = 0; j0 < DynWSize / 4; j0 += 8) {
		v128_t acc[8];
		for (int t = 0; t < 8; ++t)
			acc[t] = wasm_v128_load(fc.bias + (j0 + t) * 4);
		for (int i = 0; i < NumChunks; ++i) {
			if constexpr (Relaxed4) {
#if defined(USE_WASM_SIMD_RELAXED)
				const v128_t in0 = wasm_v128_load32_splat(layer1 + i * 4);
				const int8_t* wBase = fc.weight + i * TotalOut * 4 + j0 * 16;
				for (int t = 0; t < 8; ++t)
					dot4U7I8Accum(acc[t], in0, wasm_v128_load(wBase + t * 16));
#endif
			} else {
				const v128_t in0 = wasm_v128_load32_splat(layer1_i16 + i * 2);
				const int8_t* wBase = fc.weight + i * TotalOut * 2 + j0 * 8;
				for (int t = 0; t < 8; ++t)
					dot2I16Accum(acc[t], in0, wasm_i16x8_load8x8(wBase + t * 8));
			}
		}
		for (int t = 0; t < 8; t += 2)
			wasm_v128_store(pwW + (j0 + t) * 4, wasm_i16x8_narrow_i32x4(acc[t], acc[t + 1]));
	}
	{
		constexpr int j0 = DynWSize / 4;
		v128_t acc[4];
		for (int t = 0; t < 4; ++t)
			acc[t] = wasm_v128_load(fc.bias + (j0 + t) * 4);
		for (int i = 0; i < NumChunks; ++i) {
			if constexpr (Relaxed4) {
#if defined(USE_WASM_SIMD_RELAXED)
				const v128_t in0 = wasm_v128_load32_splat(layer1 + i * 4);
				const int8_t* wBase = fc.weight + i * TotalOut * 4 + j0 * 16;
				for (int t = 0; t < 4; ++t)
					dot4U7I8Accum(acc[t], in0, wasm_v128_load(wBase + t * 16));
#endif
			} else {
				const v128_t in0 = wasm_v128_load32_splat(layer1_i16 + i * 2);
				const int8_t* wBase = fc.weight + i * TotalOut * 2 + j0 * 8;
				for (int t = 0; t < 4; ++t)
					dot2I16Accum(acc[t], in0, wasm_i16x8_load8x8(wBase + t * 8));
			}
		}
		for (int t = 0; t < 4; ++t)
			wasm_v128_store(pwB + t * 4, wasm_i32x4_shl(acc[t], 7));
	}
}

} // namespace

template <int F> void preprocessMix10Weights(mix10::Weight<F>& w) {
	constexpr int U7Chunk = weightChunkSize<false>();
	constexpr int I8Chunk = weightChunkSize<true>();
	for (int bucketIdx = 0; bucketIdx < mix10::NumHeadBucket; ++bucketIdx) {
		auto& b = w.buckets[bucketIdx];

		transposeChunks<mix10::ValueDim, mix10::ValueDim, U7Chunk>(b.policy_small_pwconv_weight_1.weight);
		transposeDynamicWeightRows<mix10::PolicySOutDim, mix10::PolicySInDim, 2, mix10::ValueDim>(
			b.policy_small_pwconv_weight_2.weight, b.policy_small_pwconv_weight_2.bias);
		transposeChunks<mix10::PolicySOutDim*(mix10::PolicySInDim + 1), mix10::ValueDim, U7Chunk>(
			b.policy_small_pwconv_weight_2.weight);

		transposeChunks<mix10::ValueDim, mix10::ValueDim, U7Chunk>(b.policy_large_pwconv_weight_0.weight);
		transposeDynamicWeightRows<mix10::PolicyLMidDim, mix10::PolicyLInDim, 2, mix10::ValueDim>(
			b.policy_large_pwconv_weight_1.weight, b.policy_large_pwconv_weight_1.bias);
		transposeChunks<mix10::PolicyLMidDim*(mix10::PolicyLInDim + 1), mix10::ValueDim, U7Chunk>(
			b.policy_large_pwconv_weight_1.weight);

		transposeDynamicWeightRows<mix10::PolicyLOutDim, mix10::PolicyLMidDim, 2, mix10::ValueDim>(
			b.policy_large_pwconv_weight_2.weight, b.policy_large_pwconv_weight_2.bias);
		transposeChunks<mix10::PolicyLOutDim*(mix10::PolicyLMidDim + 1), mix10::ValueDim, U7Chunk>(
			b.policy_large_pwconv_weight_2.weight);

		transposeChunks<mix10::ValueDim, F, U7Chunk>(b.value_small_l1.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, U7Chunk>(b.value_small_l2.weight);

		transposeChunks<F * 2, mix10::ValueDim, U7Chunk>(b.value_gate.weight);
		transposeChunks<mix10::ValueDim, F, I8Chunk>(b.value_corner.weight);
		transposeChunks<mix10::ValueDim, F, I8Chunk>(b.value_edge.weight);
		transposeChunks<mix10::ValueDim, F, I8Chunk>(b.value_center.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, U7Chunk>(b.value_quad.weight);

		transposeChunks<mix10::ValueDim, mix10::ValueDim * 5, U7Chunk>(b.value_l1.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, U7Chunk>(b.value_l2.weight);
	}
}

template <int F>
void mix10AccumInit(const mix10::Weight<F>& w, const std::array<uint32_t, 4>* indexTable,
					std::array<int16_t, F>* mapSum, std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
					mix10::ValueSumType<F>& valueSum0) {
	constexpr int NumVecs = F / 8;
	const v128_t zero = wasm_i32x4_splat(0);
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			const int16_t* r0 = w.rowPtr(0, w.rowIndex(0, indexTable[innerIdx][0]));
			const int16_t* r1 = w.rowPtr(0, w.rowIndex(0, indexTable[innerIdx][1]));
			const int16_t* r2 = w.rowPtr(1, w.rowIndex(1, indexTable[innerIdx][2]));
			const int16_t* r3 = w.rowPtr(1, w.rowIndex(1, indexTable[innerIdx][3]));

			v128_t feat[NumVecs];
			for (int b = 0; b < NumVecs; ++b) {
				v128_t s = wasm_i16x8_add(wasm_v128_load(r0 + b * 8), wasm_v128_load(r1 + b * 8));
				v128_t t = wasm_i16x8_add(wasm_v128_load(r2 + b * 8), wasm_v128_load(r3 + b * 8));
				s = wasm_i16x8_add(s, t);
				wasm_v128_store(ms + b * 8, s);
				feat[b] = wasm_i16x8_max(s, zero);
			}

			for (int b = 0; b < 4; ++b) {
				const v128_t convIn = wasm_i16x8_shl(feat[b], 2);
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const v128_t convW = wasm_v128_load(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 8);
						int16_t* dst = mapConv[outerIdx].data() + b * 8;
						wasm_v128_store(dst, wasm_i16x8_add(wasm_v128_load(dst), mulhi16Ext(convW, convIn)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 4; b < NumVecs; ++b) {
				wasm_v128_store(vGroup + (2 * b + 0) * 4, wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 0) * 4),
																		 wasm_i32x4_extend_low_i16x8(feat[b])));
				wasm_v128_store(vGroup + (2 * b + 1) * 4, wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 1) * 4),
																		 wasm_i32x4_extend_high_i16x8(feat[b])));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const int16_t* mc = mapConv[outerIdx].data();
			for (int b = 0; b < 4; ++b) {
				const v128_t r = wasm_i16x8_max(wasm_v128_load(mc + b * 8), zero);
				wasm_v128_store(vGroup + (2 * b + 0) * 4, wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 0) * 4),
																		 wasm_i32x4_extend_low_i16x8(r)));
				wasm_v128_store(vGroup + (2 * b + 1) * 4, wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 1) * 4),
																		 wasm_i32x4_extend_high_i16x8(r)));
			}
		}
	}
}

template <int F>
void mix10AccumApplyChanges(const mix10::Weight<F>& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
							const uint32_t centerOldRow[4], const uint32_t centerNewRow[4],
							const mix10::OnePointChange* changes, int changeCount, std::array<int16_t, F>* mapSum,
							std::array<int16_t, mix10::FeatDWConvDim>* deltaConv,
							const mix10::ValueSumType<F>& valueSumOld, mix10::ValueSumType<F>& valueSumNew) {
	constexpr int NumVecs = F / 8;
	const v128_t zero = wasm_i32x4_splat(0);
	std::memcpy(valueSumNew.group, valueSumOld.group, sizeof(valueSumNew.group));
	valueSumNew.small_valid = false;
	valueSumNew.large_valid = false;

	{
		v128_t oldFeats[NumVecs];
		v128_t newFeats[NumVecs];
		const int16_t* oldSrc = mapSum[centerOldIdx].data();
		int16_t* newDst = mapSum[centerNewIdx].data();
		for (int b = 0; b < NumVecs; ++b) {
			const v128_t oldV = wasm_v128_load(oldSrc + b * 8);
			v128_t cur = oldV;
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldRow[dir] != centerNewRow[dir]) {
					const int m = dir / 2;
					cur = wasm_i16x8_add(wasm_i16x8_sub(cur, wasm_v128_load(w.rowPtr(m, centerOldRow[dir]) + b * 8)),
										 wasm_v128_load(w.rowPtr(m, centerNewRow[dir]) + b * 8));
				}
			}
			wasm_v128_store(newDst + b * 8, cur);
			oldFeats[b] = wasm_i16x8_max(oldV, zero);
			newFeats[b] = wasm_i16x8_max(cur, zero);
		}
		accumulateMix10ConvAndValue<F>(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	for (int i = 0; i < changeCount; ++i) {
		const mix10::OnePointChange& ch = changes[i];
		const int16_t* oldRow = w.rowPtr(ch.mappingIdx, ch.oldRowIdx);
		const int16_t* newRow = w.rowPtr(ch.mappingIdx, ch.newRowIdx);
		const int16_t* oldSrc = mapSum[ch.oldMapIdx].data();
		int16_t* newDst = mapSum[ch.newMapIdx].data();
		v128_t oldFeats[NumVecs];
		v128_t newFeats[NumVecs];
		for (int b = 0; b < NumVecs; ++b) {
			const v128_t oldV = wasm_v128_load(oldSrc + b * 8);
			const v128_t newV =
				wasm_i16x8_add(wasm_i16x8_sub(oldV, wasm_v128_load(oldRow + b * 8)), wasm_v128_load(newRow + b * 8));
			wasm_v128_store(newDst + b * 8, newV);
			oldFeats[b] = wasm_i16x8_max(oldV, zero);
			newFeats[b] = wasm_i16x8_max(newV, zero);
		}
		accumulateMix10ConvAndValue<F>(w, ch.x, ch.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

template <int F>
int mix10AccumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
						   std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
						   std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
	const v128_t zero = wasm_i32x4_splat(0);
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;
		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		const int baseOuter = GroupBaseOuter[g];
		while (mask) {
			const int bit = std::countr_zero(mask);
			mask &= mask - 1;
			const int outerIdx = baseOuter + GroupBitToOuterOff[bit];
			const int oldMapConvIdx = prevOuterTbl[outerIdx];
			curOuterTbl[outerIdx] = static_cast<uint16_t>(newMapConvIdx);

			const int16_t* oldRow = mapConv[oldMapConvIdx].data();
			int16_t* delRow = deltaConv[outerIdx].data();
			int16_t* newRow = mapConv[newMapConvIdx].data();
			for (int b = 0; b < 4; ++b) {
				const v128_t oldV = wasm_v128_load(oldRow + b * 8);
				const v128_t delV = wasm_v128_load(delRow + b * 8);
				wasm_v128_store(delRow + b * 8, zero);
				const v128_t newV = wasm_i16x8_add(oldV, delV);
				wasm_v128_store(newRow + b * 8, newV);
				const v128_t diff = wasm_i16x8_sub(wasm_i16x8_max(newV, zero), wasm_i16x8_max(oldV, zero));
				wasm_v128_store(vGroup + (2 * b + 0) * 4, wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 0) * 4),
																		 wasm_i32x4_extend_low_i16x8(diff)));
				wasm_v128_store(vGroup + (2 * b + 1) * 4, wasm_i32x4_add(wasm_v128_load(vGroup + (2 * b + 1) * 4),
																		 wasm_i32x4_extend_high_i16x8(diff)));
			}
			++newMapConvIdx;
		}
	}
	return newMapConvIdx;
}

template <int F>
std::tuple<float, float, float> mix10EvalValueSmall(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	updateMix10SharedSmall<F>(valueSum, bucket);
	alignas(16) int32_t layer3i32[4];
	linearI8Out4(layer3i32, valueSum.small_value_feature.data(), bucket.value_small_l3.weight,
				 bucket.value_small_l3.bias);
	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

template <int F>
std::tuple<float, float, float> mix10EvalValueLarge(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	updateMix10SharedLarge<F>(valueSum, bucket);
	alignas(16) int32_t layer3i32[4];
	linearI8Out4(layer3i32, valueSum.large_value_feature.data(), bucket.value_l3.weight, bucket.value_l3.bias);
	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

template <int F>
void mix10EvalPolicySmall(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedSmall<F>(valueSum, bucket);

	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(layer1, valueSum.small_value_feature.data(),
																	 bucket.policy_small_pwconv_weight_1.weight,
																	 bucket.policy_small_pwconv_weight_1.bias);

	alignas(16) int16_t pwW[mix10::PolicySOutDim * mix10::PolicySInDim];
	alignas(16) int32_t pwB[mix10::PolicySOutDim];
	computeMix10DynamicWeightsWasm<mix10::PolicySOutDim, mix10::PolicySInDim>(pwW, pwB, layer1,
																			  bucket.policy_small_pwconv_weight_2);

	const float* outW = bucket.policy_small_output_weight;
	const float outBias = bucket.policy_small_output_bias;
	const v128_t zero = wasm_i32x4_splat(0);

	for (int idx = 0; idx < count; ++idx) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[idx]]]].data();
		v128_t a0 = wasm_v128_load(pwB + 0);
		v128_t a1 = wasm_v128_load(pwB + 4);
		v128_t a2 = wasm_v128_load(pwB + 8);
		v128_t a3 = wasm_v128_load(pwB + 12);
		for (int c = 0; c < mix10::PolicySInDim / 2; ++c) {
			const v128_t in0 = wasm_i16x8_max(wasm_v128_load32_splat(p0 + c * 2), zero);
			const int16_t* wBase = pwW + c * mix10::PolicySOutDim * 2;
			dot2I16Accum(a0, in0, wasm_v128_load(wBase + 0));
			dot2I16Accum(a1, in0, wasm_v128_load(wBase + 8));
			dot2I16Accum(a2, in0, wasm_v128_load(wBase + 16));
			dot2I16Accum(a3, in0, wasm_v128_load(wBase + 24));
		}
		scores[idx] = scorePolicy16(a0, a1, a2, a3, outW, outBias);
	}
}

template <int F>
void mix10EvalPolicyLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedLarge<F>(valueSum, bucket);

	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8Crelu<mix10::ValueDim, mix10::ValueDim, false, 7, false>(layer1, valueSum.large_value_feature.data(),
																	 bucket.policy_large_pwconv_weight_0.weight,
																	 bucket.policy_large_pwconv_weight_0.bias);

	alignas(16) int16_t pw1W[mix10::PolicyLMidDim * mix10::PolicyLInDim];
	alignas(16) int32_t pw1B[mix10::PolicyLMidDim];
	computeMix10DynamicWeightsWasm<mix10::PolicyLMidDim, mix10::PolicyLInDim>(pw1W, pw1B, layer1,
																			  bucket.policy_large_pwconv_weight_1);

	alignas(16) int16_t pw2W[mix10::PolicyLOutDim * mix10::PolicyLMidDim];
	alignas(16) int32_t pw2B[mix10::PolicyLOutDim];
	computeMix10DynamicWeightsWasm<mix10::PolicyLOutDim, mix10::PolicyLMidDim>(pw2W, pw2B, layer1,
																			   bucket.policy_large_pwconv_weight_2);

	const float* outW = bucket.policy_large_output_weight;
	const float outBias = bucket.policy_large_output_bias;
	const v128_t zero = wasm_i32x4_splat(0);

	for (int idx = 0; idx < count; ++idx) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[idx]]]].data();
		v128_t m0 = wasm_v128_load(pw1B + 0);
		v128_t m1 = wasm_v128_load(pw1B + 4);
		v128_t m2 = wasm_v128_load(pw1B + 8);
		v128_t m3 = wasm_v128_load(pw1B + 12);
		for (int c = 0; c < mix10::PolicyLInDim / 2; ++c) {
			const v128_t in0 = wasm_i16x8_max(wasm_v128_load32_splat(p0 + c * 2), zero);
			const int16_t* wBase = pw1W + c * mix10::PolicyLMidDim * 2;
			dot2I16Accum(m0, in0, wasm_v128_load(wBase + 0));
			dot2I16Accum(m1, in0, wasm_v128_load(wBase + 8));
			dot2I16Accum(m2, in0, wasm_v128_load(wBase + 16));
			dot2I16Accum(m3, in0, wasm_v128_load(wBase + 24));
		}

		alignas(16) int16_t mid[mix10::PolicyLMidDim];
		wasm_v128_store(mid + 0,
						wasm_i16x8_max(wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(m0, 14), wasm_i32x4_shr(m1, 14)), zero));
		wasm_v128_store(mid + 8,
						wasm_i16x8_max(wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(m2, 14), wasm_i32x4_shr(m3, 14)), zero));

		v128_t a0 = wasm_v128_load(pw2B + 0);
		v128_t a1 = wasm_v128_load(pw2B + 4);
		v128_t a2 = wasm_v128_load(pw2B + 8);
		v128_t a3 = wasm_v128_load(pw2B + 12);
		for (int c = 0; c < mix10::PolicyLMidDim / 2; ++c) {
			const v128_t in0 = wasm_v128_load32_splat(mid + c * 2);
			const int16_t* wBase = pw2W + c * mix10::PolicyLOutDim * 2;
			dot2I16Accum(a0, in0, wasm_v128_load(wBase + 0));
			dot2I16Accum(a1, in0, wasm_v128_load(wBase + 8));
			dot2I16Accum(a2, in0, wasm_v128_load(wBase + 16));
			dot2I16Accum(a3, in0, wasm_v128_load(wBase + 24));
		}
		scores[idx] = scorePolicy16(a0, a1, a2, a3, outW, outBias);
	}
}

#define MOMOKU_INSTANTIATE_MIX10_WASM(F)                                                                               \
	template void preprocessMix10Weights<F>(mix10::Weight<F>&);                                                        \
	template void mix10AccumInit<F>(const mix10::Weight<F>&, const std::array<uint32_t, 4>*, std::array<int16_t, F>*,  \
									std::array<int16_t, mix10::FeatDWConvDim>*, mix10::ValueSumType<F>&);              \
	template void mix10AccumApplyChanges<F>(const mix10::Weight<F>&, int, int, int, int, const uint32_t[4],            \
											const uint32_t[4], const mix10::OnePointChange*, int,                      \
											std::array<int16_t, F>*, std::array<int16_t, mix10::FeatDWConvDim>*,       \
											const mix10::ValueSumType<F>&, mix10::ValueSumType<F>&);                   \
	template int mix10AccumCommitGroups<F>(int, int, const uint16_t*, uint16_t*,                                       \
										   std::array<int16_t, mix10::FeatDWConvDim>*,                                 \
										   std::array<int16_t, mix10::FeatDWConvDim>*, mix10::ValueSumType<F>&);       \
	template std::tuple<float, float, float> mix10EvalValueSmall<F>(mix10::ValueSumType<F>&,                           \
																	const mix10::HeadBucket<F>&);                      \
	template std::tuple<float, float, float> mix10EvalValueLarge<F>(mix10::ValueSumType<F>&,                           \
																	const mix10::HeadBucket<F>&);                      \
	template void mix10EvalPolicySmall<F>(mix10::ValueSumType<F>&, const mix10::HeadBucket<F>&,                        \
										  const std::array<int16_t, mix10::FeatDWConvDim>*, const uint16_t*,           \
										  const int*, int, float*);                                                    \
	template void mix10EvalPolicyLarge<F>(mix10::ValueSumType<F>&, const mix10::HeadBucket<F>&,                        \
										  const std::array<int16_t, mix10::FeatDWConvDim>*, const uint16_t*,           \
										  const int*, int, float*);

MOMOKU_INSTANTIATE_MIX10_WASM(64)
MOMOKU_INSTANTIATE_MIX10_WASM(96)
#undef MOMOKU_INSTANTIATE_MIX10_WASM

#undef NNUE_FORCE_INLINE

} // namespace Momoku::NNUE::backend
