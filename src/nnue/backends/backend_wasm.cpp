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

NNUE_FORCE_INLINE v128_t mulhi16(v128_t a, v128_t b) {
	const v128_t lo = wasm_i32x4_extmul_low_i16x8(a, b);
	const v128_t hi = wasm_i32x4_extmul_high_i16x8(a, b);
	return wasm_i16x8_shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15);
}

NNUE_FORCE_INLINE v128_t dot2U7I8Vec(v128_t u7, v128_t i8) {
#if defined(USE_WASM_SIMD_RELAXED)
	// Operand order: (signed i8, unsigned 7-bit [0..127]). Guaranteed identical on x86 and ARM64.
	return wasm_i16x8_relaxed_dot_i8x16_i7x16(i8, u7);
#else
	const v128_t lo = wasm_i16x8_extmul_low_i8x16(u7, i8);
	const v128_t hi = wasm_i16x8_extmul_high_i8x16(u7, i8);
	const v128_t even = wasm_i16x8_shuffle(lo, hi, 0, 2, 4, 6, 8, 10, 12, 14);
	const v128_t odd = wasm_i16x8_shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15);
	return wasm_i16x8_add_sat(even, odd);
#endif
}

NNUE_FORCE_INLINE void dot4U7I8Accum(v128_t& acc, v128_t u7, v128_t i8) {
#if defined(USE_WASM_SIMD_RELAXED)
	acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(i8, u7, acc);
#else
	const v128_t lo = wasm_i16x8_extmul_low_i8x16(u7, i8);
	const v128_t hi = wasm_i16x8_extmul_high_i8x16(u7, i8);
	const v128_t pLo = wasm_i32x4_extadd_pairwise_i16x8(lo);
	const v128_t pHi = wasm_i32x4_extadd_pairwise_i16x8(hi);
	const v128_t even = wasm_i32x4_shuffle(pLo, pHi, 0, 2, 4, 6);
	const v128_t odd = wasm_i32x4_shuffle(pLo, pHi, 1, 3, 5, 7);
	acc = wasm_i32x4_add(acc, wasm_i32x4_add(even, odd));
#endif
}

// Signed x signed int8 dot product MUST NOT use relaxed_dot_i8x16_i7x16 with XOR 0x80
// because WASM Relaxed SIMD leaves bit-7 semantics implementation-defined across x86 vs ARM64.
NNUE_FORCE_INLINE void dot4I8I8Accum(v128_t& acc, v128_t a, v128_t b) {
	const v128_t lo = wasm_i16x8_extmul_low_i8x16(a, b);
	const v128_t hi = wasm_i16x8_extmul_high_i8x16(a, b);
	const v128_t pLo = wasm_i32x4_extadd_pairwise_i16x8(lo);
	const v128_t pHi = wasm_i32x4_extadd_pairwise_i16x8(hi);
	const v128_t even = wasm_i32x4_shuffle(pLo, pHi, 0, 2, 4, 6);
	const v128_t odd = wasm_i32x4_shuffle(pLo, pHi, 1, 3, 5, 7);
	acc = wasm_i32x4_add(acc, wasm_i32x4_add(even, odd));
}

NNUE_FORCE_INLINE void dot2I16Accum(v128_t& acc, v128_t a, v128_t b) {
	acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a, b));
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

template <int Size, int Shift, bool NoReLU>
NNUE_FORCE_INLINE void creluI32ToI8(int8_t out[Size], const int32_t in[Size]) {
	static_assert(Size % 16 == 0);
	const v128_t zero = wasm_i32x4_splat(0);
	for (int i = 0; i < Size; i += 16) {
		const v128_t v0 = wasm_v128_load(in + i + 0);
		const v128_t v1 = wasm_v128_load(in + i + 4);
		const v128_t v2 = wasm_v128_load(in + i + 8);
		const v128_t v3 = wasm_v128_load(in + i + 12);
		v128_t p01 = wasm_i16x8_narrow_i32x4(v0, v1);
		v128_t p23 = wasm_i16x8_narrow_i32x4(v2, v3);
		if constexpr (Shift > 0) {
			p01 = wasm_i16x8_shr(p01, Shift);
			p23 = wasm_i16x8_shr(p23, Shift);
		}
		v128_t res = wasm_i8x16_narrow_i16x8(p01, p23);
		if constexpr (!NoReLU)
			res = wasm_i8x16_max(res, zero);
		wasm_v128_store(out + i, res);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U7I8(int8_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 16 == 0);
	for (int i = 0; i < OutSize; i += 16) {
		const v128_t d0 =
			wasm_i16x8_shr(dot2U7I8Vec(wasm_v128_load(u7 + 2 * i + 0), wasm_v128_load(i8 + 2 * i + 0)), 7);
		const v128_t d1 =
			wasm_i16x8_shr(dot2U7I8Vec(wasm_v128_load(u7 + 2 * i + 16), wasm_v128_load(i8 + 2 * i + 16)), 7);
		wasm_v128_store(out + i, wasm_i8x16_narrow_i16x8(d0, d1));
	}
}

template <int OutSize, int InSize, bool SignedInput>
void linearI8(int32_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
			  const int32_t bias[OutSize]) {
	static_assert(OutSize % 4 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 4;
	constexpr int MaxAccRegs = 8;

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		v128_t acc[TileN];
		for (int t = 0; t < TileN; ++t)
			acc[t] = wasm_v128_load(bias + (j0 + t) * 4);

		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, in + i * 4, sizeof(packed));
			const v128_t in0 = wasm_i32x4_splat(packed);
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const v128_t wt = wasm_v128_load(wBase + (j0 + t) * 16);
				if constexpr (SignedInput)
					dot4I8I8Accum(acc[t], in0, wt);
				else
					dot4U7I8Accum(acc[t], in0, wt);
			}
		}

		for (int t = 0; t < TileN; ++t)
			wasm_v128_store(out + (j0 + t) * 4, acc[t]);
	};

	if constexpr (OutBatches <= MaxAccRegs) {
		runTile(0, std::integral_constant<int, OutBatches>{});
	} else {
		constexpr int FullTiles = OutBatches / MaxAccRegs;
		constexpr int Tail = OutBatches % MaxAccRegs;
		for (int tile = 0; tile < FullTiles; ++tile)
			runTile(tile * MaxAccRegs, std::integral_constant<int, MaxAccRegs>{});
		if constexpr (Tail > 0)
			runTile(FullTiles * MaxAccRegs, std::integral_constant<int, Tail>{});
	}
}

template <int BatchN, int OutSize, int InSize, bool SignedInput>
void linearI8Batch(int32_t* const (&outputs)[BatchN], const int8_t* const (&inputs)[BatchN],
				   const int8_t weight[OutSize * InSize], const int32_t bias[OutSize]) {
	static_assert(OutSize % 4 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 4;
	constexpr int MaxAccRegs = 8;
	constexpr int TileJ = (MaxAccRegs / BatchN) > 0 ? (MaxAccRegs / BatchN) : 1;

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		v128_t acc[BatchN][TileN];
		for (int t = 0; t < TileN; ++t) {
			const v128_t b0 = wasm_v128_load(bias + (j0 + t) * 4);
			for (int k = 0; k < BatchN; ++k)
				acc[k][t] = b0;
		}

		for (int i = 0; i < NumChunks; ++i) {
			v128_t inVec[BatchN];
			for (int k = 0; k < BatchN; ++k) {
				int32_t packed;
				std::memcpy(&packed, inputs[k] + i * 4, sizeof(packed));
				inVec[k] = wasm_i32x4_splat(packed);
			}
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const v128_t wj = wasm_v128_load(wBase + (j0 + t) * 16);
				for (int k = 0; k < BatchN; ++k) {
					if constexpr (SignedInput)
						dot4I8I8Accum(acc[k][t], inVec[k], wj);
					else
						dot4U7I8Accum(acc[k][t], inVec[k], wj);
				}
			}
		}

		for (int k = 0; k < BatchN; ++k)
			for (int t = 0; t < TileN; ++t)
				wasm_v128_store(outputs[k] + (j0 + t) * 4, acc[k][t]);
	};

	if constexpr (OutBatches <= TileJ) {
		runTile(0, std::integral_constant<int, OutBatches>{});
	} else {
		constexpr int FullTiles = OutBatches / TileJ;
		constexpr int Tail = OutBatches % TileJ;
		for (int tile = 0; tile < FullTiles; ++tile)
			runTile(tile * TileJ, std::integral_constant<int, TileJ>{});
		if constexpr (Tail > 0)
			runTile(FullTiles * TileJ, std::integral_constant<int, Tail>{});
	}
}

template <int OutSize, int InSize>
void starBlock(int8_t out[OutSize], const int8_t in[InSize], const StarBlockWeight<OutSize, InSize>& w) {
	alignas(16) int32_t upi32[OutSize * 2];
	alignas(16) int8_t up1[OutSize * 2];
	alignas(16) int8_t up2[OutSize * 2];

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up1.weight, w.value_corner_up1.bias);
	creluI32ToI8<OutSize * 2, 7, false>(up1, upi32);

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up2.weight, w.value_corner_up2.bias);
	creluI32ToI8<OutSize * 2, 7, true>(up2, upi32);

	alignas(16) int8_t dotsum[OutSize];
	dot2U7I8<OutSize>(dotsum, up1, up2);

	alignas(16) int32_t downi32[OutSize];
	linearI8<OutSize, OutSize, true>(downi32, dotsum, w.value_corner_down.weight, w.value_corner_down.bias);
	creluI32ToI8<OutSize, 7, false>(out, downi32);
}

// 2-way batched StarBlock4 keeps live accumulators at 8 v128s so x86-64 WASM JITs do not spill XMM regs.
template <int OutSize, int InSize>
void starBlock4(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int8_t* in0, const int8_t* in1,
				const int8_t* in2, const int8_t* in3, const StarBlockWeight<OutSize, InSize>& w) {
	alignas(16) int32_t upi32[2][OutSize * 2];
	alignas(16) int8_t up1[4][OutSize * 2];
	alignas(16) int8_t up2[4][OutSize * 2];
	int32_t* const upOut[2] = {upi32[0], upi32[1]};
	const int8_t* const inA[2] = {in0, in1};
	const int8_t* const inB[2] = {in2, in3};

	linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inA, w.value_corner_up1.weight, w.value_corner_up1.bias);
	creluI32ToI8<OutSize * 2, 7, false>(up1[0], upi32[0]);
	creluI32ToI8<OutSize * 2, 7, false>(up1[1], upi32[1]);
	linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inB, w.value_corner_up1.weight, w.value_corner_up1.bias);
	creluI32ToI8<OutSize * 2, 7, false>(up1[2], upi32[0]);
	creluI32ToI8<OutSize * 2, 7, false>(up1[3], upi32[1]);

	linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inA, w.value_corner_up2.weight, w.value_corner_up2.bias);
	creluI32ToI8<OutSize * 2, 7, true>(up2[0], upi32[0]);
	creluI32ToI8<OutSize * 2, 7, true>(up2[1], upi32[1]);
	linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inB, w.value_corner_up2.weight, w.value_corner_up2.bias);
	creluI32ToI8<OutSize * 2, 7, true>(up2[2], upi32[0]);
	creluI32ToI8<OutSize * 2, 7, true>(up2[3], upi32[1]);

	alignas(16) int8_t dotsum[4][OutSize];
	for (int k = 0; k < 4; ++k)
		dot2U7I8<OutSize>(dotsum[k], up1[k], up2[k]);

	alignas(16) int32_t downi32[2][OutSize];
	int32_t* const downOut[2] = {downi32[0], downi32[1]};
	const int8_t* const downA[2] = {dotsum[0], dotsum[1]};
	const int8_t* const downB[2] = {dotsum[2], dotsum[3]};
	linearI8Batch<2, OutSize, OutSize, true>(downOut, downA, w.value_corner_down.weight, w.value_corner_down.bias);
	creluI32ToI8<OutSize, 7, false>(out0, downi32[0]);
	creluI32ToI8<OutSize, 7, false>(out1, downi32[1]);
	linearI8Batch<2, OutSize, OutSize, true>(downOut, downB, w.value_corner_down.weight, w.value_corner_down.bias);
	creluI32ToI8<OutSize, 7, false>(out2, downi32[0]);
	creluI32ToI8<OutSize, 7, false>(out3, downi32[1]);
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

NNUE_FORCE_INLINE float scorePolicy16(v128_t a0, v128_t a1, v128_t a2, v128_t a3, const v128_t outW[4], float outBias) {
	const v128_t zero = wasm_i32x4_splat(0);
	const v128_t p0 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a0, zero)), outW[0]);
	const v128_t p1 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a1, zero)), outW[1]);
	const v128_t p2 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a2, zero)), outW[2]);
	const v128_t p3 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_max(a3, zero)), outW[3]);
	const v128_t s4 = wasm_f32x4_add(wasm_f32x4_add(p0, p2), wasm_f32x4_add(p1, p3));
	const v128_t hi = wasm_i32x4_shuffle(s4, s4, 2, 3, 2, 3);
	const v128_t pair = wasm_f32x4_add(s4, hi);
	const float sum = wasm_f32x4_extract_lane(pair, 0) + wasm_f32x4_extract_lane(pair, 1);
	return sum + outBias;
}

NNUE_FORCE_INLINE void accumulateConvAndValue(const Weight& w, int cx, int cy, v128_t oldFeats[8], v128_t newFeats[8],
											  std::array<int16_t, FeatDWConvDim>* deltaConv,
											  ValueSumType& valueSumNew) {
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
				const v128_t delta = wasm_i16x8_sub(mulhi16(convW, newFeats[b]), mulhi16(convW, oldFeats[b]));
				int16_t* dst = convPtr + b * 8;
				wasm_v128_store(dst, wasm_i16x8_add(wasm_v128_load(dst), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 4; b < 8; ++b) {
		const v128_t diff = wasm_i16x8_sub(newFeats[b], oldFeats[b]);
		const int off0 = (2 * b + 0) * 4;
		const int off1 = (2 * b + 1) * 4;
		wasm_v128_store(vGroup + off0,
						wasm_i32x4_add(wasm_v128_load(vGroup + off0), wasm_i32x4_extend_low_i16x8(diff)));
		wasm_v128_store(vGroup + off1,
						wasm_i32x4_add(wasm_v128_load(vGroup + off1), wasm_i32x4_extend_high_i16x8(diff)));
	}
}

} // namespace

const char* isaName() {
#if defined(USE_WASM_SIMD_RELAXED)
	return "WASM_SIMD128+RELAXED native";
#else
	return "WASM_SIMD128 native";
#endif
}

void preprocessWeights(Weight& w) {
	for (int bucketIdx = 0; bucketIdx < NumHeadBucket; ++bucketIdx) {
		auto& b = w.buckets[bucketIdx];
		transposeChunks<PolicyDim * 2, FeatureDim, 4>(b.policy_pwconv_layer_l1.weight);
		transposeDynamicWeightRows<PolicyPWConvDim, PolicyDim, 2, PolicyDim * 2>(b.policy_pwconv_layer_l2.weight,
																				 b.policy_pwconv_layer_l2.bias);
		transposeChunks<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2, 4>(
			b.policy_pwconv_layer_l2.weight);

		auto prepStar = [](auto& sb) {
			constexpr int Out = ValueDim;
			constexpr int In = sizeof(sb.value_corner_up1.weight) / (Out * 2);
			transposeChunks<Out * 2, In, 4>(sb.value_corner_up1.weight);
			transposeChunks<Out * 2, In, 4>(sb.value_corner_up2.weight);
			transposeChunks<Out, Out, 4>(sb.value_corner_down.weight);
		};
		prepStar(b.value_corner);
		prepStar(b.value_edge);
		prepStar(b.value_center);
		prepStar(b.value_quad);

		transposeChunks<ValueDim, FeatureDim + ValueDim * 4, 4>(b.value_l1.weight);
		transposeChunks<ValueDim, ValueDim, 4>(b.value_l2.weight);
		transposeChunks<4, ValueDim, 4>(b.value_l3.weight);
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
						wasm_v128_store(dst, wasm_i16x8_add(wasm_v128_load(dst), mulhi16(convW, feat)));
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
					   const uint16_t centerOldCb[4], const uint16_t centerNewCb[4], const OnePointChange* changes,
					   int changeCount, std::array<int16_t, FeatureDim>* mapSum,
					   std::array<int16_t, FeatDWConvDim>* deltaConv, const ValueSumType& valueSumOld,
					   ValueSumType& valueSumNew) {
	const v128_t zero = wasm_i32x4_splat(0);
	for (int gi = 0; gi < ValueGroupGrid; ++gi)
		for (int gj = 0; gj < ValueGroupGrid; ++gj)
			for (int off = 0; off < FeatureDim; off += 4)
				wasm_v128_store(valueSumNew.group[gi][gj].data() + off,
								wasm_v128_load(valueSumOld.group[gi][gj].data() + off));

	{
		v128_t oldFeats[8], newFeats[8];
		for (int b = 0; b < 8; ++b) {
			const int off = b * 8;
			oldFeats[b] = wasm_v128_load(mapSum[centerOldIdx].data() + off);
			v128_t cur = oldFeats[b];
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldCb[dir] != centerNewCb[dir]) {
					const int m = dir / 2;
					cur = wasm_i16x8_add(wasm_i16x8_sub(cur, wasm_v128_load(w.codebook[m][centerOldCb[dir]] + off)),
										 wasm_v128_load(w.codebook[m][centerNewCb[dir]] + off));
				}
			}
			wasm_v128_store(mapSum[centerNewIdx].data() + off, cur);
			oldFeats[b] = wasm_i16x8_max(oldFeats[b], zero);
			newFeats[b] = wasm_i16x8_max(cur, zero);
		}
		accumulateConvAndValue(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	for (int i = 0; i < changeCount; ++i) {
		const OnePointChange& c = changes[i];
		v128_t oldFeats[8], newFeats[8];
		for (int b = 0; b < 8; ++b) {
			const int off = b * 8;
			oldFeats[b] = wasm_v128_load(mapSum[c.oldMapIdx].data() + off);
			newFeats[b] = wasm_i16x8_add(
				wasm_i16x8_sub(oldFeats[b], wasm_v128_load(w.codebook[c.mappingIdx][c.oldCodebookIdx] + off)),
				wasm_v128_load(w.codebook[c.mappingIdx][c.newCodebookIdx] + off));
			wasm_v128_store(mapSum[c.newMapIdx].data() + off, newFeats[b]);
			oldFeats[b] = wasm_i16x8_max(oldFeats[b], zero);
			newFeats[b] = wasm_i16x8_max(newFeats[b], zero);
		}
		accumulateConvAndValue(w, c.x, c.y, oldFeats, newFeats, deltaConv, valueSumNew);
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
		while (mask & (mask - 1)) {
			const int b0 = std::countr_zero(mask);
			mask &= mask - 1;
			const int b1 = std::countr_zero(mask);
			mask &= mask - 1;
			const int o0 = baseOuter + GroupBitToOuterOff[b0];
			const int o1 = baseOuter + GroupBitToOuterOff[b1];
			const int old0 = prevOuterTbl[o0];
			const int old1 = prevOuterTbl[o1];
			curOuterTbl[o0] = static_cast<uint16_t>(newMapConvIdx);
			curOuterTbl[o1] = static_cast<uint16_t>(newMapConvIdx + 1);
			for (int b = 0; b < 4; ++b) {
				const int off = b * 8;
				const v128_t oldF0 = wasm_v128_load(mapConv[old0].data() + off);
				const v128_t oldF1 = wasm_v128_load(mapConv[old1].data() + off);
				const v128_t delF0 = wasm_v128_load(deltaConv[o0].data() + off);
				const v128_t delF1 = wasm_v128_load(deltaConv[o1].data() + off);
				wasm_v128_store(deltaConv[o0].data() + off, zero);
				wasm_v128_store(deltaConv[o1].data() + off, zero);
				const v128_t newF0 = wasm_i16x8_add(oldF0, delF0);
				const v128_t newF1 = wasm_i16x8_add(oldF1, delF1);
				wasm_v128_store(mapConv[newMapConvIdx].data() + off, newF0);
				wasm_v128_store(mapConv[newMapConvIdx + 1].data() + off, newF1);
				const v128_t df0 = wasm_i16x8_sub(wasm_i16x8_max(newF0, zero), wasm_i16x8_max(oldF0, zero));
				const v128_t df1 = wasm_i16x8_sub(wasm_i16x8_max(newF1, zero), wasm_i16x8_max(oldF1, zero));
				acc[2 * b + 0] = wasm_i32x4_add(
					acc[2 * b + 0], wasm_i32x4_add(wasm_i32x4_extend_low_i16x8(df0), wasm_i32x4_extend_low_i16x8(df1)));
				acc[2 * b + 1] = wasm_i32x4_add(acc[2 * b + 1], wasm_i32x4_add(wasm_i32x4_extend_high_i16x8(df0),
																			   wasm_i32x4_extend_high_i16x8(df1)));
			}
			newMapConvIdx += 2;
		}
		if (mask) {
			const int bit = std::countr_zero(mask);
			const int outerIdx = baseOuter + GroupBitToOuterOff[bit];
			const int oldMapConvIdx = prevOuterTbl[outerIdx];
			curOuterTbl[outerIdx] = static_cast<uint16_t>(newMapConvIdx);
			for (int b = 0; b < 4; ++b) {
				const int off = b * 8;
				const v128_t oldF = wasm_v128_load(mapConv[oldMapConvIdx].data() + off);
				const v128_t delF = wasm_v128_load(deltaConv[outerIdx].data() + off);
				wasm_v128_store(deltaConv[outerIdx].data() + off, zero);
				const v128_t newF = wasm_i16x8_add(oldF, delF);
				wasm_v128_store(mapConv[newMapConvIdx].data() + off, newF);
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

	alignas(16) int32_t layer1i32[ValueDim];
	alignas(16) int8_t layer1[ValueDim];
	linearI8<ValueDim, FeatureDim + ValueDim * 4, false>(layer1i32, layer0, bucket.value_l1.weight,
														 bucket.value_l1.bias);
	creluI32ToI8<ValueDim, 7, false>(layer1, layer1i32);

	alignas(16) int32_t layer2i32[ValueDim];
	alignas(16) int8_t layer2[ValueDim];
	linearI8<ValueDim, ValueDim, false>(layer2i32, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8<ValueDim, 7, false>(layer2, layer2i32);

	alignas(16) int32_t layer3i32[4];
	linearI8<4, ValueDim, false>(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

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

	alignas(16) int32_t layer1i32[PolicyDim * 2];
	alignas(16) int8_t layer1[PolicyDim * 2];
	linearI8<PolicyDim * 2, FeatureDim, false>(layer1i32, layer0, bucket.policy_pwconv_layer_l1.weight,
											   bucket.policy_pwconv_layer_l1.bias);
	creluI32ToI8<PolicyDim * 2, 7, false>(layer1, layer1i32);

	constexpr int DynWSize = PolicyPWConvDim * PolicyDim;
	alignas(16) int32_t layer2i32[DynWSize + PolicyPWConvDim];
	alignas(16) int16_t pwconvW[DynWSize];
	linearI8<DynWSize + PolicyPWConvDim, PolicyDim * 2, false>(layer2i32, layer1, bucket.policy_pwconv_layer_l2.weight,
															   bucket.policy_pwconv_layer_l2.bias);
	for (int i = 0; i < DynWSize; i += 8)
		wasm_v128_store(pwconvW + i,
						wasm_i16x8_narrow_i32x4(wasm_v128_load(layer2i32 + i), wasm_v128_load(layer2i32 + i + 4)));

	const v128_t b0 = wasm_i32x4_shl(wasm_v128_load(layer2i32 + DynWSize + 0), 7);
	const v128_t b1 = wasm_i32x4_shl(wasm_v128_load(layer2i32 + DynWSize + 4), 7);
	const v128_t b2 = wasm_i32x4_shl(wasm_v128_load(layer2i32 + DynWSize + 8), 7);
	const v128_t b3 = wasm_i32x4_shl(wasm_v128_load(layer2i32 + DynWSize + 12), 7);

	v128_t outW[4];
	for (int t = 0; t < 4; ++t)
		outW[t] = wasm_v128_load(bucket.policy_output_weight + t * 4);
	const float outBias = bucket.policy_output_bias;
	const v128_t zero = wasm_i32x4_splat(0);

	// 2-way batched policy scoring: 8 accumulator v128s halve dynamic weight loads without spilling.
	int i = 0;
	for (; i + 1 < count; i += 2) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 1]]]].data();

		v128_t a00 = b0, a01 = b1, a02 = b2, a03 = b3;
		v128_t a10 = b0, a11 = b1, a12 = b2, a13 = b3;
		for (int c = 0; c < PolicyDim / 2; ++c) {
			int32_t v0, v1;
			std::memcpy(&v0, p0 + c * 2, 4);
			std::memcpy(&v1, p1 + c * 2, 4);
			const v128_t in0 = wasm_i16x8_max(wasm_i32x4_splat(v0), zero);
			const v128_t in1 = wasm_i16x8_max(wasm_i32x4_splat(v1), zero);
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			const v128_t w0 = wasm_v128_load(wBase + 0);
			const v128_t w1 = wasm_v128_load(wBase + 8);
			const v128_t w2 = wasm_v128_load(wBase + 16);
			const v128_t w3 = wasm_v128_load(wBase + 24);
			dot2I16Accum(a00, in0, w0);
			dot2I16Accum(a10, in1, w0);
			dot2I16Accum(a01, in0, w1);
			dot2I16Accum(a11, in1, w1);
			dot2I16Accum(a02, in0, w2);
			dot2I16Accum(a12, in1, w2);
			dot2I16Accum(a03, in0, w3);
			dot2I16Accum(a13, in1, w3);
		}
		scores[i + 0] = scorePolicy16(a00, a01, a02, a03, outW, outBias);
		scores[i + 1] = scorePolicy16(a10, a11, a12, a13, outW, outBias);
	}
	if (i < count) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i]]]].data();
		v128_t a0 = b0, a1 = b1, a2 = b2, a3 = b3;
		for (int c = 0; c < PolicyDim / 2; ++c) {
			int32_t v0;
			std::memcpy(&v0, p0 + c * 2, 4);
			const v128_t in0 = wasm_i16x8_max(wasm_i32x4_splat(v0), zero);
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			dot2I16Accum(a0, in0, wasm_v128_load(wBase + 0));
			dot2I16Accum(a1, in0, wasm_v128_load(wBase + 8));
			dot2I16Accum(a2, in0, wasm_v128_load(wBase + 16));
			dot2I16Accum(a3, in0, wasm_v128_load(wBase + 24));
		}
		scores[i] = scorePolicy16(a0, a1, a2, a3, outW, outBias);
	}
}

#undef NNUE_FORCE_INLINE

} // namespace Momoku::NNUE::backend
