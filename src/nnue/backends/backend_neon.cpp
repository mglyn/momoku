// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Native ARM64 NEON (+ optional DotProd) Mix9SVQ NNUE backend
// (32 x 128-bit vector registers, native signed vdotq_s32, 4-way batched StarBlocks/policy, zero SIMDe).

#include "../backend.h"

#if (!defined(__aarch64__) && !defined(_M_ARM64)) || (!defined(__ARM_NEON) && !defined(__ARM_NEON__))
#error "backend_neon.cpp requires AArch64 NEON (use MOMOKU_NNUE_ISA=SCALAR on 32-bit ARM)"
#endif
#if defined(USE_NEON_DOTPROD) && !defined(__ARM_FEATURE_DOTPROD)
#error "NEON_DOTPROD requires -march=armv8.2-a+dotprod"
#endif

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace Momoku::NNUE::backend {
namespace {

#if defined(__GNUC__) || defined(__clang__)
#define NNUE_FORCE_INLINE inline __attribute__((always_inline))
#else
#define NNUE_FORCE_INLINE __forceinline
#endif

NNUE_FORCE_INLINE int16x8_t mulhi16(int16x8_t a, int16x8_t b) {
	const int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
	const int32x4_t hi = vmull_high_s16(a, b);
	return vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
}

template <int Shift> NNUE_FORCE_INLINE int16x8_t slli16(int16x8_t a) {
	return vreinterpretq_s16_u16(vshlq_n_u16(vreinterpretq_u16_s16(a), Shift));
}

template <int Shift> NNUE_FORCE_INLINE int32x4_t slli32(int32x4_t a) {
	return vreinterpretq_s32_u32(vshlq_n_u32(vreinterpretq_u32_s32(a), Shift));
}

NNUE_FORCE_INLINE int8x16_t avgU8(int8x16_t a, int8x16_t b) {
	return vreinterpretq_s8_u8(vrhaddq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)));
}

NNUE_FORCE_INLINE int16x8_t dot2U7I8Vec(int8x16_t a, int8x16_t b) {
	const uint8x16_t aU8 = vreinterpretq_u8_s8(a);
	const int16x8_t tl = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(aU8))), vmovl_s8(vget_low_s8(b)));
	const int16x8_t th = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(aU8))), vmovl_s8(vget_high_s8(b)));
	return vqaddq_s16(vuzp1q_s16(tl, th), vuzp2q_s16(tl, th));
}

NNUE_FORCE_INLINE void dot4U7I8Accum(int32x4_t& acc, int8x16_t a, int8x16_t b) {
#if defined(USE_NEON_DOTPROD)
	acc = vdotq_s32(acc, a, b);
#else
	const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
	const int16x8_t p1 = vmull_high_s8(a, b);
	acc = vpadalq_s16(acc, vpaddq_s16(p0, p1));
#endif
}

NNUE_FORCE_INLINE void dot4I8I8Accum(int32x4_t& acc, int8x16_t a, int8x16_t b) {
#if defined(USE_NEON_DOTPROD)
	// ARMv8.2 DotProd vdotq_s32 natively performs signed x signed int8 dot products.
	acc = vdotq_s32(acc, a, b);
#else
	// Widen before pairwise addition so two (-128)*(-128) terms never overflow int16.
	const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
	const int16x8_t p1 = vmull_high_s8(a, b);
	acc = vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

NNUE_FORCE_INLINE void dot2I16Accum(int32x4_t& acc, int16x8_t a, int16x8_t b) {
	const int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
	const int32x4_t hi = vmull_high_s16(a, b);
	acc = vaddq_s32(acc, vpaddq_s32(lo, hi));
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
	const int8x16_t zero = vdupq_n_s8(0);
	for (int i = 0; i < Size; i += 16) {
		const int32x4_t v0 = vld1q_s32(in + i + 0);
		const int32x4_t v1 = vld1q_s32(in + i + 4);
		const int32x4_t v2 = vld1q_s32(in + i + 8);
		const int32x4_t v3 = vld1q_s32(in + i + 12);
		int16x8_t p01 = vqmovn_high_s32(vqmovn_s32(v0), v1);
		int16x8_t p23 = vqmovn_high_s32(vqmovn_s32(v2), v3);
		if constexpr (Shift > 0) {
			p01 = vshrq_n_s16(p01, Shift);
			p23 = vshrq_n_s16(p23, Shift);
		}
		int8x16_t res = vqmovn_high_s16(vqmovn_s16(p01), p23);
		if constexpr (!NoReLU)
			res = vmaxq_s8(res, zero);
		vst1q_s8(out + i, res);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U7I8(int8_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 16 == 0);
	for (int i = 0; i < OutSize; i += 16) {
		const int16x8_t d0 = vshrq_n_s16(dot2U7I8Vec(vld1q_s8(u7 + 2 * i + 0), vld1q_s8(i8 + 2 * i + 0)), 7);
		const int16x8_t d1 = vshrq_n_s16(dot2U7I8Vec(vld1q_s8(u7 + 2 * i + 16), vld1q_s8(i8 + 2 * i + 16)), 7);
		vst1q_s8(out + i, vqmovn_high_s16(vqmovn_s16(d0), d1));
	}
}

template <int OutSize, int InSize, bool SignedInput>
void linearI8(int32_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
			  const int32_t bias[OutSize]) {
	static_assert(OutSize % 4 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 4;
	// ARM64 exposes 32 NEON vector registers; 16 accumulators avoid spills cleanly.
	constexpr int MaxAccRegs = 16;

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		int32x4_t acc[TileN];
		for (int t = 0; t < TileN; ++t)
			acc[t] = vld1q_s32(bias + (j0 + t) * 4);

		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, in + i * 4, sizeof(packed));
			const int8x16_t in0 = vreinterpretq_s8_s32(vdupq_n_s32(packed));
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const int8x16_t wt = vld1q_s8(wBase + (j0 + t) * 16);
				if constexpr (SignedInput)
					dot4I8I8Accum(acc[t], in0, wt);
				else
					dot4U7I8Accum(acc[t], in0, wt);
			}
		}

		for (int t = 0; t < TileN; ++t)
			vst1q_s32(out + (j0 + t) * 4, acc[t]);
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
	constexpr int MaxAccRegs = 16;
	constexpr int TileJ = (MaxAccRegs / BatchN) > 0 ? (MaxAccRegs / BatchN) : 1;

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		int32x4_t acc[BatchN][TileN];
		for (int t = 0; t < TileN; ++t) {
			const int32x4_t b0 = vld1q_s32(bias + (j0 + t) * 4);
			for (int k = 0; k < BatchN; ++k)
				acc[k][t] = b0;
		}

		for (int i = 0; i < NumChunks; ++i) {
			int8x16_t inVec[BatchN];
			for (int k = 0; k < BatchN; ++k) {
				int32_t packed;
				std::memcpy(&packed, inputs[k] + i * 4, sizeof(packed));
				inVec[k] = vreinterpretq_s8_s32(vdupq_n_s32(packed));
			}
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const int8x16_t wj = vld1q_s8(wBase + (j0 + t) * 16);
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
				vst1q_s32(outputs[k] + (j0 + t) * 4, acc[k][t]);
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

template <int OutSize, int InSize>
void starBlock4(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int8_t* in0, const int8_t* in1,
				const int8_t* in2, const int8_t* in3, const StarBlockWeight<OutSize, InSize>& w) {
	alignas(16) int32_t upi32[4][OutSize * 2];
	alignas(16) int8_t up1[4][OutSize * 2];
	alignas(16) int8_t up2[4][OutSize * 2];
	int32_t* const upOut[4] = {upi32[0], upi32[1], upi32[2], upi32[3]};
	const int8_t* const inAll[4] = {in0, in1, in2, in3};

	linearI8Batch<4, OutSize * 2, InSize, false>(upOut, inAll, w.value_corner_up1.weight, w.value_corner_up1.bias);
	for (int k = 0; k < 4; ++k)
		creluI32ToI8<OutSize * 2, 7, false>(up1[k], upi32[k]);

	linearI8Batch<4, OutSize * 2, InSize, false>(upOut, inAll, w.value_corner_up2.weight, w.value_corner_up2.bias);
	for (int k = 0; k < 4; ++k)
		creluI32ToI8<OutSize * 2, 7, true>(up2[k], upi32[k]);

	alignas(16) int8_t dotsum[4][OutSize];
	for (int k = 0; k < 4; ++k)
		dot2U7I8<OutSize>(dotsum[k], up1[k], up2[k]);

	alignas(16) int32_t downi32[4][OutSize];
	int32_t* const downOut[4] = {downi32[0], downi32[1], downi32[2], downi32[3]};
	const int8_t* const downIn[4] = {dotsum[0], dotsum[1], dotsum[2], dotsum[3]};
	linearI8Batch<4, OutSize, OutSize, true>(downOut, downIn, w.value_corner_down.weight, w.value_corner_down.bias);

	creluI32ToI8<OutSize, 7, false>(out0, downi32[0]);
	creluI32ToI8<OutSize, 7, false>(out1, downi32[1]);
	creluI32ToI8<OutSize, 7, false>(out2, downi32[2]);
	creluI32ToI8<OutSize, 7, false>(out3, downi32[3]);
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType& valueSum) {
	for (int off = 0; off < FeatureDim; off += 4) {
		int32x4_t acc = vld1q_s32(valueSum.group[0][0].data() + off);
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[0][1].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[0][2].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[1][0].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[1][1].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[1][2].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[2][0].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[2][1].data() + off));
		acc = vaddq_s32(acc, vld1q_s32(valueSum.group[2][2].data() + off));
		vst1q_s32(global + off, acc);
	}
}

NNUE_FORCE_INLINE float scorePolicy16(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3, const float32x4_t outW[4],
									  float outBias) {
	const int32x4_t zero = vdupq_n_s32(0);
	const float32x4_t p0 = vmulq_f32(vcvtq_f32_s32(vmaxq_s32(a0, zero)), outW[0]);
	const float32x4_t p1 = vmulq_f32(vcvtq_f32_s32(vmaxq_s32(a1, zero)), outW[1]);
	const float32x4_t p2 = vmulq_f32(vcvtq_f32_s32(vmaxq_s32(a2, zero)), outW[2]);
	const float32x4_t p3 = vmulq_f32(vcvtq_f32_s32(vmaxq_s32(a3, zero)), outW[3]);
	const float32x4_t s4 = vaddq_f32(vaddq_f32(p0, p2), vaddq_f32(p1, p3));
	const float sum = (vgetq_lane_f32(s4, 0) + vgetq_lane_f32(s4, 2)) + (vgetq_lane_f32(s4, 1) + vgetq_lane_f32(s4, 3));
	return sum + outBias;
}

NNUE_FORCE_INLINE void accumulateConvAndValue(const Weight& w, int cx, int cy, int16x8_t oldFeats[8],
											  int16x8_t newFeats[8], std::array<int16_t, FeatDWConvDim>* deltaConv,
											  ValueSumType& valueSumNew) {
	for (int b = 0; b < 4; ++b) {
		oldFeats[b] = slli16<2>(oldFeats[b]);
		newFeats[b] = slli16<2>(newFeats[b]);
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 4; ++b) {
				const int16x8_t convW = vld1q_s16(convWeightBase + b * 8);
				const int16x8_t delta = vsubq_s16(mulhi16(convW, newFeats[b]), mulhi16(convW, oldFeats[b]));
				vst1q_s16(convPtr + b * 8, vaddq_s16(vld1q_s16(convPtr + b * 8), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 4; b < 8; ++b) {
		const int16x8_t diff = vsubq_s16(newFeats[b], oldFeats[b]);
		const int off0 = (2 * b + 0) * 4;
		const int off1 = (2 * b + 1) * 4;
		vst1q_s32(vGroup + off0, vaddq_s32(vld1q_s32(vGroup + off0), vmovl_s16(vget_low_s16(diff))));
		vst1q_s32(vGroup + off1, vaddq_s32(vld1q_s32(vGroup + off1), vmovl_high_s16(diff)));
	}
}

} // namespace

const char* isaName() {
#if defined(USE_NEON_DOTPROD)
	return "NEON+DOTPROD native";
#else
	return "NEON native";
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
	const int16x8_t zero = vdupq_n_s16(0);
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			for (int b = 0; b < 8; ++b) {
				int16x8_t sum = zero;
				for (int dir = 0; dir < 4; ++dir) {
					const int m = dir / 2;
					const int cb = w.mapping_index[m][indexTable[innerIdx][dir]];
					sum = vaddq_s16(sum, vld1q_s16(w.codebook[m][cb] + b * 8));
				}
				vst1q_s16(ms + b * 8, sum);
			}

			for (int b = 0; b < 4; ++b) {
				const int16x8_t feat = slli16<2>(vmaxq_s16(vld1q_s16(ms + b * 8), zero));
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const int16x8_t convW = vld1q_s16(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 8);
						int16_t* dst = mapConv[outerIdx].data() + b * 8;
						vst1q_s16(dst, vaddq_s16(vld1q_s16(dst), mulhi16(convW, feat)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 4; b < 8; ++b) {
				const int16x8_t feat = vmaxq_s16(vld1q_s16(ms + b * 8), zero);
				const int off0 = (2 * b + 0) * 4;
				const int off1 = (2 * b + 1) * 4;
				vst1q_s32(vGroup + off0, vaddq_s32(vld1q_s32(vGroup + off0), vmovl_s16(vget_low_s16(feat))));
				vst1q_s32(vGroup + off1, vaddq_s32(vld1q_s32(vGroup + off1), vmovl_high_s16(feat)));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 0; b < 4; ++b) {
				const int16x8_t feat = vmaxq_s16(vld1q_s16(mapConv[outerIdx].data() + b * 8), zero);
				const int off0 = (2 * b + 0) * 4;
				const int off1 = (2 * b + 1) * 4;
				vst1q_s32(vGroup + off0, vaddq_s32(vld1q_s32(vGroup + off0), vmovl_s16(vget_low_s16(feat))));
				vst1q_s32(vGroup + off1, vaddq_s32(vld1q_s32(vGroup + off1), vmovl_high_s16(feat)));
			}
		}
	}
}

void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerOldCb[4], const uint16_t centerNewCb[4], const OnePointChange* changes,
					   int changeCount, std::array<int16_t, FeatureDim>* mapSum,
					   std::array<int16_t, FeatDWConvDim>* deltaConv, const ValueSumType& valueSumOld,
					   ValueSumType& valueSumNew) {
	const int16x8_t zero = vdupq_n_s16(0);
	for (int gi = 0; gi < ValueGroupGrid; ++gi)
		for (int gj = 0; gj < ValueGroupGrid; ++gj)
			for (int off = 0; off < FeatureDim; off += 4)
				vst1q_s32(valueSumNew.group[gi][gj].data() + off, vld1q_s32(valueSumOld.group[gi][gj].data() + off));

	{
		int16x8_t oldFeats[8], newFeats[8];
		for (int b = 0; b < 8; ++b) {
			const int off = b * 8;
			oldFeats[b] = vld1q_s16(mapSum[centerOldIdx].data() + off);
			int16x8_t cur = oldFeats[b];
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldCb[dir] != centerNewCb[dir]) {
					const int m = dir / 2;
					cur = vaddq_s16(vsubq_s16(cur, vld1q_s16(w.codebook[m][centerOldCb[dir]] + off)),
									vld1q_s16(w.codebook[m][centerNewCb[dir]] + off));
				}
			}
			vst1q_s16(mapSum[centerNewIdx].data() + off, cur);
			oldFeats[b] = vmaxq_s16(oldFeats[b], zero);
			newFeats[b] = vmaxq_s16(cur, zero);
		}
		accumulateConvAndValue(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	constexpr int PrefetchAhead = 6;
	for (int p = 0; p < std::min(changeCount, PrefetchAhead); ++p) {
		const auto& c = changes[p];
		prefetchFeature(w.codebook[c.mappingIdx][c.oldCodebookIdx]);
		prefetchFeature(w.codebook[c.mappingIdx][c.newCodebookIdx]);
		prefetchFeature(mapSum[c.oldMapIdx].data());
	}

	for (int i = 0; i < changeCount; ++i) {
		const OnePointChange& c = changes[i];
		if (i + PrefetchAhead < changeCount) {
			const auto& next = changes[i + PrefetchAhead];
			prefetchFeature(w.codebook[next.mappingIdx][next.oldCodebookIdx]);
			prefetchFeature(w.codebook[next.mappingIdx][next.newCodebookIdx]);
			prefetchFeature(mapSum[next.oldMapIdx].data());
		}
		int16x8_t oldFeats[8], newFeats[8];
		for (int b = 0; b < 8; ++b) {
			const int off = b * 8;
			oldFeats[b] = vld1q_s16(mapSum[c.oldMapIdx].data() + off);
			newFeats[b] = vaddq_s16(vsubq_s16(oldFeats[b], vld1q_s16(w.codebook[c.mappingIdx][c.oldCodebookIdx] + off)),
									vld1q_s16(w.codebook[c.mappingIdx][c.newCodebookIdx] + off));
			vst1q_s16(mapSum[c.newMapIdx].data() + off, newFeats[b]);
			oldFeats[b] = vmaxq_s16(oldFeats[b], zero);
			newFeats[b] = vmaxq_s16(newFeats[b], zero);
		}
		accumulateConvAndValue(w, c.x, c.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	const int16x8_t zero = vdupq_n_s16(0);

	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;

		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		int32x4_t acc[8];
		for (int t = 0; t < 8; ++t)
			acc[t] = vld1q_s32(vGroup + t * 4);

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
				const int16x8_t oldF0 = vld1q_s16(mapConv[old0].data() + off);
				const int16x8_t oldF1 = vld1q_s16(mapConv[old1].data() + off);
				const int16x8_t delF0 = vld1q_s16(deltaConv[o0].data() + off);
				const int16x8_t delF1 = vld1q_s16(deltaConv[o1].data() + off);
				vst1q_s16(deltaConv[o0].data() + off, zero);
				vst1q_s16(deltaConv[o1].data() + off, zero);
				const int16x8_t newF0 = vaddq_s16(oldF0, delF0);
				const int16x8_t newF1 = vaddq_s16(oldF1, delF1);
				vst1q_s16(mapConv[newMapConvIdx].data() + off, newF0);
				vst1q_s16(mapConv[newMapConvIdx + 1].data() + off, newF1);
				const int16x8_t df0 = vsubq_s16(vmaxq_s16(newF0, zero), vmaxq_s16(oldF0, zero));
				const int16x8_t df1 = vsubq_s16(vmaxq_s16(newF1, zero), vmaxq_s16(oldF1, zero));
				acc[2 * b + 0] =
					vaddq_s32(acc[2 * b + 0], vaddq_s32(vmovl_s16(vget_low_s16(df0)), vmovl_s16(vget_low_s16(df1))));
				acc[2 * b + 1] = vaddq_s32(acc[2 * b + 1], vaddq_s32(vmovl_high_s16(df0), vmovl_high_s16(df1)));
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
				const int16x8_t oldF = vld1q_s16(mapConv[oldMapConvIdx].data() + off);
				const int16x8_t delF = vld1q_s16(deltaConv[outerIdx].data() + off);
				vst1q_s16(deltaConv[outerIdx].data() + off, zero);
				const int16x8_t newF = vaddq_s16(oldF, delF);
				vst1q_s16(mapConv[newMapConvIdx].data() + off, newF);
				const int16x8_t df = vsubq_s16(vmaxq_s16(newF, zero), vmaxq_s16(oldF, zero));
				acc[2 * b + 0] = vaddq_s32(acc[2 * b + 0], vmovl_s16(vget_low_s16(df)));
				acc[2 * b + 1] = vaddq_s32(acc[2 * b + 1], vmovl_high_s16(df));
			}
			++newMapConvIdx;
		}

		for (int t = 0; t < 8; ++t)
			vst1q_s32(vGroup + t * 4, acc[t]);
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
		const int8x16_t v00 = vld1q_s8(group1[0][0] + off);
		const int8x16_t v01 = vld1q_s8(group1[0][1] + off);
		const int8x16_t v02 = vld1q_s8(group1[0][2] + off);
		const int8x16_t v10 = vld1q_s8(group1[1][0] + off);
		const int8x16_t v11 = vld1q_s8(group1[1][1] + off);
		const int8x16_t v12 = vld1q_s8(group1[1][2] + off);
		const int8x16_t v20 = vld1q_s8(group1[2][0] + off);
		const int8x16_t v21 = vld1q_s8(group1[2][1] + off);
		const int8x16_t v22 = vld1q_s8(group1[2][2] + off);

		const int8x16_t a01 = avgU8(v00, v01);
		const int8x16_t a11 = avgU8(v10, v11);
		const int8x16_t b01 = avgU8(v01, v02);
		const int8x16_t b11 = avgU8(v11, v12);
		vst1q_s8(group2[0][0] + off, avgU8(a01, a11));
		vst1q_s8(group2[0][1] + off, avgU8(b01, b11));
		vst1q_s8(group2[1][0] + off, avgU8(a11, avgU8(v20, v21)));
		vst1q_s8(group2[1][1] + off, avgU8(b11, avgU8(v21, v22)));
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
		vst1q_s16(pwconvW + i, vqmovn_high_s32(vqmovn_s32(vld1q_s32(layer2i32 + i)), vld1q_s32(layer2i32 + i + 4)));

	const int32x4_t b0 = slli32<7>(vld1q_s32(layer2i32 + DynWSize + 0));
	const int32x4_t b1 = slli32<7>(vld1q_s32(layer2i32 + DynWSize + 4));
	const int32x4_t b2 = slli32<7>(vld1q_s32(layer2i32 + DynWSize + 8));
	const int32x4_t b3 = slli32<7>(vld1q_s32(layer2i32 + DynWSize + 12));

	float32x4_t outW[4];
	for (int t = 0; t < 4; ++t)
		outW[t] = vld1q_f32(bucket.policy_output_weight + t * 4);
	const float outBias = bucket.policy_output_bias;
	const int16x8_t zero = vdupq_n_s16(0);

	// 4-way batched policy scoring: 16 accumulator registers fit comfortably in 32 NEON regs.
	for (int i = 0; i < count; i += 4) {
		const int rem = std::min(4, count - i);
		const int16_t* p[4] = {
			mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data(),
			mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 1 ? 1 : 0)]]]].data(),
			mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 2 ? 2 : 0)]]]].data(),
			mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 3 ? 3 : 0)]]]].data(),
		};

		int32x4_t a[4][4];
		for (int k = 0; k < 4; ++k) {
			a[k][0] = b0;
			a[k][1] = b1;
			a[k][2] = b2;
			a[k][3] = b3;
		}

		for (int c = 0; c < PolicyDim / 2; ++c) {
			int16x8_t inVec[4];
			for (int k = 0; k < 4; ++k) {
				int32_t packed;
				std::memcpy(&packed, p[k] + c * 2, 4);
				inVec[k] = vmaxq_s16(vreinterpretq_s16_s32(vdupq_n_s32(packed)), zero);
			}
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			const int16x8_t w0 = vld1q_s16(wBase + 0);
			const int16x8_t w1 = vld1q_s16(wBase + 8);
			const int16x8_t w2 = vld1q_s16(wBase + 16);
			const int16x8_t w3 = vld1q_s16(wBase + 24);
			for (int k = 0; k < 4; ++k) {
				dot2I16Accum(a[k][0], inVec[k], w0);
				dot2I16Accum(a[k][1], inVec[k], w1);
				dot2I16Accum(a[k][2], inVec[k], w2);
				dot2I16Accum(a[k][3], inVec[k], w3);
			}
		}

		for (int k = 0; k < rem; ++k)
			scores[i + k] = scorePolicy16(a[k][0], a[k][1], a[k][2], a[k][3], outW, outBias);
	}
}

#undef NNUE_FORCE_INLINE

} // namespace Momoku::NNUE::backend
