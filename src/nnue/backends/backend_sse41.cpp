// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Native x86-64 SSSE3/SSE4.1 Mix9SVQ NNUE backend (128-bit XMM, zero SIMDe).

#include "../backend.h"

#if !defined(_MSC_VER) && (!defined(__SSSE3__) || !defined(__SSE4_1__))
#error "backend_sse41.cpp requires native SSSE3 and SSE4.1 (-msse4.1)"
#endif

#include <immintrin.h>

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

#if defined(__GNUC__) && !defined(__clang__)
struct AccOp {
	using R = uint32_t __attribute__((vector_size(16)));

	static NNUE_FORCE_INLINE R fromI32(__m128i v) {
		return reinterpret_cast<R>(v);
	}
	static NNUE_FORCE_INLINE __m128i toI32(R v) {
		return reinterpret_cast<__m128i>(v);
	}
	static NNUE_FORCE_INLINE void dot4_u7i8(R& acc, __m128i a, __m128i b) {
		__m128i prod = _mm_maddubs_epi16(a, b);
		acc += reinterpret_cast<R>(_mm_madd_epi16(prod, _mm_set1_epi16(1)));
	}
	static NNUE_FORCE_INLINE void dot4_i8i8(R& acc, __m128i a, __m128i b) {
		const __m128i hi = _mm_set1_epi8(static_cast<char>(0x80));
		const __m128i one = _mm_set1_epi16(1);
		__m128i msb = _mm_maddubs_epi16(_mm_and_si128(a, hi), b);
		__m128i low7 = _mm_maddubs_epi16(_mm_andnot_si128(hi, a), b);
		acc += reinterpret_cast<R>(_mm_madd_epi16(low7, one)) - reinterpret_cast<R>(_mm_madd_epi16(msb, one));
	}
	static NNUE_FORCE_INLINE void dot2_i16(R& acc, __m128i a, __m128i b) {
		acc += reinterpret_cast<R>(_mm_madd_epi16(a, b));
	}
};
#else
struct AccOp {
	using R = __m128i;

	static NNUE_FORCE_INLINE R fromI32(__m128i v) {
		return v;
	}
	static NNUE_FORCE_INLINE __m128i toI32(R v) {
		return v;
	}
	static NNUE_FORCE_INLINE void dot4_u7i8(R& acc, __m128i a, __m128i b) {
		__m128i prod = _mm_maddubs_epi16(a, b);
		acc = _mm_add_epi32(acc, _mm_madd_epi16(prod, _mm_set1_epi16(1)));
	}
	static NNUE_FORCE_INLINE void dot4_i8i8(R& acc, __m128i a, __m128i b) {
		const __m128i hi = _mm_set1_epi8(static_cast<char>(0x80));
		const __m128i one = _mm_set1_epi16(1);
		__m128i msb = _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(a, hi), b), one);
		__m128i low7 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_andnot_si128(hi, a), b), one);
		acc = _mm_add_epi32(acc, _mm_sub_epi32(low7, msb));
	}
	static NNUE_FORCE_INLINE void dot2_i16(R& acc, __m128i a, __m128i b) {
		acc = _mm_add_epi32(acc, _mm_madd_epi16(a, b));
	}
};
#endif

template <int OutSize, int InSize, int ChunkSize, typename T> void transposeChunks(T weight[OutSize * InSize]) {
	static_assert(InSize % ChunkSize == 0);
	T scrambled[OutSize * InSize];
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
	const __m128i zero = _mm_setzero_si128();
	for (int i = 0; i < Size; i += 16) {
		__m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(in + i + 0));
		__m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(in + i + 4));
		__m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(in + i + 8));
		__m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(in + i + 12));
		__m128i p01 = _mm_packs_epi32(v0, v1);
		__m128i p23 = _mm_packs_epi32(v2, v3);
		if constexpr (Shift > 0) {
			p01 = _mm_srai_epi16(p01, Shift);
			p23 = _mm_srai_epi16(p23, Shift);
		}
		__m128i res = _mm_packs_epi16(p01, p23);
		if constexpr (!NoReLU)
			res = _mm_max_epi8(res, zero);
		_mm_store_si128(reinterpret_cast<__m128i*>(out + i), res);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U7I8(int8_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 16 == 0);
	for (int i = 0; i < OutSize; i += 16) {
		__m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(u7 + 2 * i + 0));
		__m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(u7 + 2 * i + 16));
		__m128i b0 = _mm_load_si128(reinterpret_cast<const __m128i*>(i8 + 2 * i + 0));
		__m128i b1 = _mm_load_si128(reinterpret_cast<const __m128i*>(i8 + 2 * i + 16));
		__m128i d0 = _mm_srai_epi16(_mm_maddubs_epi16(a0, b0), 7);
		__m128i d1 = _mm_srai_epi16(_mm_maddubs_epi16(a1, b1), 7);
		_mm_store_si128(reinterpret_cast<__m128i*>(out + i), _mm_packs_epi16(d0, d1));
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
		AccOp::R acc[TileN];
		for (int t = 0; t < TileN; ++t)
			acc[t] = AccOp::fromI32(_mm_load_si128(reinterpret_cast<const __m128i*>(bias + (j0 + t) * 4)));

		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, in + i * 4, sizeof(packed));
			const __m128i in0 = _mm_set1_epi32(packed);
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const __m128i wt = _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + (j0 + t) * 16));
				if constexpr (SignedInput)
					AccOp::dot4_i8i8(acc[t], in0, wt);
				else
					AccOp::dot4_u7i8(acc[t], in0, wt);
			}
		}

		for (int t = 0; t < TileN; ++t)
			_mm_store_si128(reinterpret_cast<__m128i*>(out + (j0 + t) * 4), AccOp::toI32(acc[t]));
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

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType& valueSum) {
	for (int off = 0; off < FeatureDim; off += 4) {
		__m128i acc = _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[0][0].data() + off));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[0][1].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[0][2].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[1][0].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[1][1].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[1][2].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[2][0].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[2][1].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[2][2].data() + off)));
		_mm_store_si128(reinterpret_cast<__m128i*>(global + off), acc);
	}
}

NNUE_FORCE_INLINE float scorePolicy16(__m128i a0, __m128i a1, __m128i a2, __m128i a3, const __m128 outW[4],
									  float outBias) {
	const __m128i zero = _mm_setzero_si128();
	const __m128 p0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_max_epi32(a0, zero)), outW[0]);
	const __m128 p1 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_max_epi32(a1, zero)), outW[1]);
	const __m128 p2 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_max_epi32(a2, zero)), outW[2]);
	const __m128 p3 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_max_epi32(a3, zero)), outW[3]);
	// Exact IEEE-754 order matching scalar/AVX2/AVX512: s8 = (p0+p2, p1+p3), s4 = s8_lo + s8_hi,
	// final = ((s4[0] + s4[2]) + (s4[1] + s4[3])) + bias.
	const __m128 s4 = _mm_add_ps(_mm_add_ps(p0, p2), _mm_add_ps(p1, p3));
	const __m128 hi = _mm_movehl_ps(s4, s4);
	const __m128 pair = _mm_add_ps(s4, hi); // [s4[0]+s4[2], s4[1]+s4[3], ...]
	const __m128 shuf = _mm_shuffle_ps(pair, pair, _MM_SHUFFLE(1, 1, 1, 1));
	return _mm_cvtss_f32(_mm_add_ss(pair, shuf)) + outBias;
}

NNUE_FORCE_INLINE void accumulateConvAndValue(const Weight& w, int cx, int cy, __m128i oldFeats[8], __m128i newFeats[8],
											  std::array<int16_t, FeatDWConvDim>* deltaConv,
											  ValueSumType& valueSumNew) {
	for (int b = 0; b < 4; ++b) {
		oldFeats[b] = _mm_slli_epi16(oldFeats[b], 2);
		newFeats[b] = _mm_slli_epi16(newFeats[b], 2);
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 4; ++b) {
				const __m128i convW = _mm_load_si128(reinterpret_cast<const __m128i*>(convWeightBase + b * 8));
				const __m128i delta =
					_mm_sub_epi16(_mm_mulhi_epi16(convW, newFeats[b]), _mm_mulhi_epi16(convW, oldFeats[b]));
				__m128i* dst = reinterpret_cast<__m128i*>(convPtr + b * 8);
				_mm_store_si128(dst, _mm_add_epi16(_mm_load_si128(dst), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 4; b < 8; ++b) {
		const __m128i diff = _mm_sub_epi16(newFeats[b], oldFeats[b]);
		const __m128i d0 = _mm_cvtepi16_epi32(diff);
		const __m128i d1 = _mm_cvtepi16_epi32(_mm_srli_si128(diff, 8));
		__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
		__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
		_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), d0));
		_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), d1));
	}
}

} // namespace

const char* isaName() {
	return "SSE4.1 native";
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
	const __m128i zero = _mm_setzero_si128();
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			for (int b = 0; b < 8; ++b) {
				__m128i sum = zero;
				for (int dir = 0; dir < 4; ++dir) {
					const int m = dir / 2;
					const int cb = w.mapping_index[m][indexTable[innerIdx][dir]];
					sum =
						_mm_add_epi16(sum, _mm_load_si128(reinterpret_cast<const __m128i*>(w.codebook[m][cb] + b * 8)));
				}
				_mm_store_si128(reinterpret_cast<__m128i*>(ms + b * 8), sum);
			}

			for (int b = 0; b < 4; ++b) {
				__m128i feat = _mm_slli_epi16(
					_mm_max_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(ms + b * 8)), zero), 2);
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const __m128i convW = _mm_load_si128(
							reinterpret_cast<const __m128i*>(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 8));
						__m128i* dst = reinterpret_cast<__m128i*>(mapConv[outerIdx].data() + b * 8);
						_mm_store_si128(dst, _mm_add_epi16(_mm_load_si128(dst), _mm_mulhi_epi16(convW, feat)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 4; b < 8; ++b) {
				const __m128i feat = _mm_max_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(ms + b * 8)), zero);
				__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
				__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
				_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), _mm_cvtepi16_epi32(feat)));
				_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), _mm_cvtepi16_epi32(_mm_srli_si128(feat, 8))));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 0; b < 4; ++b) {
				const __m128i feat = _mm_max_epi16(
					_mm_load_si128(reinterpret_cast<const __m128i*>(mapConv[outerIdx].data() + b * 8)), zero);
				__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
				__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
				_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), _mm_cvtepi16_epi32(feat)));
				_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), _mm_cvtepi16_epi32(_mm_srli_si128(feat, 8))));
			}
		}
	}
}

void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerNewCb[4], const OnePointChange* changes, int changeCount,
					   std::array<int16_t, FeatureDim>* mapSum, std::array<int16_t, FeatDWConvDim>* deltaConv,
					   const ValueSumType& valueSumOld, ValueSumType& valueSumNew) {
	const __m128i zero = _mm_setzero_si128();
	for (int gi = 0; gi < ValueGroupGrid; ++gi)
		for (int gj = 0; gj < ValueGroupGrid; ++gj)
			for (int off = 0; off < FeatureDim; off += 4)
				_mm_store_si128(
					reinterpret_cast<__m128i*>(valueSumNew.group[gi][gj].data() + off),
					_mm_load_si128(reinterpret_cast<const __m128i*>(valueSumOld.group[gi][gj].data() + off)));

	{
		const int16_t* cb0 = w.codebook[0][centerNewCb[0]];
		const int16_t* cb1 = w.codebook[0][centerNewCb[1]];
		const int16_t* cb2 = w.codebook[1][centerNewCb[2]];
		const int16_t* cb3 = w.codebook[1][centerNewCb[3]];
		__m128i oldFeats[8], newFeats[8];
		for (int b = 0; b < 8; ++b) {
			const int off = b * 8;
			oldFeats[b] = _mm_load_si128(reinterpret_cast<const __m128i*>(mapSum[centerOldIdx].data() + off));
			const __m128i sum01 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(cb0 + off)),
												_mm_load_si128(reinterpret_cast<const __m128i*>(cb1 + off)));
			const __m128i sum23 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(cb2 + off)),
												_mm_load_si128(reinterpret_cast<const __m128i*>(cb3 + off)));
			const __m128i cur = _mm_add_epi16(sum01, sum23);
			_mm_store_si128(reinterpret_cast<__m128i*>(mapSum[centerNewIdx].data() + off), cur);
			oldFeats[b] = _mm_max_epi16(oldFeats[b], zero);
			newFeats[b] = _mm_max_epi16(cur, zero);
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
		__m128i oldFeats[8], newFeats[8];
		for (int b = 0; b < 8; ++b) {
			const int off = b * 8;
			const __m128i oldM =
				_mm_load_si128(reinterpret_cast<const __m128i*>(w.codebook[c.mappingIdx][c.oldCodebookIdx] + off));
			const __m128i newM =
				_mm_load_si128(reinterpret_cast<const __m128i*>(w.codebook[c.mappingIdx][c.newCodebookIdx] + off));
			oldFeats[b] = _mm_load_si128(reinterpret_cast<const __m128i*>(mapSum[c.oldMapIdx].data() + off));
			newFeats[b] = _mm_add_epi16(_mm_sub_epi16(oldFeats[b], oldM), newM);
			_mm_store_si128(reinterpret_cast<__m128i*>(mapSum[c.newMapIdx].data() + off), newFeats[b]);
			oldFeats[b] = _mm_max_epi16(oldFeats[b], zero);
			newFeats[b] = _mm_max_epi16(newFeats[b], zero);
		}
		accumulateConvAndValue(w, c.x, c.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	const __m128i zero = _mm_setzero_si128();

	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;

		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		__m128i acc[8];
		for (int t = 0; t < 8; ++t)
			acc[t] = _mm_load_si128(reinterpret_cast<const __m128i*>(vGroup + t * 4));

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
				const __m128i oldF0 = _mm_load_si128(reinterpret_cast<const __m128i*>(mapConv[old0].data() + off));
				const __m128i oldF1 = _mm_load_si128(reinterpret_cast<const __m128i*>(mapConv[old1].data() + off));
				const __m128i delF0 = _mm_load_si128(reinterpret_cast<const __m128i*>(deltaConv[o0].data() + off));
				const __m128i delF1 = _mm_load_si128(reinterpret_cast<const __m128i*>(deltaConv[o1].data() + off));
				_mm_store_si128(reinterpret_cast<__m128i*>(deltaConv[o0].data() + off), zero);
				_mm_store_si128(reinterpret_cast<__m128i*>(deltaConv[o1].data() + off), zero);
				const __m128i newF0 = _mm_add_epi16(oldF0, delF0);
				const __m128i newF1 = _mm_add_epi16(oldF1, delF1);
				_mm_store_si128(reinterpret_cast<__m128i*>(mapConv[newMapConvIdx].data() + off), newF0);
				_mm_store_si128(reinterpret_cast<__m128i*>(mapConv[newMapConvIdx + 1].data() + off), newF1);
				const __m128i df0 = _mm_sub_epi16(_mm_max_epi16(newF0, zero), _mm_max_epi16(oldF0, zero));
				const __m128i df1 = _mm_sub_epi16(_mm_max_epi16(newF1, zero), _mm_max_epi16(oldF1, zero));
				acc[2 * b + 0] =
					_mm_add_epi32(acc[2 * b + 0], _mm_add_epi32(_mm_cvtepi16_epi32(df0), _mm_cvtepi16_epi32(df1)));
				acc[2 * b + 1] =
					_mm_add_epi32(acc[2 * b + 1], _mm_add_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(df0, 8)),
																_mm_cvtepi16_epi32(_mm_srli_si128(df1, 8))));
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
				const __m128i oldF =
					_mm_load_si128(reinterpret_cast<const __m128i*>(mapConv[oldMapConvIdx].data() + off));
				const __m128i delF = _mm_load_si128(reinterpret_cast<const __m128i*>(deltaConv[outerIdx].data() + off));
				_mm_store_si128(reinterpret_cast<__m128i*>(deltaConv[outerIdx].data() + off), zero);
				const __m128i newF = _mm_add_epi16(oldF, delF);
				_mm_store_si128(reinterpret_cast<__m128i*>(mapConv[newMapConvIdx].data() + off), newF);
				const __m128i df = _mm_sub_epi16(_mm_max_epi16(newF, zero), _mm_max_epi16(oldF, zero));
				acc[2 * b + 0] = _mm_add_epi32(acc[2 * b + 0], _mm_cvtepi16_epi32(df));
				acc[2 * b + 1] = _mm_add_epi32(acc[2 * b + 1], _mm_cvtepi16_epi32(_mm_srli_si128(df, 8)));
			}
			++newMapConvIdx;
		}

		for (int t = 0; t < 8; ++t)
			_mm_store_si128(reinterpret_cast<__m128i*>(vGroup + t * 4), acc[t]);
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
	starBlock<ValueDim, FeatureDim>(group1[0][0], group0[0][0], bucket.value_corner);
	starBlock<ValueDim, FeatureDim>(group1[0][2], group0[0][2], bucket.value_corner);
	starBlock<ValueDim, FeatureDim>(group1[2][0], group0[2][0], bucket.value_corner);
	starBlock<ValueDim, FeatureDim>(group1[2][2], group0[2][2], bucket.value_corner);

	starBlock<ValueDim, FeatureDim>(group1[0][1], group0[0][1], bucket.value_edge);
	starBlock<ValueDim, FeatureDim>(group1[1][0], group0[1][0], bucket.value_edge);
	starBlock<ValueDim, FeatureDim>(group1[1][2], group0[1][2], bucket.value_edge);
	starBlock<ValueDim, FeatureDim>(group1[2][1], group0[2][1], bucket.value_edge);

	starBlock<ValueDim, FeatureDim>(group1[1][1], group0[1][1], bucket.value_center);

	alignas(16) int8_t group2[2][2][ValueDim];
	for (int off = 0; off < ValueDim; off += 16) {
		const __m128i v00 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[0][0] + off));
		const __m128i v01 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[0][1] + off));
		const __m128i v02 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[0][2] + off));
		const __m128i v10 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[1][0] + off));
		const __m128i v11 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[1][1] + off));
		const __m128i v12 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[1][2] + off));
		const __m128i v20 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[2][0] + off));
		const __m128i v21 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[2][1] + off));
		const __m128i v22 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[2][2] + off));

		const __m128i a01 = _mm_avg_epu8(v00, v01);
		const __m128i a11 = _mm_avg_epu8(v10, v11);
		const __m128i b01 = _mm_avg_epu8(v01, v02);
		const __m128i b11 = _mm_avg_epu8(v11, v12);
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[0][0] + off), _mm_avg_epu8(a01, a11));
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[0][1] + off), _mm_avg_epu8(b01, b11));
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[1][0] + off), _mm_avg_epu8(a11, _mm_avg_epu8(v20, v21)));
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[1][1] + off), _mm_avg_epu8(b11, _mm_avg_epu8(v21, v22)));
	}

	starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim, group2[0][0], bucket.value_quad);
	starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 1 * ValueDim, group2[0][1], bucket.value_quad);
	starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 2 * ValueDim, group2[1][0], bucket.value_quad);
	starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 3 * ValueDim, group2[1][1], bucket.value_quad);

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
	for (int i = 0; i < DynWSize; i += 8) {
		__m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + i + 0));
		__m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + i + 4));
		_mm_store_si128(reinterpret_cast<__m128i*>(pwconvW + i), _mm_packs_epi32(lo, hi));
	}

	const AccOp::R b0 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 0)), 7));
	const AccOp::R b1 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 4)), 7));
	const AccOp::R b2 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 8)), 7));
	const AccOp::R b3 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 12)), 7));

	__m128 outW[4];
	for (int t = 0; t < 4; ++t)
		outW[t] = _mm_loadu_ps(bucket.policy_output_weight + t * 4);
	const float outBias = bucket.policy_output_bias;
	const __m128i zero = _mm_setzero_si128();

	// 2-way batched policy scoring: 8 accumulator XMMs fit cleanly in 16 XMM registers,
	// halving dynamic-weight loads relative to 1-by-1 evaluation.
	int i = 0;
	for (; i + 1 < count; i += 2) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 1]]]].data();

		AccOp::R a00 = b0, a01 = b1, a02 = b2, a03 = b3;
		AccOp::R a10 = b0, a11 = b1, a12 = b2, a13 = b3;
		for (int c = 0; c < PolicyDim / 2; ++c) {
			int32_t v0, v1;
			std::memcpy(&v0, p0 + c * 2, 4);
			std::memcpy(&v1, p1 + c * 2, 4);
			const __m128i in0 = _mm_max_epi16(_mm_set1_epi32(v0), zero);
			const __m128i in1 = _mm_max_epi16(_mm_set1_epi32(v1), zero);
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			const __m128i w0 = _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 0));
			const __m128i w1 = _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 8));
			const __m128i w2 = _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 16));
			const __m128i w3 = _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 24));
			AccOp::dot2_i16(a00, in0, w0);
			AccOp::dot2_i16(a10, in1, w0);
			AccOp::dot2_i16(a01, in0, w1);
			AccOp::dot2_i16(a11, in1, w1);
			AccOp::dot2_i16(a02, in0, w2);
			AccOp::dot2_i16(a12, in1, w2);
			AccOp::dot2_i16(a03, in0, w3);
			AccOp::dot2_i16(a13, in1, w3);
		}
		scores[i + 0] =
			scorePolicy16(AccOp::toI32(a00), AccOp::toI32(a01), AccOp::toI32(a02), AccOp::toI32(a03), outW, outBias);
		scores[i + 1] =
			scorePolicy16(AccOp::toI32(a10), AccOp::toI32(a11), AccOp::toI32(a12), AccOp::toI32(a13), outW, outBias);
	}
	if (i < count) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i]]]].data();
		AccOp::R a0 = b0, a1 = b1, a2 = b2, a3 = b3;
		for (int c = 0; c < PolicyDim / 2; ++c) {
			int32_t v0;
			std::memcpy(&v0, p0 + c * 2, 4);
			const __m128i in0 = _mm_max_epi16(_mm_set1_epi32(v0), zero);
			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			AccOp::dot2_i16(a0, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 0)));
			AccOp::dot2_i16(a1, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 8)));
			AccOp::dot2_i16(a2, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 16)));
			AccOp::dot2_i16(a3, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 24)));
		}
		scores[i] =
			scorePolicy16(AccOp::toI32(a0), AccOp::toI32(a1), AccOp::toI32(a2), AccOp::toI32(a3), outW, outBias);
	}
}

namespace {

template <int F> inline void sumMix10ValueGroups(int32_t global[F], const mix10::ValueSumType<F>& valueSum) {
	for (int off = 0; off < F; off += 4) {
		__m128i acc = _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[0][0].data() + off));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[0][1].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[0][2].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[1][0].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[1][1].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[1][2].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[2][0].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[2][1].data() + off)));
		acc = _mm_add_epi32(acc, _mm_load_si128(reinterpret_cast<const __m128i*>(valueSum.group[2][2].data() + off)));
		_mm_store_si128(reinterpret_cast<__m128i*>(global + off), acc);
	}
}

template <int F>
NNUE_FORCE_INLINE void
accumulateMix10ConvAndValue(const mix10::Weight<F>& w, int cx, int cy, __m128i oldFeats[F / 8], __m128i newFeats[F / 8],
							std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
	constexpr int NumVecs = F / 8;
	for (int b = 0; b < 4; ++b) {
		oldFeats[b] = _mm_slli_epi16(oldFeats[b], 2);
		newFeats[b] = _mm_slli_epi16(newFeats[b], 2);
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 4; ++b) {
				const __m128i convW = _mm_load_si128(reinterpret_cast<const __m128i*>(convWeightBase + b * 8));
				const __m128i delta =
					_mm_sub_epi16(_mm_mulhi_epi16(convW, newFeats[b]), _mm_mulhi_epi16(convW, oldFeats[b]));
				__m128i* dst = reinterpret_cast<__m128i*>(convPtr + b * 8);
				_mm_store_si128(dst, _mm_add_epi16(_mm_load_si128(dst), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 4; b < NumVecs; ++b) {
		const __m128i diff = _mm_sub_epi16(newFeats[b], oldFeats[b]);
		const __m128i d0 = _mm_cvtepi16_epi32(diff);
		const __m128i d1 = _mm_cvtepi16_epi32(_mm_srli_si128(diff, 8));
		__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
		__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
		_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), d0));
		_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), d1));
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

	alignas(16) int32_t layer1i32[mix10::ValueDim];
	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, F, false>(layer1i32, layer0, bucket.value_small_l1.weight, bucket.value_small_l1.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	alignas(16) int32_t layer2i32[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer2i32, layer1, bucket.value_small_l2.weight,
													  bucket.value_small_l2.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(valueSum.small_value_feature.data(), layer2i32);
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

	alignas(16) int32_t gatei32[F * 2];
	alignas(16) int8_t gate[F * 2];
	linearI8<F * 2, mix10::ValueDim, false>(gatei32, valueSum.small_value_feature.data(), bucket.value_gate.weight,
											bucket.value_gate.bias);
	creluI32ToI8<F * 2, 7, true>(gate, gatei32);

	alignas(16) int8_t group0[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i) {
		for (int j = 0; j < ValueGroupGrid; ++j) {
			dot2U7I8<F / 2>(group0[i][j], group0In[i][j], gate);
			dot2U7I8<F / 2>(group0[i][j] + F / 2, group0In[i][j], gate + F);
		}
	}

	auto runGroup = [](int8_t out[mix10::ValueDim], const int8_t in[F], const FCWeight<mix10::ValueDim, F>& fc) {
		alignas(16) int32_t tmp[mix10::ValueDim];
		linearI8<mix10::ValueDim, F, true>(tmp, in, fc.weight, fc.bias);
		creluI32ToI8<mix10::ValueDim, 7, false>(out, tmp);
	};

	alignas(16) int8_t group1[ValueGroupGrid][ValueGroupGrid][mix10::ValueDim];
	runGroup(group1[0][0], group0[0][0], bucket.value_corner);
	runGroup(group1[0][2], group0[0][2], bucket.value_corner);
	runGroup(group1[2][0], group0[2][0], bucket.value_corner);
	runGroup(group1[2][2], group0[2][2], bucket.value_corner);
	runGroup(group1[0][1], group0[0][1], bucket.value_edge);
	runGroup(group1[1][0], group0[1][0], bucket.value_edge);
	runGroup(group1[1][2], group0[1][2], bucket.value_edge);
	runGroup(group1[2][1], group0[2][1], bucket.value_edge);
	runGroup(group1[1][1], group0[1][1], bucket.value_center);

	alignas(16) int8_t group2[2][2][mix10::ValueDim];
	for (int off = 0; off < mix10::ValueDim; off += 16) {
		const __m128i v00 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[0][0] + off));
		const __m128i v01 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[0][1] + off));
		const __m128i v02 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[0][2] + off));
		const __m128i v10 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[1][0] + off));
		const __m128i v11 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[1][1] + off));
		const __m128i v12 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[1][2] + off));
		const __m128i v20 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[2][0] + off));
		const __m128i v21 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[2][1] + off));
		const __m128i v22 = _mm_load_si128(reinterpret_cast<const __m128i*>(group1[2][2] + off));

		const __m128i a01 = _mm_avg_epu8(v00, v01);
		const __m128i a11 = _mm_avg_epu8(v10, v11);
		const __m128i b01 = _mm_avg_epu8(v01, v02);
		const __m128i b11 = _mm_avg_epu8(v11, v12);
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[0][0] + off), _mm_avg_epu8(a01, a11));
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[0][1] + off), _mm_avg_epu8(b01, b11));
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[1][0] + off), _mm_avg_epu8(a11, _mm_avg_epu8(v20, v21)));
		_mm_store_si128(reinterpret_cast<__m128i*>(group2[1][1] + off), _mm_avg_epu8(b11, _mm_avg_epu8(v21, v22)));
	}

	alignas(16) int8_t layer0[mix10::ValueDim * 5];
	std::memcpy(layer0, valueSum.small_value_feature.data(), mix10::ValueDim);
	auto runQuad = [&](int q, const int8_t in[mix10::ValueDim]) {
		alignas(16) int32_t tmp[mix10::ValueDim];
		linearI8<mix10::ValueDim, mix10::ValueDim, false>(tmp, in, bucket.value_quad.weight, bucket.value_quad.bias);
		creluI32ToI8<mix10::ValueDim, 7, false>(layer0 + (1 + q) * mix10::ValueDim, tmp);
	};
	runQuad(0, group2[0][0]);
	runQuad(1, group2[0][1]);
	runQuad(2, group2[1][0]);
	runQuad(3, group2[1][1]);

	alignas(16) int32_t layer1i32[mix10::ValueDim];
	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim * 5, false>(layer1i32, layer0, bucket.value_l1.weight,
														  bucket.value_l1.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	alignas(16) int32_t layer2i32[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer2i32, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(valueSum.large_value_feature.data(), layer2i32);
	valueSum.large_valid = true;
}

} // namespace

template <int F> void preprocessMix10Weights(mix10::Weight<F>& w) {
	for (int bucketIdx = 0; bucketIdx < mix10::NumHeadBucket; ++bucketIdx) {
		auto& b = w.buckets[bucketIdx];

		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.policy_small_pwconv_weight_1.weight);
		transposeDynamicWeightRows<mix10::PolicySOutDim, mix10::PolicySInDim, 2, mix10::ValueDim>(
			b.policy_small_pwconv_weight_2.weight, b.policy_small_pwconv_weight_2.bias);
		transposeChunks<mix10::PolicySOutDim*(mix10::PolicySInDim + 1), mix10::ValueDim, 4>(
			b.policy_small_pwconv_weight_2.weight);

		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.policy_large_pwconv_weight_0.weight);
		transposeDynamicWeightRows<mix10::PolicyLMidDim, mix10::PolicyLInDim, 2, mix10::ValueDim>(
			b.policy_large_pwconv_weight_1.weight, b.policy_large_pwconv_weight_1.bias);
		transposeChunks<mix10::PolicyLMidDim*(mix10::PolicyLInDim + 1), mix10::ValueDim, 4>(
			b.policy_large_pwconv_weight_1.weight);

		transposeDynamicWeightRows<mix10::PolicyLOutDim, mix10::PolicyLMidDim, 2, mix10::ValueDim>(
			b.policy_large_pwconv_weight_2.weight, b.policy_large_pwconv_weight_2.bias);
		transposeChunks<mix10::PolicyLOutDim*(mix10::PolicyLMidDim + 1), mix10::ValueDim, 4>(
			b.policy_large_pwconv_weight_2.weight);

		transposeChunks<mix10::ValueDim, F, 4>(b.value_small_l1.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.value_small_l2.weight);
		transposeChunks<4, mix10::ValueDim, 4>(b.value_small_l3.weight);

		transposeChunks<F * 2, mix10::ValueDim, 4>(b.value_gate.weight);
		transposeChunks<mix10::ValueDim, F, 4>(b.value_corner.weight);
		transposeChunks<mix10::ValueDim, F, 4>(b.value_edge.weight);
		transposeChunks<mix10::ValueDim, F, 4>(b.value_center.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.value_quad.weight);

		transposeChunks<mix10::ValueDim, mix10::ValueDim * 5, 4>(b.value_l1.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.value_l2.weight);
		transposeChunks<4, mix10::ValueDim, 4>(b.value_l3.weight);
	}
}

template <int F>
void mix10AccumInit(const mix10::Weight<F>& w, const std::array<uint32_t, 4>* indexTable,
					std::array<int16_t, F>* mapSum, std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
					mix10::ValueSumType<F>& valueSum0) {
	constexpr int NumVecs = F / 8;
	const __m128i zero = _mm_setzero_si128();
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

			__m128i feat[NumVecs];
			for (int b = 0; b < NumVecs; ++b) {
				__m128i s = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(r0 + b * 8)),
										  _mm_load_si128(reinterpret_cast<const __m128i*>(r1 + b * 8)));
				__m128i t = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(r2 + b * 8)),
										  _mm_load_si128(reinterpret_cast<const __m128i*>(r3 + b * 8)));
				s = _mm_add_epi16(s, t);
				_mm_store_si128(reinterpret_cast<__m128i*>(ms + b * 8), s);
				feat[b] = _mm_max_epi16(s, zero);
			}

			for (int b = 0; b < 4; ++b) {
				const __m128i convIn = _mm_slli_epi16(feat[b], 2);
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const __m128i convW = _mm_load_si128(
							reinterpret_cast<const __m128i*>(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 8));
						__m128i* dst = reinterpret_cast<__m128i*>(mapConv[outerIdx].data() + b * 8);
						_mm_store_si128(dst, _mm_add_epi16(_mm_load_si128(dst), _mm_mulhi_epi16(convW, convIn)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 4; b < NumVecs; ++b) {
				const __m128i d0 = _mm_cvtepi16_epi32(feat[b]);
				const __m128i d1 = _mm_cvtepi16_epi32(_mm_srli_si128(feat[b], 8));
				__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
				__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
				_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), d0));
				_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), d1));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const int16_t* mc = mapConv[outerIdx].data();
			for (int b = 0; b < 4; ++b) {
				const __m128i r = _mm_max_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(mc + b * 8)), zero);
				const __m128i d0 = _mm_cvtepi16_epi32(r);
				const __m128i d1 = _mm_cvtepi16_epi32(_mm_srli_si128(r, 8));
				__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
				__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
				_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), d0));
				_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), d1));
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
	const __m128i zero = _mm_setzero_si128();
	std::memcpy(valueSumNew.group, valueSumOld.group, sizeof(valueSumNew.group));
	valueSumNew.small_valid = false;
	valueSumNew.large_valid = false;

	{
		__m128i oldFeats[NumVecs];
		__m128i newFeats[NumVecs];
		const int16_t* oldSrc = mapSum[centerOldIdx].data();
		int16_t* newDst = mapSum[centerNewIdx].data();
		for (int b = 0; b < NumVecs; ++b) {
			const __m128i oldV = _mm_load_si128(reinterpret_cast<const __m128i*>(oldSrc + b * 8));
			__m128i cur = oldV;
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldRow[dir] != centerNewRow[dir]) {
					const int m = dir / 2;
					const __m128i subV =
						_mm_load_si128(reinterpret_cast<const __m128i*>(w.rowPtr(m, centerOldRow[dir]) + b * 8));
					const __m128i addV =
						_mm_load_si128(reinterpret_cast<const __m128i*>(w.rowPtr(m, centerNewRow[dir]) + b * 8));
					cur = _mm_add_epi16(_mm_sub_epi16(cur, subV), addV);
				}
			}
			_mm_store_si128(reinterpret_cast<__m128i*>(newDst + b * 8), cur);
			oldFeats[b] = _mm_max_epi16(oldV, zero);
			newFeats[b] = _mm_max_epi16(cur, zero);
		}
		accumulateMix10ConvAndValue<F>(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	for (int i = 0; i < changeCount; ++i) {
		const mix10::OnePointChange& ch = changes[i];
		const int16_t* oldRow = w.rowPtr(ch.mappingIdx, ch.oldRowIdx);
		const int16_t* newRow = w.rowPtr(ch.mappingIdx, ch.newRowIdx);
		const int16_t* oldSrc = mapSum[ch.oldMapIdx].data();
		int16_t* newDst = mapSum[ch.newMapIdx].data();
		__m128i oldFeats[NumVecs];
		__m128i newFeats[NumVecs];
		for (int b = 0; b < NumVecs; ++b) {
			const __m128i oldV = _mm_load_si128(reinterpret_cast<const __m128i*>(oldSrc + b * 8));
			const __m128i subV = _mm_load_si128(reinterpret_cast<const __m128i*>(oldRow + b * 8));
			const __m128i addV = _mm_load_si128(reinterpret_cast<const __m128i*>(newRow + b * 8));
			const __m128i newV = _mm_add_epi16(_mm_sub_epi16(oldV, subV), addV);
			_mm_store_si128(reinterpret_cast<__m128i*>(newDst + b * 8), newV);
			oldFeats[b] = _mm_max_epi16(oldV, zero);
			newFeats[b] = _mm_max_epi16(newV, zero);
		}
		accumulateMix10ConvAndValue<F>(w, ch.x, ch.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

template <int F>
int mix10AccumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
						   std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
						   std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
	const __m128i zero = _mm_setzero_si128();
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
				const __m128i oldV = _mm_load_si128(reinterpret_cast<const __m128i*>(oldRow + b * 8));
				const __m128i delV = _mm_load_si128(reinterpret_cast<const __m128i*>(delRow + b * 8));
				_mm_store_si128(reinterpret_cast<__m128i*>(delRow + b * 8), zero);
				const __m128i newV = _mm_add_epi16(oldV, delV);
				_mm_store_si128(reinterpret_cast<__m128i*>(newRow + b * 8), newV);
				const __m128i diff = _mm_sub_epi16(_mm_max_epi16(newV, zero), _mm_max_epi16(oldV, zero));
				__m128i* p0 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 0) * 4);
				__m128i* p1 = reinterpret_cast<__m128i*>(vGroup + (2 * b + 1) * 4);
				_mm_store_si128(p0, _mm_add_epi32(_mm_load_si128(p0), _mm_cvtepi16_epi32(diff)));
				_mm_store_si128(p1, _mm_add_epi32(_mm_load_si128(p1), _mm_cvtepi16_epi32(_mm_srli_si128(diff, 8))));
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
	linearI8<4, mix10::ValueDim, false>(layer3i32, valueSum.small_value_feature.data(), bucket.value_small_l3.weight,
										bucket.value_small_l3.bias);
	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

template <int F>
std::tuple<float, float, float> mix10EvalValueLarge(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	updateMix10SharedLarge<F>(valueSum, bucket);
	alignas(16) int32_t layer3i32[4];
	linearI8<4, mix10::ValueDim, false>(layer3i32, valueSum.large_value_feature.data(), bucket.value_l3.weight,
										bucket.value_l3.bias);
	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

template <int F>
void mix10EvalPolicySmall(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedSmall<F>(valueSum, bucket);

	alignas(16) int32_t layer1i32[mix10::ValueDim];
	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer1i32, valueSum.small_value_feature.data(),
													  bucket.policy_small_pwconv_weight_1.weight,
													  bucket.policy_small_pwconv_weight_1.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	constexpr int DynWSize = mix10::PolicySOutDim * mix10::PolicySInDim;
	alignas(16) int32_t layer2i32[DynWSize + mix10::PolicySOutDim];
	alignas(16) int16_t pwW[DynWSize];
	linearI8<DynWSize + mix10::PolicySOutDim, mix10::ValueDim, false>(
		layer2i32, layer1, bucket.policy_small_pwconv_weight_2.weight, bucket.policy_small_pwconv_weight_2.bias);
	for (int i = 0; i < DynWSize; i += 8) {
		__m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + i + 0));
		__m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + i + 4));
		_mm_store_si128(reinterpret_cast<__m128i*>(pwW + i), _mm_packs_epi32(lo, hi));
	}

	const AccOp::R b0 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 0)), 7));
	const AccOp::R b1 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 4)), 7));
	const AccOp::R b2 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 8)), 7));
	const AccOp::R b3 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynWSize + 12)), 7));

	__m128 outW[4];
	for (int t = 0; t < 4; ++t)
		outW[t] = _mm_loadu_ps(bucket.policy_small_output_weight + t * 4);
	const float outBias = bucket.policy_small_output_bias;
	const __m128i zero = _mm_setzero_si128();

	for (int idx = 0; idx < count; ++idx) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[idx]]]].data();
		AccOp::R a0 = b0, a1 = b1, a2 = b2, a3 = b3;
		for (int c = 0; c < mix10::PolicySInDim / 2; ++c) {
			int32_t v0;
			std::memcpy(&v0, p0 + c * 2, 4);
			const __m128i in0 = _mm_max_epi16(_mm_set1_epi32(v0), zero);
			const int16_t* wBase = pwW + c * mix10::PolicySOutDim * 2;
			AccOp::dot2_i16(a0, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 0)));
			AccOp::dot2_i16(a1, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 8)));
			AccOp::dot2_i16(a2, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 16)));
			AccOp::dot2_i16(a3, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 24)));
		}
		scores[idx] =
			scorePolicy16(AccOp::toI32(a0), AccOp::toI32(a1), AccOp::toI32(a2), AccOp::toI32(a3), outW, outBias);
	}
}

template <int F>
void mix10EvalPolicyLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedLarge<F>(valueSum, bucket);

	alignas(16) int32_t layer1i32[mix10::ValueDim];
	alignas(16) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer1i32, valueSum.large_value_feature.data(),
													  bucket.policy_large_pwconv_weight_0.weight,
													  bucket.policy_large_pwconv_weight_0.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	constexpr int DynW1Size = mix10::PolicyLMidDim * mix10::PolicyLInDim;
	alignas(16) int32_t layer2i32[DynW1Size + mix10::PolicyLMidDim];
	alignas(16) int16_t pw1W[DynW1Size];
	linearI8<DynW1Size + mix10::PolicyLMidDim, mix10::ValueDim, false>(
		layer2i32, layer1, bucket.policy_large_pwconv_weight_1.weight, bucket.policy_large_pwconv_weight_1.bias);
	for (int i = 0; i < DynW1Size; i += 8) {
		__m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + i + 0));
		__m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + i + 4));
		_mm_store_si128(reinterpret_cast<__m128i*>(pw1W + i), _mm_packs_epi32(lo, hi));
	}
	const AccOp::R b10 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynW1Size + 0)), 7));
	const AccOp::R b11 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynW1Size + 4)), 7));
	const AccOp::R b12 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynW1Size + 8)), 7));
	const AccOp::R b13 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer2i32 + DynW1Size + 12)), 7));

	constexpr int DynW2Size = mix10::PolicyLOutDim * mix10::PolicyLMidDim;
	alignas(16) int32_t layer3i32[DynW2Size + mix10::PolicyLOutDim];
	alignas(16) int16_t pw2W[DynW2Size];
	linearI8<DynW2Size + mix10::PolicyLOutDim, mix10::ValueDim, false>(
		layer3i32, layer1, bucket.policy_large_pwconv_weight_2.weight, bucket.policy_large_pwconv_weight_2.bias);
	for (int i = 0; i < DynW2Size; i += 8) {
		__m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(layer3i32 + i + 0));
		__m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(layer3i32 + i + 4));
		_mm_store_si128(reinterpret_cast<__m128i*>(pw2W + i), _mm_packs_epi32(lo, hi));
	}
	const AccOp::R b20 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer3i32 + DynW2Size + 0)), 7));
	const AccOp::R b21 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer3i32 + DynW2Size + 4)), 7));
	const AccOp::R b22 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer3i32 + DynW2Size + 8)), 7));
	const AccOp::R b23 =
		AccOp::fromI32(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(layer3i32 + DynW2Size + 12)), 7));

	__m128 outW[4];
	for (int t = 0; t < 4; ++t)
		outW[t] = _mm_loadu_ps(bucket.policy_large_output_weight + t * 4);
	const float outBias = bucket.policy_large_output_bias;
	const __m128i zero = _mm_setzero_si128();

	for (int idx = 0; idx < count; ++idx) {
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[idx]]]].data();
		AccOp::R m0 = b10, m1 = b11, m2 = b12, m3 = b13;
		for (int c = 0; c < mix10::PolicyLInDim / 2; ++c) {
			int32_t v0;
			std::memcpy(&v0, p0 + c * 2, 4);
			const __m128i in0 = _mm_max_epi16(_mm_set1_epi32(v0), zero);
			const int16_t* wBase = pw1W + c * mix10::PolicyLMidDim * 2;
			AccOp::dot2_i16(m0, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 0)));
			AccOp::dot2_i16(m1, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 8)));
			AccOp::dot2_i16(m2, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 16)));
			AccOp::dot2_i16(m3, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 24)));
		}

		alignas(16) int16_t mid[mix10::PolicyLMidDim];
		_mm_store_si128(
			reinterpret_cast<__m128i*>(mid + 0),
			_mm_max_epi16(_mm_packs_epi32(_mm_srai_epi32(AccOp::toI32(m0), 14), _mm_srai_epi32(AccOp::toI32(m1), 14)),
						  zero));
		_mm_store_si128(
			reinterpret_cast<__m128i*>(mid + 8),
			_mm_max_epi16(_mm_packs_epi32(_mm_srai_epi32(AccOp::toI32(m2), 14), _mm_srai_epi32(AccOp::toI32(m3), 14)),
						  zero));

		AccOp::R a0 = b20, a1 = b21, a2 = b22, a3 = b23;
		for (int c = 0; c < mix10::PolicyLMidDim / 2; ++c) {
			int32_t v0;
			std::memcpy(&v0, mid + c * 2, 4);
			const __m128i in0 = _mm_set1_epi32(v0);
			const int16_t* wBase = pw2W + c * mix10::PolicyLOutDim * 2;
			AccOp::dot2_i16(a0, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 0)));
			AccOp::dot2_i16(a1, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 8)));
			AccOp::dot2_i16(a2, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 16)));
			AccOp::dot2_i16(a3, in0, _mm_load_si128(reinterpret_cast<const __m128i*>(wBase + 24)));
		}
		scores[idx] =
			scorePolicy16(AccOp::toI32(a0), AccOp::toI32(a1), AccOp::toI32(a2), AccOp::toI32(a3), outW, outBias);
	}
}

#define MOMOKU_INSTANTIATE_MIX10_SSE(F)                                                                                \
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

MOMOKU_INSTANTIATE_MIX10_SSE(64)
MOMOKU_INSTANTIATE_MIX10_SSE(96)
#undef MOMOKU_INSTANTIATE_MIX10_SSE

#undef NNUE_FORCE_INLINE

} // namespace Momoku::NNUE::backend
