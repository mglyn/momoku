// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Native x86-64 AVX2/FMA (+ optional AVX-VNNI / AVX-VNNI-INT8) Mix9SVQ NNUE backend
// (256-bit YMM, zero-permute crelu/dot2, batched StarBlocks and policy, zero SIMDe).

#include "../backend.h"

#if !defined(__AVX2__) || (!defined(_MSC_VER) && !defined(__FMA__))
#error "backend_avx2.cpp requires native AVX2 and FMA (-mavx2 -mfma)"
#endif
#if defined(USE_VNNI_INT8) && !defined(_MSC_VER) && (!defined(__AVXVNNI__) || !defined(__AVXVNNIINT8__))
#error "AVX2VNNIINT8 requires native AVX-VNNI and AVX-VNNI-INT8 (-mavxvnni -mavxvnniint8)"
#elif defined(USE_VNNI) && !defined(_MSC_VER) && !defined(__AVXVNNI__)
#error "AVX2VNNI requires native AVX-VNNI (-mavxvnni)"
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

#if defined(USE_VNNI)
constexpr bool HasVnni = true;
#else
constexpr bool HasVnni = false;
#endif

#if defined(USE_VNNI_INT8)
constexpr bool HasVnniInt8 = true;
#else
constexpr bool HasVnniInt8 = false;
#endif

// Shift signed int8 inputs by +128 (XOR 0x80) and fold -128 * row_sum(weight) into bias
// when AVX-VNNI lacks native signed-signed vpdpbssd.
constexpr bool UsePrebiasedSigned = HasVnni && !HasVnniInt8;

#if defined(__GNUC__) && !defined(__clang__)
struct AccOp {
#if defined(USE_VNNI)
	using R = int32_t __attribute__((vector_size(32)));
#else
	using R = uint32_t __attribute__((vector_size(32)));
#endif

	static NNUE_FORCE_INLINE R fromI32(__m256i v) {
		return reinterpret_cast<R>(v);
	}
	static NNUE_FORCE_INLINE __m256i toI32(R v) {
		return reinterpret_cast<__m256i>(v);
	}
	static NNUE_FORCE_INLINE void dot4_u7i8(R& acc, __m256i a, __m256i b) {
#if defined(USE_VNNI)
		acc = __builtin_ia32_vpdpbusd_v8si(acc, reinterpret_cast<R>(a), reinterpret_cast<R>(b));
#else
		__m256i prod = _mm256_maddubs_epi16(a, b);
		acc += reinterpret_cast<R>(_mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
#endif
	}
	static NNUE_FORCE_INLINE void dot4_i8i8(R& acc, __m256i a, __m256i b) {
#if defined(USE_VNNI_INT8)
		acc = __builtin_ia32_vpdpbssd256(acc, reinterpret_cast<R>(a), reinterpret_cast<R>(b));
#elif defined(USE_VNNI)
		const __m256i hi = _mm256_set1_epi8(static_cast<char>(0x80));
		__m256i msb = _mm256_and_si256(a, hi);
		__m256i low7 = _mm256_andnot_si256(hi, a);
		acc = __builtin_ia32_vpdpbusd_v8si(acc, reinterpret_cast<R>(low7), reinterpret_cast<R>(b));
		R msbDot = __builtin_ia32_vpdpbusd_v8si(reinterpret_cast<R>(_mm256_setzero_si256()), reinterpret_cast<R>(msb),
												reinterpret_cast<R>(b));
		acc = reinterpret_cast<R>(_mm256_sub_epi32(reinterpret_cast<__m256i>(acc), reinterpret_cast<__m256i>(msbDot)));
#else
		const __m256i hi = _mm256_set1_epi8(static_cast<char>(0x80));
		const __m256i one = _mm256_set1_epi16(1);
		__m256i msb = _mm256_maddubs_epi16(_mm256_and_si256(a, hi), b);
		__m256i low7 = _mm256_maddubs_epi16(_mm256_andnot_si256(hi, a), b);
		acc += reinterpret_cast<R>(_mm256_madd_epi16(low7, one)) - reinterpret_cast<R>(_mm256_madd_epi16(msb, one));
#endif
	}
	static NNUE_FORCE_INLINE void dot2_i16(R& acc, __m256i a, __m256i b) {
#if defined(USE_VNNI)
		acc = __builtin_ia32_vpdpwssd_v8si(acc, reinterpret_cast<R>(a), reinterpret_cast<R>(b));
#else
		acc += reinterpret_cast<R>(_mm256_madd_epi16(a, b));
#endif
	}
};
#else
struct AccOp {
	using R = __m256i;

	static NNUE_FORCE_INLINE R fromI32(__m256i v) {
		return v;
	}
	static NNUE_FORCE_INLINE __m256i toI32(R v) {
		return v;
	}
	static NNUE_FORCE_INLINE void dot4_u7i8(R& acc, __m256i a, __m256i b) {
#if defined(USE_VNNI)
		acc = _mm256_dpbusd_avx_epi32(acc, a, b);
#else
		__m256i prod = _mm256_maddubs_epi16(a, b);
		acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
#endif
	}
	static NNUE_FORCE_INLINE void dot4_i8i8(R& acc, __m256i a, __m256i b) {
#if defined(USE_VNNI_INT8)
		acc = _mm256_dpbssd_epi32(acc, a, b);
#elif defined(USE_VNNI)
		const __m256i hi = _mm256_set1_epi8(static_cast<char>(0x80));
		__m256i msb = _mm256_and_si256(a, hi);
		__m256i low7 = _mm256_andnot_si256(hi, a);
		acc = _mm256_dpbusd_avx_epi32(acc, low7, b);
		msb = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), msb, b);
		acc = _mm256_sub_epi32(acc, msb);
#else
		const __m256i hi = _mm256_set1_epi8(static_cast<char>(0x80));
		const __m256i one = _mm256_set1_epi16(1);
		__m256i msb = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(a, hi), b), one);
		__m256i low7 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_andnot_si256(hi, a), b), one);
		acc = _mm256_add_epi32(acc, _mm256_sub_epi32(low7, msb));
#endif
	}
	static NNUE_FORCE_INLINE void dot2_i16(R& acc, __m256i a, __m256i b) {
#if defined(USE_VNNI)
		acc = _mm256_dpwssd_avx_epi32(acc, a, b);
#else
		acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
	}
};
#endif

// Permute input columns to match unpermuted AVX2 packs_epi32 -> packs_epi16 crelu output.
// Single-block loop avoids GCC 15 multi-block SLP vectorization miscompilations.
template <int OutSize, int InSize> void preprocessCreluInputCols(int8_t weight[OutSize * InSize]) {
	constexpr int Block = 32;
	static_assert(InSize % Block == 0);
	int8_t buf[Block];
	for (int base = 0; base < OutSize * InSize; base += Block) {
		int8_t* blk = weight + base;
		for (int dst = 0; dst < Block; ++dst) {
			const int lane = dst >> 4;
			const int grp = (dst >> 2) & 3;
			const int elem = dst & 3;
			const int src = grp * 8 + lane * 4 + elem;
			buf[dst] = blk[src];
		}
		std::memcpy(blk, buf, Block);
	}
}

// Permute input columns of star-block down layer to match unpermuted crelu + dot2 output.
template <int OutSize, int InSize> void preprocessDot2InputCols(int8_t weight[OutSize * InSize]) {
	constexpr int Block = 32;
	static_assert(InSize % Block == 0);
	int8_t buf[Block];
	for (int base = 0; base < OutSize * InSize; base += Block) {
		int8_t* blk = weight + base;
		for (int wIdx = 0; wIdx < Block / 2; ++wIdx) {
			const int lane = wIdx >> 3;
			const int half = (wIdx >> 2) & 1;
			const int grp = wIdx & 3;
			const int p = half * 8 + grp * 2 + lane;
			buf[2 * wIdx + 0] = blk[2 * p + 0];
			buf[2 * wIdx + 1] = blk[2 * p + 1];
		}
		std::memcpy(blk, buf, Block);
	}
}

// Permute output rows of policy hyper-layer 2 so unpermuted _mm256_packs_epi32 yields linear int16 weights.
template <int DynamicSize, int HyperInSize> void preprocessDynamicPack32(int8_t* weight, int32_t* bias) {
	constexpr int Block = 16;
	static_assert(DynamicSize % Block == 0);
	using Row = std::array<int8_t, HyperInSize>;
	Row rowBuf[Block];
	int32_t biasBuf[Block];
	for (int base = 0; base < DynamicSize; base += Block) {
		for (int i = 0; i < Block; ++i) {
			const int half = i >> 3;
			const int lane = (i >> 2) & 1;
			const int elem = i & 3;
			const int src = base + lane * 8 + half * 4 + elem;
			std::memcpy(&rowBuf[i], weight + src * HyperInSize, sizeof(Row));
			biasBuf[i] = bias[src];
		}
		for (int i = 0; i < Block; ++i) {
			std::memcpy(weight + (base + i) * HyperInSize, &rowBuf[i], sizeof(Row));
			bias[base + i] = biasBuf[i];
		}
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

template <int OutSize, int InSize>
void foldSignedPrebias(const int8_t weight[OutSize * InSize], int32_t bias[OutSize]) {
	if constexpr (UsePrebiasedSigned) {
		for (int o = 0; o < OutSize; ++o) {
			uint32_t rowSum = 0;
			for (int k = 0; k < InSize; ++k)
				rowSum += static_cast<uint32_t>(static_cast<int32_t>(weight[o * InSize + k]));
			bias[o] = static_cast<int32_t>(static_cast<uint32_t>(bias[o]) - rowSum * 128u);
		}
	}
}

template <int Size, int Shift, bool NoReLU>
NNUE_FORCE_INLINE void creluI32ToI8NoPerm(int8_t out[Size], const int32_t in[Size]) {
	static_assert(Size % 32 == 0);
	const __m256i zero = _mm256_setzero_si256();
	for (int i = 0; i < Size; i += 32) {
		__m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 0));
		__m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 8));
		__m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 16));
		__m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 24));
		__m256i p01 = _mm256_packs_epi32(v0, v1);
		__m256i p23 = _mm256_packs_epi32(v2, v3);
		if constexpr (Shift > 0) {
			p01 = _mm256_srai_epi16(p01, Shift);
			p23 = _mm256_srai_epi16(p23, Shift);
		}
		__m256i res = _mm256_packs_epi16(p01, p23);
		if constexpr (!NoReLU)
			res = _mm256_max_epi8(res, zero);
		_mm256_store_si256(reinterpret_cast<__m256i*>(out + i), res);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U7I8NoPerm(int8_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 32 == 0);
	for (int i = 0; i < OutSize; i += 32) {
		__m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(u7 + 2 * i + 0));
		__m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(u7 + 2 * i + 32));
		__m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(i8 + 2 * i + 0));
		__m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(i8 + 2 * i + 32));
		__m256i d0 = _mm256_srai_epi16(_mm256_maddubs_epi16(a0, b0), 7);
		__m256i d1 = _mm256_srai_epi16(_mm256_maddubs_epi16(a1, b1), 7);
		_mm256_store_si256(reinterpret_cast<__m256i*>(out + i), _mm256_packs_epi16(d0, d1));
	}
}

template <int OutSize, int InSize, bool SignedInput>
void linearI8(int32_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
			  const int32_t bias[OutSize]) {
	static_assert(OutSize % 8 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 8;
	constexpr int MaxAccRegs = 8;
	[[maybe_unused]] const __m256i signFlip = _mm256_set1_epi8(static_cast<char>(0x80));

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		AccOp::R acc[TileN];
		for (int t = 0; t < TileN; ++t)
			acc[t] = AccOp::fromI32(_mm256_load_si256(reinterpret_cast<const __m256i*>(bias + (j0 + t) * 8)));

		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, in + i * 4, sizeof(packed));
			__m256i in0 = _mm256_set1_epi32(packed);
			if constexpr (SignedInput && UsePrebiasedSigned)
				in0 = _mm256_xor_si256(in0, signFlip);
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const __m256i wt = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + (j0 + t) * 32));
				if constexpr (SignedInput && !UsePrebiasedSigned)
					AccOp::dot4_i8i8(acc[t], in0, wt);
				else
					AccOp::dot4_u7i8(acc[t], in0, wt);
			}
		}

		for (int t = 0; t < TileN; ++t)
			_mm256_store_si256(reinterpret_cast<__m256i*>(out + (j0 + t) * 8), AccOp::toI32(acc[t]));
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
	static_assert(OutSize % 8 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 8;
	constexpr int MaxAccRegs = 8;
	constexpr int TileJ = (MaxAccRegs / BatchN) > 0 ? (MaxAccRegs / BatchN) : 1;
	[[maybe_unused]] const __m256i signFlip = _mm256_set1_epi8(static_cast<char>(0x80));

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		AccOp::R acc[BatchN][TileN];
		for (int t = 0; t < TileN; ++t) {
			const AccOp::R b0 =
				AccOp::fromI32(_mm256_load_si256(reinterpret_cast<const __m256i*>(bias + (j0 + t) * 8)));
			for (int k = 0; k < BatchN; ++k)
				acc[k][t] = b0;
		}

		for (int i = 0; i < NumChunks; ++i) {
			__m256i inVec[BatchN];
			for (int k = 0; k < BatchN; ++k) {
				int32_t packed;
				std::memcpy(&packed, inputs[k] + i * 4, sizeof(packed));
				__m256i v = _mm256_set1_epi32(packed);
				if constexpr (SignedInput && UsePrebiasedSigned)
					v = _mm256_xor_si256(v, signFlip);
				inVec[k] = v;
			}
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const __m256i wj = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + (j0 + t) * 32));
				for (int k = 0; k < BatchN; ++k) {
					if constexpr (SignedInput && !UsePrebiasedSigned)
						AccOp::dot4_i8i8(acc[k][t], inVec[k], wj);
					else
						AccOp::dot4_u7i8(acc[k][t], inVec[k], wj);
				}
			}
		}

		for (int k = 0; k < BatchN; ++k)
			for (int t = 0; t < TileN; ++t)
				_mm256_store_si256(reinterpret_cast<__m256i*>(outputs[k] + (j0 + t) * 8), AccOp::toI32(acc[k][t]));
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

// 4-output final value layer (value_l3: OutSize=4, InSize=64, unsigned u7 inputs, row-major weights).
inline void linearI8Out4(int32_t out[4], const int8_t in[ValueDim], const int8_t weight[4 * ValueDim],
						 const int32_t bias[4]) {
	AccOp::R s0 = AccOp::fromI32(_mm256_setzero_si256());
	AccOp::R s1 = s0, s2 = s0, s3 = s0;
	for (int j = 0; j < ValueDim; j += 32) {
		const __m256i inv = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + j));
		AccOp::dot4_u7i8(s0, inv, _mm256_load_si256(reinterpret_cast<const __m256i*>(weight + 0 * ValueDim + j)));
		AccOp::dot4_u7i8(s1, inv, _mm256_load_si256(reinterpret_cast<const __m256i*>(weight + 1 * ValueDim + j)));
		AccOp::dot4_u7i8(s2, inv, _mm256_load_si256(reinterpret_cast<const __m256i*>(weight + 2 * ValueDim + j)));
		AccOp::dot4_u7i8(s3, inv, _mm256_load_si256(reinterpret_cast<const __m256i*>(weight + 3 * ValueDim + j)));
	}
	__m256i h01 = _mm256_hadd_epi32(AccOp::toI32(s0), AccOp::toI32(s1));
	__m256i h23 = _mm256_hadd_epi32(AccOp::toI32(s2), AccOp::toI32(s3));
	__m256i h = _mm256_hadd_epi32(h01, h23);
	__m128i res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
	res = _mm_add_epi32(res, _mm_load_si128(reinterpret_cast<const __m128i*>(bias)));
	_mm_store_si128(reinterpret_cast<__m128i*>(out), res);
}

template <int OutSize, int InSize>
void starBlock(int8_t out[OutSize], const int8_t in[InSize], const StarBlockWeight<OutSize, InSize>& w) {
	alignas(32) int32_t upi32[OutSize * 2];
	alignas(32) int8_t up1[OutSize * 2];
	alignas(32) int8_t up2[OutSize * 2];

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up1.weight, w.value_corner_up1.bias);
	creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1, upi32);

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up2.weight, w.value_corner_up2.bias);
	creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2, upi32);

	alignas(32) int8_t dotsum[OutSize];
	dot2U7I8NoPerm<OutSize>(dotsum, up1, up2);

	alignas(32) int32_t downi32[OutSize];
	linearI8<OutSize, OutSize, true>(downi32, dotsum, w.value_corner_down.weight, w.value_corner_down.bias);
	creluI32ToI8NoPerm<OutSize, 7, false>(out, downi32);
}

template <int OutSize, int InSize>
void starBlock4(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int8_t* in0, const int8_t* in1,
				const int8_t* in2, const int8_t* in3, const StarBlockWeight<OutSize, InSize>& w) {
	if constexpr (HasVnni) {
		alignas(32) int32_t upi32[4][OutSize * 2];
		alignas(32) int8_t up1[4][OutSize * 2];
		alignas(32) int8_t up2[4][OutSize * 2];
		int32_t* const upOut[4] = {upi32[0], upi32[1], upi32[2], upi32[3]};
		const int8_t* const inAll[4] = {in0, in1, in2, in3};

		linearI8Batch<4, OutSize * 2, InSize, false>(upOut, inAll, w.value_corner_up1.weight, w.value_corner_up1.bias);
		for (int k = 0; k < 4; ++k)
			creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1[k], upi32[k]);

		linearI8Batch<4, OutSize * 2, InSize, false>(upOut, inAll, w.value_corner_up2.weight, w.value_corner_up2.bias);
		for (int k = 0; k < 4; ++k)
			creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2[k], upi32[k]);

		alignas(32) int8_t dotsum[4][OutSize];
		for (int k = 0; k < 4; ++k)
			dot2U7I8NoPerm<OutSize>(dotsum[k], up1[k], up2[k]);

		alignas(32) int32_t downi32[4][OutSize];
		int32_t* const downOut[4] = {downi32[0], downi32[1], downi32[2], downi32[3]};
		const int8_t* const downIn[4] = {dotsum[0], dotsum[1], dotsum[2], dotsum[3]};
		linearI8Batch<4, OutSize, OutSize, true>(downOut, downIn, w.value_corner_down.weight, w.value_corner_down.bias);

		creluI32ToI8NoPerm<OutSize, 7, false>(out0, downi32[0]);
		creluI32ToI8NoPerm<OutSize, 7, false>(out1, downi32[1]);
		creluI32ToI8NoPerm<OutSize, 7, false>(out2, downi32[2]);
		creluI32ToI8NoPerm<OutSize, 7, false>(out3, downi32[3]);
	} else {
		alignas(32) int32_t upi32[2][OutSize * 2];
		alignas(32) int8_t up1[4][OutSize * 2];
		alignas(32) int8_t up2[4][OutSize * 2];
		int32_t* const upOut[2] = {upi32[0], upi32[1]};
		const int8_t* const inA[2] = {in0, in1};
		const int8_t* const inB[2] = {in2, in3};

		linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inA, w.value_corner_up1.weight, w.value_corner_up1.bias);
		creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1[0], upi32[0]);
		creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1[1], upi32[1]);
		linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inB, w.value_corner_up1.weight, w.value_corner_up1.bias);
		creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1[2], upi32[0]);
		creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1[3], upi32[1]);

		linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inA, w.value_corner_up2.weight, w.value_corner_up2.bias);
		creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2[0], upi32[0]);
		creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2[1], upi32[1]);
		linearI8Batch<2, OutSize * 2, InSize, false>(upOut, inB, w.value_corner_up2.weight, w.value_corner_up2.bias);
		creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2[2], upi32[0]);
		creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2[3], upi32[1]);

		int8_t* const outs[4] = {out0, out1, out2, out3};
		for (int k = 0; k < 4; ++k) {
			alignas(32) int8_t dotsum[OutSize];
			alignas(32) int32_t downi32[OutSize];
			dot2U7I8NoPerm<OutSize>(dotsum, up1[k], up2[k]);
			linearI8<OutSize, OutSize, true>(downi32, dotsum, w.value_corner_down.weight, w.value_corner_down.bias);
			creluI32ToI8NoPerm<OutSize, 7, false>(outs[k], downi32);
		}
	}
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType& valueSum) {
	for (int off = 0; off < FeatureDim; off += 8) {
		__m256i acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[0][0].data() + off));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[0][1].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[0][2].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[1][0].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[1][1].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[1][2].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[2][0].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[2][1].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[2][2].data() + off)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(global + off), acc);
	}
}

// 4-candidate transposed IEEE-754 policy scorer matching scalar/SSE/AVX512 bit-for-bit:
// s8 = p[0..7] + p[8..15], s4 = s8[0..3] + s8[4..7], final = ((s4[0]+s4[2]) + (s4[1]+s4[3])) + bias.
NNUE_FORCE_INLINE void scorePolicy4(float* dst, __m256i a0lo, __m256i a0hi, __m256i a1lo, __m256i a1hi, __m256i a2lo,
									__m256i a2hi, __m256i a3lo, __m256i a3hi, __m256 wLo, __m256 wHi, __m128 bias4) {
	const __m256i zero = _mm256_setzero_si256();
	auto to128 = [&](__m256i lo, __m256i hi) -> __m128 {
		const __m256 pLo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_max_epi32(lo, zero)), wLo);
		const __m256 pHi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_max_epi32(hi, zero)), wHi);
		const __m256 s8 = _mm256_add_ps(pLo, pHi);
		return _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
	};
	__m128 r0 = to128(a0lo, a0hi);
	__m128 r1 = to128(a1lo, a1hi);
	__m128 r2 = to128(a2lo, a2hi);
	__m128 r3 = to128(a3lo, a3hi);
	_MM_TRANSPOSE4_PS(r0, r1, r2, r3);
	const __m128 s = _mm_add_ps(_mm_add_ps(r0, r2), _mm_add_ps(r1, r3));
	_mm_storeu_ps(dst, _mm_add_ps(s, bias4));
}

NNUE_FORCE_INLINE void accumulateConvAndValue(const Weight& w, int cx, int cy, __m256i oldFeats[4], __m256i newFeats[4],
											  std::array<int16_t, FeatDWConvDim>* deltaConv,
											  ValueSumType& valueSumNew) {
	for (int b = 0; b < 2; ++b) {
		oldFeats[b] = _mm256_slli_epi16(oldFeats[b], 2);
		newFeats[b] = _mm256_slli_epi16(newFeats[b], 2);
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 2; ++b) {
				const __m256i convW = _mm256_load_si256(reinterpret_cast<const __m256i*>(convWeightBase + b * 16));
				const __m256i delta =
					_mm256_sub_epi16(_mm256_mulhi_epi16(convW, newFeats[b]), _mm256_mulhi_epi16(convW, oldFeats[b]));
				__m256i* dst = reinterpret_cast<__m256i*>(convPtr + b * 16);
				_mm256_store_si256(dst, _mm256_add_epi16(_mm256_load_si256(dst), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 2; b < 4; ++b) {
		const __m256i diff = _mm256_sub_epi16(newFeats[b], oldFeats[b]);
		const __m256i d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff));
		const __m256i d1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(diff, 1));
		__m256i* p0 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 0) * 8);
		__m256i* p1 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 1) * 8);
		_mm256_store_si256(p0, _mm256_add_epi32(_mm256_load_si256(p0), d0));
		_mm256_store_si256(p1, _mm256_add_epi32(_mm256_load_si256(p1), d1));
	}
}

} // namespace

const char* isaName() {
#if defined(USE_VNNI_INT8)
	return "AVX2VNNIINT8 AVX2/FMA/AVX-VNNI/AVX-VNNI-INT8 native";
#elif defined(USE_VNNI)
	return "AVX2VNNI AVX2/FMA/AVX-VNNI native";
#else
	return "AVX2/FMA native (VNNI off)";
#endif
}

void preprocessWeights(Weight& w) {
	for (int bucketIdx = 0; bucketIdx < NumHeadBucket; ++bucketIdx) {
		auto& b = w.buckets[bucketIdx];
		preprocessCreluInputCols<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
		transposeChunks<PolicyDim * 2, FeatureDim, 4>(b.policy_pwconv_layer_l1.weight);

		preprocessCreluInputCols<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
			b.policy_pwconv_layer_l2.weight);
		transposeDynamicWeightRows<PolicyPWConvDim, PolicyDim, 2, PolicyDim * 2>(b.policy_pwconv_layer_l2.weight,
																				 b.policy_pwconv_layer_l2.bias);
		preprocessDynamicPack32<PolicyPWConvDim * PolicyDim, PolicyDim * 2>(b.policy_pwconv_layer_l2.weight,
																			b.policy_pwconv_layer_l2.bias);
		transposeChunks<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2, 4>(
			b.policy_pwconv_layer_l2.weight);

		auto prepStar = [](auto& sb) {
			constexpr int Out = ValueDim;
			constexpr int In = sizeof(sb.value_corner_up1.weight) / (Out * 2);
			preprocessCreluInputCols<Out * 2, In>(sb.value_corner_up1.weight);
			preprocessCreluInputCols<Out * 2, In>(sb.value_corner_up2.weight);
			preprocessDot2InputCols<Out, Out>(sb.value_corner_down.weight);
			transposeChunks<Out * 2, In, 4>(sb.value_corner_up1.weight);
			transposeChunks<Out * 2, In, 4>(sb.value_corner_up2.weight);
			foldSignedPrebias<Out, Out>(sb.value_corner_down.weight, sb.value_corner_down.bias);
			transposeChunks<Out, Out, 4>(sb.value_corner_down.weight);
		};
		prepStar(b.value_corner);
		prepStar(b.value_edge);
		prepStar(b.value_center);
		prepStar(b.value_quad);

		preprocessCreluInputCols<ValueDim, FeatureDim + ValueDim * 4>(b.value_l1.weight);
		preprocessCreluInputCols<ValueDim, ValueDim>(b.value_l2.weight);
		preprocessCreluInputCols<4, ValueDim>(b.value_l3.weight);
		transposeChunks<ValueDim, FeatureDim + ValueDim * 4, 4>(b.value_l1.weight);
		transposeChunks<ValueDim, ValueDim, 4>(b.value_l2.weight);
		// value_l3 (OutSize=4) stays row-major for the 4-row hsum4 dot kernel.
	}
}

void accumInit(const Weight& w, const std::array<uint32_t, 4>* indexTable, std::array<int16_t, FeatureDim>* mapSum,
			   std::array<int16_t, FeatDWConvDim>* mapConv, ValueSumType& valueSum0) {
	const __m256i zero = _mm256_setzero_si256();
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			for (int b = 0; b < 4; ++b) {
				__m256i sum = zero;
				for (int dir = 0; dir < 4; ++dir) {
					const int m = dir / 2;
					const int cb = w.mapping_index[m][indexTable[innerIdx][dir]];
					sum = _mm256_add_epi16(
						sum, _mm256_load_si256(reinterpret_cast<const __m256i*>(w.codebook[m][cb] + b * 16)));
				}
				_mm256_store_si256(reinterpret_cast<__m256i*>(ms + b * 16), sum);
			}

			for (int b = 0; b < 2; ++b) {
				__m256i feat = _mm256_slli_epi16(
					_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ms + b * 16)), zero), 2);
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const __m256i convW = _mm256_load_si256(
							reinterpret_cast<const __m256i*>(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 16));
						__m256i* dst = reinterpret_cast<__m256i*>(mapConv[outerIdx].data() + b * 16);
						_mm256_store_si256(dst,
										   _mm256_add_epi16(_mm256_load_si256(dst), _mm256_mulhi_epi16(convW, feat)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 2; b < 4; ++b) {
				const __m256i feat =
					_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ms + b * 16)), zero);
				__m256i* p0 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 0) * 8);
				__m256i* p1 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 1) * 8);
				_mm256_store_si256(
					p0, _mm256_add_epi32(_mm256_load_si256(p0), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(feat))));
				_mm256_store_si256(p1, _mm256_add_epi32(_mm256_load_si256(p1),
														_mm256_cvtepi16_epi32(_mm256_extracti128_si256(feat, 1))));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 0; b < 2; ++b) {
				const __m256i feat = _mm256_max_epi16(
					_mm256_load_si256(reinterpret_cast<const __m256i*>(mapConv[outerIdx].data() + b * 16)), zero);
				__m256i* p0 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 0) * 8);
				__m256i* p1 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 1) * 8);
				_mm256_store_si256(
					p0, _mm256_add_epi32(_mm256_load_si256(p0), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(feat))));
				_mm256_store_si256(p1, _mm256_add_epi32(_mm256_load_si256(p1),
														_mm256_cvtepi16_epi32(_mm256_extracti128_si256(feat, 1))));
			}
		}
	}
}

void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerOldCb[4], const uint16_t centerNewCb[4], const OnePointChange* changes,
					   int changeCount, std::array<int16_t, FeatureDim>* mapSum,
					   std::array<int16_t, FeatDWConvDim>* deltaConv, const ValueSumType& valueSumOld,
					   ValueSumType& valueSumNew) {
	const __m256i zero = _mm256_setzero_si256();
	for (int gi = 0; gi < ValueGroupGrid; ++gi)
		for (int gj = 0; gj < ValueGroupGrid; ++gj)
			for (int off = 0; off < FeatureDim; off += 8)
				_mm256_store_si256(
					reinterpret_cast<__m256i*>(valueSumNew.group[gi][gj].data() + off),
					_mm256_load_si256(reinterpret_cast<const __m256i*>(valueSumOld.group[gi][gj].data() + off)));

	{
		__m256i oldFeats[4], newFeats[4];
		for (int b = 0; b < 4; ++b) {
			const int off = b * 16;
			oldFeats[b] = _mm256_load_si256(reinterpret_cast<const __m256i*>(mapSum[centerOldIdx].data() + off));
			__m256i cur = oldFeats[b];
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldCb[dir] != centerNewCb[dir]) {
					const int m = dir / 2;
					const __m256i oldM =
						_mm256_load_si256(reinterpret_cast<const __m256i*>(w.codebook[m][centerOldCb[dir]] + off));
					const __m256i newM =
						_mm256_load_si256(reinterpret_cast<const __m256i*>(w.codebook[m][centerNewCb[dir]] + off));
					cur = _mm256_add_epi16(_mm256_sub_epi16(cur, oldM), newM);
				}
			}
			_mm256_store_si256(reinterpret_cast<__m256i*>(mapSum[centerNewIdx].data() + off), cur);
			oldFeats[b] = _mm256_max_epi16(oldFeats[b], zero);
			newFeats[b] = _mm256_max_epi16(cur, zero);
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
		__m256i oldFeats[4], newFeats[4];
		for (int b = 0; b < 4; ++b) {
			const int off = b * 16;
			const __m256i oldM =
				_mm256_load_si256(reinterpret_cast<const __m256i*>(w.codebook[c.mappingIdx][c.oldCodebookIdx] + off));
			const __m256i newM =
				_mm256_load_si256(reinterpret_cast<const __m256i*>(w.codebook[c.mappingIdx][c.newCodebookIdx] + off));
			oldFeats[b] = _mm256_load_si256(reinterpret_cast<const __m256i*>(mapSum[c.oldMapIdx].data() + off));
			newFeats[b] = _mm256_add_epi16(_mm256_sub_epi16(oldFeats[b], oldM), newM);
			_mm256_store_si256(reinterpret_cast<__m256i*>(mapSum[c.newMapIdx].data() + off), newFeats[b]);
			oldFeats[b] = _mm256_max_epi16(oldFeats[b], zero);
			newFeats[b] = _mm256_max_epi16(newFeats[b], zero);
		}
		accumulateConvAndValue(w, c.x, c.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	const __m256i zero = _mm256_setzero_si256();

	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;

		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		__m256i acc[4];
		for (int t = 0; t < 4; ++t)
			acc[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(vGroup + t * 8));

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
			for (int b = 0; b < 2; ++b) {
				const int off = b * 16;
				const __m256i oldF0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(mapConv[old0].data() + off));
				const __m256i oldF1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(mapConv[old1].data() + off));
				const __m256i delF0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(deltaConv[o0].data() + off));
				const __m256i delF1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(deltaConv[o1].data() + off));
				_mm256_store_si256(reinterpret_cast<__m256i*>(deltaConv[o0].data() + off), zero);
				_mm256_store_si256(reinterpret_cast<__m256i*>(deltaConv[o1].data() + off), zero);
				const __m256i newF0 = _mm256_add_epi16(oldF0, delF0);
				const __m256i newF1 = _mm256_add_epi16(oldF1, delF1);
				_mm256_store_si256(reinterpret_cast<__m256i*>(mapConv[newMapConvIdx].data() + off), newF0);
				_mm256_store_si256(reinterpret_cast<__m256i*>(mapConv[newMapConvIdx + 1].data() + off), newF1);
				const __m256i df0 = _mm256_sub_epi16(_mm256_max_epi16(newF0, zero), _mm256_max_epi16(oldF0, zero));
				const __m256i df1 = _mm256_sub_epi16(_mm256_max_epi16(newF1, zero), _mm256_max_epi16(oldF1, zero));
				acc[2 * b + 0] = _mm256_add_epi32(acc[2 * b + 0],
												  _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(df0)),
																   _mm256_cvtepi16_epi32(_mm256_castsi256_si128(df1))));
				acc[2 * b + 1] = _mm256_add_epi32(
					acc[2 * b + 1], _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(df0, 1)),
													 _mm256_cvtepi16_epi32(_mm256_extracti128_si256(df1, 1))));
			}
			newMapConvIdx += 2;
		}
		if (mask) {
			const int bit = std::countr_zero(mask);
			const int outerIdx = baseOuter + GroupBitToOuterOff[bit];
			const int oldMapConvIdx = prevOuterTbl[outerIdx];
			curOuterTbl[outerIdx] = static_cast<uint16_t>(newMapConvIdx);
			for (int b = 0; b < 2; ++b) {
				const int off = b * 16;
				const __m256i oldF =
					_mm256_load_si256(reinterpret_cast<const __m256i*>(mapConv[oldMapConvIdx].data() + off));
				const __m256i delF =
					_mm256_load_si256(reinterpret_cast<const __m256i*>(deltaConv[outerIdx].data() + off));
				_mm256_store_si256(reinterpret_cast<__m256i*>(deltaConv[outerIdx].data() + off), zero);
				const __m256i newF = _mm256_add_epi16(oldF, delF);
				_mm256_store_si256(reinterpret_cast<__m256i*>(mapConv[newMapConvIdx].data() + off), newF);
				const __m256i df = _mm256_sub_epi16(_mm256_max_epi16(newF, zero), _mm256_max_epi16(oldF, zero));
				acc[2 * b + 0] = _mm256_add_epi32(acc[2 * b + 0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(df)));
				acc[2 * b + 1] =
					_mm256_add_epi32(acc[2 * b + 1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(df, 1)));
			}
			++newMapConvIdx;
		}

		for (int t = 0; t < 4; ++t)
			_mm256_store_si256(reinterpret_cast<__m256i*>(vGroup + t * 8), acc[t]);
	}
	return newMapConvIdx;
}

std::tuple<float, float, float> evalValueHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket) {
	alignas(32) int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	alignas(32) int8_t layer0[FeatureDim + ValueDim * 4];
	creluI32ToI8NoPerm<FeatureDim, 8, true>(layer0, globalSum);

	alignas(32) int8_t group0[ValueGroupGrid][ValueGroupGrid][FeatureDim];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8NoPerm<FeatureDim, 5, true>(group0[i][j], valueSum.group[i][j].data());

	alignas(32) int8_t group1[ValueGroupGrid][ValueGroupGrid][ValueDim];
	starBlock4<ValueDim, FeatureDim>(group1[0][0], group1[0][2], group1[2][0], group1[2][2], group0[0][0], group0[0][2],
									 group0[2][0], group0[2][2], bucket.value_corner);
	starBlock4<ValueDim, FeatureDim>(group1[0][1], group1[1][0], group1[1][2], group1[2][1], group0[0][1], group0[1][0],
									 group0[1][2], group0[2][1], bucket.value_edge);
	starBlock<ValueDim, FeatureDim>(group1[1][1], group0[1][1], bucket.value_center);

	alignas(32) int8_t group2[2][2][ValueDim];
	for (int off = 0; off < ValueDim; off += 32) {
		const __m256i v00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[0][0] + off));
		const __m256i v01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[0][1] + off));
		const __m256i v02 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[0][2] + off));
		const __m256i v10 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[1][0] + off));
		const __m256i v11 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[1][1] + off));
		const __m256i v12 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[1][2] + off));
		const __m256i v20 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[2][0] + off));
		const __m256i v21 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[2][1] + off));
		const __m256i v22 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[2][2] + off));

		const __m256i a01 = _mm256_avg_epu8(v00, v01);
		const __m256i a11 = _mm256_avg_epu8(v10, v11);
		const __m256i b01 = _mm256_avg_epu8(v01, v02);
		const __m256i b11 = _mm256_avg_epu8(v11, v12);
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[0][0] + off), _mm256_avg_epu8(a01, a11));
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[0][1] + off), _mm256_avg_epu8(b01, b11));
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[1][0] + off),
						   _mm256_avg_epu8(a11, _mm256_avg_epu8(v20, v21)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[1][1] + off),
						   _mm256_avg_epu8(b11, _mm256_avg_epu8(v21, v22)));
	}

	starBlock4<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim, layer0 + FeatureDim + 1 * ValueDim,
								   layer0 + FeatureDim + 2 * ValueDim, layer0 + FeatureDim + 3 * ValueDim, group2[0][0],
								   group2[0][1], group2[1][0], group2[1][1], bucket.value_quad);

	alignas(32) int32_t layer1i32[ValueDim];
	alignas(32) int8_t layer1[ValueDim];
	linearI8<ValueDim, FeatureDim + ValueDim * 4, false>(layer1i32, layer0, bucket.value_l1.weight,
														 bucket.value_l1.bias);
	creluI32ToI8NoPerm<ValueDim, 7, false>(layer1, layer1i32);

	alignas(32) int32_t layer2i32[ValueDim];
	alignas(32) int8_t layer2[ValueDim];
	linearI8<ValueDim, ValueDim, false>(layer2i32, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8NoPerm<ValueDim, 7, false>(layer2, layer2i32);

	alignas(16) int32_t layer3i32[4];
	linearI8Out4(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

void evalPolicyHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket,
					const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
					const int* candidates, int count, float* scores) {
	alignas(32) int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	alignas(32) int8_t layer0[FeatureDim];
	creluI32ToI8NoPerm<FeatureDim, 8, true>(layer0, globalSum);

	alignas(32) int32_t layer1i32[PolicyDim * 2];
	alignas(32) int8_t layer1[PolicyDim * 2];
	linearI8<PolicyDim * 2, FeatureDim, false>(layer1i32, layer0, bucket.policy_pwconv_layer_l1.weight,
											   bucket.policy_pwconv_layer_l1.bias);
	creluI32ToI8NoPerm<PolicyDim * 2, 7, false>(layer1, layer1i32);

	constexpr int DynWSize = PolicyPWConvDim * PolicyDim;
	alignas(32) int32_t layer2i32[DynWSize + PolicyPWConvDim];
	alignas(32) int16_t pwconvW[DynWSize];
	linearI8<DynWSize + PolicyPWConvDim, PolicyDim * 2, false>(layer2i32, layer1, bucket.policy_pwconv_layer_l2.weight,
															   bucket.policy_pwconv_layer_l2.bias);
	// Unpermuted packs_epi32 matches preprocessDynamicPack32 row order.
	for (int i = 0; i < DynWSize; i += 16) {
		__m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + i + 0));
		__m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + i + 8));
		_mm256_store_si256(reinterpret_cast<__m256i*>(pwconvW + i), _mm256_packs_epi32(lo, hi));
	}

	const AccOp::R bLo = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + DynWSize + 0)), 7));
	const AccOp::R bHi = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + DynWSize + 8)), 7));

	const __m256 outWLo = _mm256_loadu_ps(bucket.policy_output_weight + 0);
	const __m256 outWHi = _mm256_loadu_ps(bucket.policy_output_weight + 8);
	const __m128 outBias4 = _mm_set1_ps(bucket.policy_output_bias);
	const __m256i zero = _mm256_setzero_si256();

	// 4-way batched policy scoring: 8 accumulator YMMs fit cleanly in 16 YMM registers.
	for (int i = 0; i < count; i += 4) {
		const int rem = std::min(4, count - i);
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 1 ? 1 : 0)]]]].data();
		const int16_t* p2 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 2 ? 2 : 0)]]]].data();
		const int16_t* p3 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 3 ? 3 : 0)]]]].data();

		AccOp::R a0lo = bLo, a0hi = bHi;
		AccOp::R a1lo = bLo, a1hi = bHi;
		AccOp::R a2lo = bLo, a2hi = bHi;
		AccOp::R a3lo = bLo, a3hi = bHi;

		for (int c = 0; c < PolicyDim / 2; ++c) {
			int32_t v0, v1, v2, v3;
			std::memcpy(&v0, p0 + c * 2, 4);
			std::memcpy(&v1, p1 + c * 2, 4);
			std::memcpy(&v2, p2 + c * 2, 4);
			std::memcpy(&v3, p3 + c * 2, 4);
			const __m256i in0 = _mm256_max_epi16(_mm256_set1_epi32(v0), zero);
			const __m256i in1 = _mm256_max_epi16(_mm256_set1_epi32(v1), zero);
			const __m256i in2 = _mm256_max_epi16(_mm256_set1_epi32(v2), zero);
			const __m256i in3 = _mm256_max_epi16(_mm256_set1_epi32(v3), zero);

			const int16_t* wBase = pwconvW + c * PolicyPWConvDim * 2;
			const __m256i wLo = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 0));
			const __m256i wHi = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 16));

			AccOp::dot2_i16(a0lo, in0, wLo);
			AccOp::dot2_i16(a1lo, in1, wLo);
			AccOp::dot2_i16(a2lo, in2, wLo);
			AccOp::dot2_i16(a3lo, in3, wLo);
			AccOp::dot2_i16(a0hi, in0, wHi);
			AccOp::dot2_i16(a1hi, in1, wHi);
			AccOp::dot2_i16(a2hi, in2, wHi);
			AccOp::dot2_i16(a3hi, in3, wHi);
		}

		if (rem == 4) {
			scorePolicy4(scores + i, AccOp::toI32(a0lo), AccOp::toI32(a0hi), AccOp::toI32(a1lo), AccOp::toI32(a1hi),
						 AccOp::toI32(a2lo), AccOp::toI32(a2hi), AccOp::toI32(a3lo), AccOp::toI32(a3hi), outWLo, outWHi,
						 outBias4);
		} else {
			alignas(16) float tmp[4];
			scorePolicy4(tmp, AccOp::toI32(a0lo), AccOp::toI32(a0hi), AccOp::toI32(a1lo), AccOp::toI32(a1hi),
						 AccOp::toI32(a2lo), AccOp::toI32(a2hi), AccOp::toI32(a3lo), AccOp::toI32(a3hi), outWLo, outWHi,
						 outBias4);
			for (int k = 0; k < rem; ++k)
				scores[i + k] = tmp[k];
		}
	}
}

namespace {

template <int Size, int Shift, bool NoReLU>
NNUE_FORCE_INLINE void creluI32ToI8Linear(int8_t out[Size], const int32_t in[Size]) {
	static_assert(Size % 32 == 0);
	const __m256i zero = _mm256_setzero_si256();
	const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	for (int i = 0; i < Size; i += 32) {
		__m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 0));
		__m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 8));
		__m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 16));
		__m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(in + i + 24));
		__m256i p01 = _mm256_packs_epi32(v0, v1);
		__m256i p23 = _mm256_packs_epi32(v2, v3);
		if constexpr (Shift > 0) {
			p01 = _mm256_srai_epi16(p01, Shift);
			p23 = _mm256_srai_epi16(p23, Shift);
		}
		__m256i res = _mm256_packs_epi16(p01, p23);
		if constexpr (!NoReLU)
			res = _mm256_max_epi8(res, zero);
		res = _mm256_permutevar8x32_epi32(res, perm);
		_mm256_store_si256(reinterpret_cast<__m256i*>(out + i), res);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U8I8Linear(int8_t out[OutSize], const int8_t u8[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 16 == 0);
	int i = 0;
	for (; i + 32 <= OutSize; i += 32) {
		__m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u8 + 2 * i + 0));
		__m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u8 + 2 * i + 32));
		__m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(i8 + 2 * i + 0));
		__m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(i8 + 2 * i + 32));
		__m256i d0 = _mm256_srai_epi16(_mm256_maddubs_epi16(a0, b0), 7);
		__m256i d1 = _mm256_srai_epi16(_mm256_maddubs_epi16(a1, b1), 7);
		__m256i res = _mm256_permute4x64_epi64(_mm256_packs_epi16(d0, d1), 0xD8);
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
	}
	if constexpr (OutSize % 32 != 0) {
		__m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u8 + 2 * i + 0));
		__m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u8 + 2 * i + 16));
		__m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(i8 + 2 * i + 0));
		__m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(i8 + 2 * i + 16));
		__m128i d0 = _mm_srai_epi16(_mm_maddubs_epi16(a0, b0), 7);
		__m128i d1 = _mm_srai_epi16(_mm_maddubs_epi16(a1, b1), 7);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_packs_epi16(d0, d1));
	}
}

template <int F> inline void sumMix10ValueGroups(int32_t global[F], const mix10::ValueSumType<F>& valueSum) {
	for (int off = 0; off < F; off += 8) {
		__m256i acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[0][0].data() + off));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[0][1].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[0][2].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[1][0].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[1][1].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[1][2].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[2][0].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[2][1].data() + off)));
		acc = _mm256_add_epi32(acc,
							   _mm256_load_si256(reinterpret_cast<const __m256i*>(valueSum.group[2][2].data() + off)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(global + off), acc);
	}
}

template <int F>
NNUE_FORCE_INLINE void accumulateMix10ConvAndValue(const mix10::Weight<F>& w, int cx, int cy, __m256i oldFeats[F / 16],
												   __m256i newFeats[F / 16],
												   std::array<int16_t, mix10::FeatDWConvDim>* deltaConv,
												   mix10::ValueSumType<F>& valueSumNew) {
	constexpr int NumVecs = F / 16;
	for (int b = 0; b < 2; ++b) {
		oldFeats[b] = _mm256_slli_epi16(oldFeats[b], 2);
		newFeats[b] = _mm256_slli_epi16(newFeats[b], 2);
	}
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			for (int b = 0; b < 2; ++b) {
				const __m256i convW = _mm256_load_si256(reinterpret_cast<const __m256i*>(convWeightBase + b * 16));
				const __m256i delta =
					_mm256_sub_epi16(_mm256_mulhi_epi16(convW, newFeats[b]), _mm256_mulhi_epi16(convW, oldFeats[b]));
				__m256i* dst = reinterpret_cast<__m256i*>(convPtr + b * 16);
				_mm256_store_si256(dst, _mm256_add_epi16(_mm256_load_si256(dst), delta));
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int b = 2; b < NumVecs; ++b) {
		const __m256i diff = _mm256_sub_epi16(newFeats[b], oldFeats[b]);
		const __m256i d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff));
		const __m256i d1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(diff, 1));
		__m256i* p0 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 0) * 8);
		__m256i* p1 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 1) * 8);
		_mm256_store_si256(p0, _mm256_add_epi32(_mm256_load_si256(p0), d0));
		_mm256_store_si256(p1, _mm256_add_epi32(_mm256_load_si256(p1), d1));
	}
}

template <int F>
inline void updateMix10SharedSmall(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket) {
	if (valueSum.small_valid)
		return;

	alignas(32) int32_t globalSum[F];
	sumMix10ValueGroups<F>(globalSum, valueSum);

	alignas(32) int8_t layer0[F];
	creluI32ToI8Linear<F, 8, true>(layer0, globalSum);

	alignas(32) int32_t layer1i32[mix10::ValueDim];
	alignas(32) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, F, false>(layer1i32, layer0, bucket.value_small_l1.weight, bucket.value_small_l1.bias);
	creluI32ToI8Linear<mix10::ValueDim, 7, false>(layer1, layer1i32);

	alignas(32) int32_t layer2i32[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer2i32, layer1, bucket.value_small_l2.weight,
													  bucket.value_small_l2.bias);
	creluI32ToI8Linear<mix10::ValueDim, 7, false>(valueSum.small_value_feature.data(), layer2i32);
	valueSum.small_valid = true;
}

template <int F>
inline void updateMix10SharedLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket) {
	if (valueSum.large_valid)
		return;

	updateMix10SharedSmall<F>(valueSum, bucket);

	alignas(32) int8_t group0In[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8Linear<F, 5, true>(group0In[i][j], valueSum.group[i][j].data());

	alignas(32) int32_t gatei32[F * 2];
	alignas(32) int8_t gate[F * 2];
	linearI8<F * 2, mix10::ValueDim, false>(gatei32, valueSum.small_value_feature.data(), bucket.value_gate.weight,
											bucket.value_gate.bias);
	creluI32ToI8Linear<F * 2, 7, true>(gate, gatei32);

	alignas(32) int8_t group0[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i) {
		for (int j = 0; j < ValueGroupGrid; ++j) {
			dot2U8I8Linear<F / 2>(group0[i][j], group0In[i][j], gate);
			dot2U8I8Linear<F / 2>(group0[i][j] + F / 2, group0In[i][j], gate + F);
		}
	}

	alignas(32) int8_t group1[ValueGroupGrid][ValueGroupGrid][mix10::ValueDim];
	{
		alignas(32) int32_t tmp[4][mix10::ValueDim];
		int32_t* const outs[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
		const int8_t* const cornerIns[4] = {group0[0][0], group0[0][2], group0[2][0], group0[2][2]};
		linearI8Batch<4, mix10::ValueDim, F, true>(outs, cornerIns, bucket.value_corner.weight,
												   bucket.value_corner.bias);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[0][0], tmp[0]);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[0][2], tmp[1]);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[2][0], tmp[2]);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[2][2], tmp[3]);

		const int8_t* const edgeIns[4] = {group0[0][1], group0[1][0], group0[1][2], group0[2][1]};
		linearI8Batch<4, mix10::ValueDim, F, true>(outs, edgeIns, bucket.value_edge.weight, bucket.value_edge.bias);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[0][1], tmp[0]);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[1][0], tmp[1]);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[1][2], tmp[2]);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[2][1], tmp[3]);

		linearI8<mix10::ValueDim, F, true>(tmp[0], group0[1][1], bucket.value_center.weight, bucket.value_center.bias);
		creluI32ToI8Linear<mix10::ValueDim, 7, false>(group1[1][1], tmp[0]);
	}

	alignas(32) int8_t group2[2][2][mix10::ValueDim];
	for (int off = 0; off < mix10::ValueDim; off += 32) {
		const __m256i v00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[0][0] + off));
		const __m256i v01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[0][1] + off));
		const __m256i v02 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[0][2] + off));
		const __m256i v10 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[1][0] + off));
		const __m256i v11 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[1][1] + off));
		const __m256i v12 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[1][2] + off));
		const __m256i v20 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[2][0] + off));
		const __m256i v21 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[2][1] + off));
		const __m256i v22 = _mm256_load_si256(reinterpret_cast<const __m256i*>(group1[2][2] + off));

		const __m256i a01 = _mm256_avg_epu8(v00, v01);
		const __m256i a11 = _mm256_avg_epu8(v10, v11);
		const __m256i b01 = _mm256_avg_epu8(v01, v02);
		const __m256i b11 = _mm256_avg_epu8(v11, v12);
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[0][0] + off), _mm256_avg_epu8(a01, a11));
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[0][1] + off), _mm256_avg_epu8(b01, b11));
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[1][0] + off),
						   _mm256_avg_epu8(a11, _mm256_avg_epu8(v20, v21)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(group2[1][1] + off),
						   _mm256_avg_epu8(b11, _mm256_avg_epu8(v21, v22)));
	}

	alignas(32) int8_t layer0[mix10::ValueDim * 5];
	std::memcpy(layer0, valueSum.small_value_feature.data(), mix10::ValueDim);
	{
		alignas(32) int32_t tmp[4][mix10::ValueDim];
		int32_t* const outs[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
		const int8_t* const quadIns[4] = {group2[0][0], group2[0][1], group2[1][0], group2[1][1]};
		linearI8Batch<4, mix10::ValueDim, mix10::ValueDim, false>(outs, quadIns, bucket.value_quad.weight,
																  bucket.value_quad.bias);
		for (int q = 0; q < 4; ++q)
			creluI32ToI8Linear<mix10::ValueDim, 7, false>(layer0 + (1 + q) * mix10::ValueDim, tmp[q]);
	}

	alignas(32) int32_t layer1i32[mix10::ValueDim];
	alignas(32) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim * 5, false>(layer1i32, layer0, bucket.value_l1.weight,
														  bucket.value_l1.bias);
	creluI32ToI8Linear<mix10::ValueDim, 7, false>(layer1, layer1i32);

	alignas(32) int32_t layer2i32[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer2i32, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8Linear<mix10::ValueDim, 7, false>(valueSum.large_value_feature.data(), layer2i32);
	valueSum.large_valid = true;
}

} // namespace

template <int F> void preprocessMix10Weights(mix10::Weight<F>& w) {
	for (int bucketIdx = 0; bucketIdx < mix10::NumHeadBucket; ++bucketIdx) {
		auto& b = w.buckets[bucketIdx];

		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.policy_small_pwconv_weight_1.weight);
		transposeDynamicWeightRows<mix10::PolicySOutDim, mix10::PolicySInDim, 2, mix10::ValueDim>(
			b.policy_small_pwconv_weight_2.weight, b.policy_small_pwconv_weight_2.bias);
		preprocessDynamicPack32<mix10::PolicySOutDim * mix10::PolicySInDim, mix10::ValueDim>(
			b.policy_small_pwconv_weight_2.weight, b.policy_small_pwconv_weight_2.bias);
		transposeChunks<mix10::PolicySOutDim*(mix10::PolicySInDim + 1), mix10::ValueDim, 4>(
			b.policy_small_pwconv_weight_2.weight);

		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.policy_large_pwconv_weight_0.weight);
		transposeDynamicWeightRows<mix10::PolicyLMidDim, mix10::PolicyLInDim, 2, mix10::ValueDim>(
			b.policy_large_pwconv_weight_1.weight, b.policy_large_pwconv_weight_1.bias);
		preprocessDynamicPack32<mix10::PolicyLMidDim * mix10::PolicyLInDim, mix10::ValueDim>(
			b.policy_large_pwconv_weight_1.weight, b.policy_large_pwconv_weight_1.bias);
		transposeChunks<mix10::PolicyLMidDim*(mix10::PolicyLInDim + 1), mix10::ValueDim, 4>(
			b.policy_large_pwconv_weight_1.weight);

		transposeDynamicWeightRows<mix10::PolicyLOutDim, mix10::PolicyLMidDim, 2, mix10::ValueDim>(
			b.policy_large_pwconv_weight_2.weight, b.policy_large_pwconv_weight_2.bias);
		preprocessDynamicPack32<mix10::PolicyLOutDim * mix10::PolicyLMidDim, mix10::ValueDim>(
			b.policy_large_pwconv_weight_2.weight, b.policy_large_pwconv_weight_2.bias);
		transposeChunks<mix10::PolicyLOutDim*(mix10::PolicyLMidDim + 1), mix10::ValueDim, 4>(
			b.policy_large_pwconv_weight_2.weight);

		transposeChunks<mix10::ValueDim, F, 4>(b.value_small_l1.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.value_small_l2.weight);

		transposeChunks<F * 2, mix10::ValueDim, 4>(b.value_gate.weight);
		foldSignedPrebias<mix10::ValueDim, F>(b.value_corner.weight, b.value_corner.bias);
		foldSignedPrebias<mix10::ValueDim, F>(b.value_edge.weight, b.value_edge.bias);
		foldSignedPrebias<mix10::ValueDim, F>(b.value_center.weight, b.value_center.bias);
		transposeChunks<mix10::ValueDim, F, 4>(b.value_corner.weight);
		transposeChunks<mix10::ValueDim, F, 4>(b.value_edge.weight);
		transposeChunks<mix10::ValueDim, F, 4>(b.value_center.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.value_quad.weight);

		transposeChunks<mix10::ValueDim, mix10::ValueDim * 5, 4>(b.value_l1.weight);
		transposeChunks<mix10::ValueDim, mix10::ValueDim, 4>(b.value_l2.weight);
	}
}

template <int F>
void mix10AccumInit(const mix10::Weight<F>& w, const std::array<uint32_t, 4>* indexTable,
					std::array<int16_t, F>* mapSum, std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
					mix10::ValueSumType<F>& valueSum0) {
	constexpr int NumVecs = F / 16;
	const __m256i zero = _mm256_setzero_si256();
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

			__m256i feat[NumVecs];
			for (int b = 0; b < NumVecs; ++b) {
				__m256i s = _mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + b * 16)),
											 _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + b * 16)));
				__m256i t = _mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r2 + b * 16)),
											 _mm256_load_si256(reinterpret_cast<const __m256i*>(r3 + b * 16)));
				s = _mm256_add_epi16(s, t);
				_mm256_store_si256(reinterpret_cast<__m256i*>(ms + b * 16), s);
				feat[b] = _mm256_max_epi16(s, zero);
			}

			for (int b = 0; b < 2; ++b) {
				const __m256i convIn = _mm256_slli_epi16(feat[b], 2);
				for (int dy = 0; dy <= 2; ++dy) {
					for (int dx = 0; dx <= 2; ++dx) {
						const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
						const __m256i convW = _mm256_load_si256(
							reinterpret_cast<const __m256i*>(w.feature_dwconv_weight[8 - dy * 3 - dx] + b * 16));
						__m256i* dst = reinterpret_cast<__m256i*>(mapConv[outerIdx].data() + b * 16);
						_mm256_store_si256(dst,
										   _mm256_add_epi16(_mm256_load_si256(dst), _mm256_mulhi_epi16(convW, convIn)));
					}
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int b = 2; b < NumVecs; ++b) {
				const __m256i d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(feat[b]));
				const __m256i d1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(feat[b], 1));
				__m256i* p0 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 0) * 8);
				__m256i* p1 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 1) * 8);
				_mm256_store_si256(p0, _mm256_add_epi32(_mm256_load_si256(p0), d0));
				_mm256_store_si256(p1, _mm256_add_epi32(_mm256_load_si256(p1), d1));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const int16_t* mc = mapConv[outerIdx].data();
			for (int b = 0; b < 2; ++b) {
				const __m256i r =
					_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(mc + b * 16)), zero);
				const __m256i d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(r));
				const __m256i d1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(r, 1));
				__m256i* p0 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 0) * 8);
				__m256i* p1 = reinterpret_cast<__m256i*>(vGroup + (2 * b + 1) * 8);
				_mm256_store_si256(p0, _mm256_add_epi32(_mm256_load_si256(p0), d0));
				_mm256_store_si256(p1, _mm256_add_epi32(_mm256_load_si256(p1), d1));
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
	constexpr int NumVecs = F / 16;
	const __m256i zero = _mm256_setzero_si256();
	std::memcpy(valueSumNew.group, valueSumOld.group, sizeof(valueSumNew.group));
	valueSumNew.small_valid = false;
	valueSumNew.large_valid = false;

	{
		__m256i oldFeats[NumVecs];
		__m256i newFeats[NumVecs];
		const int16_t* oldSrc = mapSum[centerOldIdx].data();
		int16_t* newDst = mapSum[centerNewIdx].data();
		for (int b = 0; b < NumVecs; ++b) {
			const __m256i oldV = _mm256_load_si256(reinterpret_cast<const __m256i*>(oldSrc + b * 16));
			__m256i cur = oldV;
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldRow[dir] != centerNewRow[dir]) {
					const int m = dir / 2;
					const __m256i subV =
						_mm256_load_si256(reinterpret_cast<const __m256i*>(w.rowPtr(m, centerOldRow[dir]) + b * 16));
					const __m256i addV =
						_mm256_load_si256(reinterpret_cast<const __m256i*>(w.rowPtr(m, centerNewRow[dir]) + b * 16));
					cur = _mm256_add_epi16(_mm256_sub_epi16(cur, subV), addV);
				}
			}
			_mm256_store_si256(reinterpret_cast<__m256i*>(newDst + b * 16), cur);
			oldFeats[b] = _mm256_max_epi16(oldV, zero);
			newFeats[b] = _mm256_max_epi16(cur, zero);
		}
		accumulateMix10ConvAndValue<F>(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	for (int i = 0; i < changeCount; ++i) {
		const mix10::OnePointChange& ch = changes[i];
		if (i + 2 < changeCount) {
			const mix10::OnePointChange& pf = changes[i + 2];
			prefetchFeatureRows<F>(w.rowPtr(pf.mappingIdx, pf.oldRowIdx));
			prefetchFeatureRows<F>(w.rowPtr(pf.mappingIdx, pf.newRowIdx));
		}
		const int16_t* oldRow = w.rowPtr(ch.mappingIdx, ch.oldRowIdx);
		const int16_t* newRow = w.rowPtr(ch.mappingIdx, ch.newRowIdx);
		const int16_t* oldSrc = mapSum[ch.oldMapIdx].data();
		int16_t* newDst = mapSum[ch.newMapIdx].data();

		__m256i oldFeats[NumVecs];
		__m256i newFeats[NumVecs];
		for (int b = 0; b < NumVecs; ++b) {
			const __m256i oldV = _mm256_load_si256(reinterpret_cast<const __m256i*>(oldSrc + b * 16));
			const __m256i subV = _mm256_load_si256(reinterpret_cast<const __m256i*>(oldRow + b * 16));
			const __m256i addV = _mm256_load_si256(reinterpret_cast<const __m256i*>(newRow + b * 16));
			const __m256i newV = _mm256_add_epi16(_mm256_sub_epi16(oldV, subV), addV);
			_mm256_store_si256(reinterpret_cast<__m256i*>(newDst + b * 16), newV);
			oldFeats[b] = _mm256_max_epi16(oldV, zero);
			newFeats[b] = _mm256_max_epi16(newV, zero);
		}
		accumulateMix10ConvAndValue<F>(w, ch.x, ch.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

template <int F>
int mix10AccumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
						   std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
						   std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
	const __m256i zero = _mm256_setzero_si256();
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;
		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		__m256i vg0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(vGroup + 0));
		__m256i vg1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(vGroup + 8));
		__m256i vg2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(vGroup + 16));
		__m256i vg3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(vGroup + 24));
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

			const __m256i old0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(oldRow + 0));
			const __m256i old1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(oldRow + 16));
			const __m256i del0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(delRow + 0));
			const __m256i del1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(delRow + 16));
			_mm256_store_si256(reinterpret_cast<__m256i*>(delRow + 0), zero);
			_mm256_store_si256(reinterpret_cast<__m256i*>(delRow + 16), zero);

			const __m256i new0 = _mm256_add_epi16(old0, del0);
			const __m256i new1 = _mm256_add_epi16(old1, del1);
			_mm256_store_si256(reinterpret_cast<__m256i*>(newRow + 0), new0);
			_mm256_store_si256(reinterpret_cast<__m256i*>(newRow + 16), new1);

			const __m256i diff0 = _mm256_sub_epi16(_mm256_max_epi16(new0, zero), _mm256_max_epi16(old0, zero));
			const __m256i diff1 = _mm256_sub_epi16(_mm256_max_epi16(new1, zero), _mm256_max_epi16(old1, zero));
			vg0 = _mm256_add_epi32(vg0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff0)));
			vg1 = _mm256_add_epi32(vg1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(diff0, 1)));
			vg2 = _mm256_add_epi32(vg2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff1)));
			vg3 = _mm256_add_epi32(vg3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(diff1, 1)));
			++newMapConvIdx;
		}
		_mm256_store_si256(reinterpret_cast<__m256i*>(vGroup + 0), vg0);
		_mm256_store_si256(reinterpret_cast<__m256i*>(vGroup + 8), vg1);
		_mm256_store_si256(reinterpret_cast<__m256i*>(vGroup + 16), vg2);
		_mm256_store_si256(reinterpret_cast<__m256i*>(vGroup + 24), vg3);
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

	alignas(32) int32_t layer1i32[mix10::ValueDim];
	alignas(32) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer1i32, valueSum.small_value_feature.data(),
													  bucket.policy_small_pwconv_weight_1.weight,
													  bucket.policy_small_pwconv_weight_1.bias);
	creluI32ToI8Linear<mix10::ValueDim, 7, false>(layer1, layer1i32);

	constexpr int DynWSize = mix10::PolicySOutDim * mix10::PolicySInDim;
	alignas(32) int32_t layer2i32[DynWSize + mix10::PolicySOutDim];
	alignas(32) int16_t pwW[DynWSize];
	linearI8<DynWSize + mix10::PolicySOutDim, mix10::ValueDim, false>(
		layer2i32, layer1, bucket.policy_small_pwconv_weight_2.weight, bucket.policy_small_pwconv_weight_2.bias);
	for (int i = 0; i < DynWSize; i += 16) {
		__m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + i + 0));
		__m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + i + 8));
		_mm256_store_si256(reinterpret_cast<__m256i*>(pwW + i), _mm256_packs_epi32(lo, hi));
	}

	const AccOp::R bLo = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + DynWSize + 0)), 7));
	const AccOp::R bHi = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + DynWSize + 8)), 7));
	const __m256 outWLo = _mm256_loadu_ps(bucket.policy_small_output_weight + 0);
	const __m256 outWHi = _mm256_loadu_ps(bucket.policy_small_output_weight + 8);
	const __m128 outBias4 = _mm_set1_ps(bucket.policy_small_output_bias);
	const __m256i zero = _mm256_setzero_si256();

	for (int i = 0; i < count; i += 4) {
		const int rem = std::min(4, count - i);
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 1 ? 1 : 0)]]]].data();
		const int16_t* p2 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 2 ? 2 : 0)]]]].data();
		const int16_t* p3 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 3 ? 3 : 0)]]]].data();

		AccOp::R a0lo = bLo, a0hi = bHi;
		AccOp::R a1lo = bLo, a1hi = bHi;
		AccOp::R a2lo = bLo, a2hi = bHi;
		AccOp::R a3lo = bLo, a3hi = bHi;

		for (int c = 0; c < mix10::PolicySInDim / 2; ++c) {
			int32_t v0, v1, v2, v3;
			std::memcpy(&v0, p0 + c * 2, 4);
			std::memcpy(&v1, p1 + c * 2, 4);
			std::memcpy(&v2, p2 + c * 2, 4);
			std::memcpy(&v3, p3 + c * 2, 4);
			const __m256i in0 = _mm256_max_epi16(_mm256_set1_epi32(v0), zero);
			const __m256i in1 = _mm256_max_epi16(_mm256_set1_epi32(v1), zero);
			const __m256i in2 = _mm256_max_epi16(_mm256_set1_epi32(v2), zero);
			const __m256i in3 = _mm256_max_epi16(_mm256_set1_epi32(v3), zero);

			const int16_t* wBase = pwW + c * mix10::PolicySOutDim * 2;
			const __m256i wLo = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 0));
			const __m256i wHi = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 16));

			AccOp::dot2_i16(a0lo, in0, wLo);
			AccOp::dot2_i16(a1lo, in1, wLo);
			AccOp::dot2_i16(a2lo, in2, wLo);
			AccOp::dot2_i16(a3lo, in3, wLo);
			AccOp::dot2_i16(a0hi, in0, wHi);
			AccOp::dot2_i16(a1hi, in1, wHi);
			AccOp::dot2_i16(a2hi, in2, wHi);
			AccOp::dot2_i16(a3hi, in3, wHi);
		}

		if (rem == 4) {
			scorePolicy4(scores + i, AccOp::toI32(a0lo), AccOp::toI32(a0hi), AccOp::toI32(a1lo), AccOp::toI32(a1hi),
						 AccOp::toI32(a2lo), AccOp::toI32(a2hi), AccOp::toI32(a3lo), AccOp::toI32(a3hi), outWLo, outWHi,
						 outBias4);
		} else {
			alignas(16) float tmp[4];
			scorePolicy4(tmp, AccOp::toI32(a0lo), AccOp::toI32(a0hi), AccOp::toI32(a1lo), AccOp::toI32(a1hi),
						 AccOp::toI32(a2lo), AccOp::toI32(a2hi), AccOp::toI32(a3lo), AccOp::toI32(a3hi), outWLo, outWHi,
						 outBias4);
			for (int k = 0; k < rem; ++k)
				scores[i + k] = tmp[k];
		}
	}
}

template <int F>
void mix10EvalPolicyLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedLarge<F>(valueSum, bucket);

	alignas(32) int32_t layer1i32[mix10::ValueDim];
	alignas(32) int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer1i32, valueSum.large_value_feature.data(),
													  bucket.policy_large_pwconv_weight_0.weight,
													  bucket.policy_large_pwconv_weight_0.bias);
	creluI32ToI8Linear<mix10::ValueDim, 7, false>(layer1, layer1i32);

	constexpr int DynW1Size = mix10::PolicyLMidDim * mix10::PolicyLInDim;
	alignas(32) int32_t layer2i32[DynW1Size + mix10::PolicyLMidDim];
	alignas(32) int16_t pw1W[DynW1Size];
	linearI8<DynW1Size + mix10::PolicyLMidDim, mix10::ValueDim, false>(
		layer2i32, layer1, bucket.policy_large_pwconv_weight_1.weight, bucket.policy_large_pwconv_weight_1.bias);
	for (int i = 0; i < DynW1Size; i += 16) {
		__m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + i + 0));
		__m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + i + 8));
		_mm256_store_si256(reinterpret_cast<__m256i*>(pw1W + i), _mm256_packs_epi32(lo, hi));
	}
	const AccOp::R b1Lo = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + DynW1Size + 0)), 7));
	const AccOp::R b1Hi = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer2i32 + DynW1Size + 8)), 7));

	constexpr int DynW2Size = mix10::PolicyLOutDim * mix10::PolicyLMidDim;
	alignas(32) int32_t layer3i32[DynW2Size + mix10::PolicyLOutDim];
	alignas(32) int16_t pw2W[DynW2Size];
	linearI8<DynW2Size + mix10::PolicyLOutDim, mix10::ValueDim, false>(
		layer3i32, layer1, bucket.policy_large_pwconv_weight_2.weight, bucket.policy_large_pwconv_weight_2.bias);
	for (int i = 0; i < DynW2Size; i += 16) {
		__m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer3i32 + i + 0));
		__m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(layer3i32 + i + 8));
		_mm256_store_si256(reinterpret_cast<__m256i*>(pw2W + i), _mm256_packs_epi32(lo, hi));
	}
	const AccOp::R b2Lo = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer3i32 + DynW2Size + 0)), 7));
	const AccOp::R b2Hi = AccOp::fromI32(
		_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(layer3i32 + DynW2Size + 8)), 7));

	const __m256 outWLo = _mm256_loadu_ps(bucket.policy_large_output_weight + 0);
	const __m256 outWHi = _mm256_loadu_ps(bucket.policy_large_output_weight + 8);
	const __m128 outBias4 = _mm_set1_ps(bucket.policy_large_output_bias);
	const __m256i zero = _mm256_setzero_si256();

	for (int i = 0; i < count; i += 4) {
		const int rem = std::min(4, count - i);
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 1 ? 1 : 0)]]]].data();
		const int16_t* p2 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 2 ? 2 : 0)]]]].data();
		const int16_t* p3 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 3 ? 3 : 0)]]]].data();

		AccOp::R m0lo = b1Lo, m0hi = b1Hi;
		AccOp::R m1lo = b1Lo, m1hi = b1Hi;
		AccOp::R m2lo = b1Lo, m2hi = b1Hi;
		AccOp::R m3lo = b1Lo, m3hi = b1Hi;

		for (int c = 0; c < mix10::PolicyLInDim / 2; ++c) {
			int32_t v0, v1, v2, v3;
			std::memcpy(&v0, p0 + c * 2, 4);
			std::memcpy(&v1, p1 + c * 2, 4);
			std::memcpy(&v2, p2 + c * 2, 4);
			std::memcpy(&v3, p3 + c * 2, 4);
			const __m256i in0 = _mm256_max_epi16(_mm256_set1_epi32(v0), zero);
			const __m256i in1 = _mm256_max_epi16(_mm256_set1_epi32(v1), zero);
			const __m256i in2 = _mm256_max_epi16(_mm256_set1_epi32(v2), zero);
			const __m256i in3 = _mm256_max_epi16(_mm256_set1_epi32(v3), zero);

			const int16_t* wBase = pw1W + c * mix10::PolicyLMidDim * 2;
			const __m256i wLo = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 0));
			const __m256i wHi = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 16));

			AccOp::dot2_i16(m0lo, in0, wLo);
			AccOp::dot2_i16(m1lo, in1, wLo);
			AccOp::dot2_i16(m2lo, in2, wLo);
			AccOp::dot2_i16(m3lo, in3, wLo);
			AccOp::dot2_i16(m0hi, in0, wHi);
			AccOp::dot2_i16(m1hi, in1, wHi);
			AccOp::dot2_i16(m2hi, in2, wHi);
			AccOp::dot2_i16(m3hi, in3, wHi);
		}

		alignas(32) int16_t mid[4][mix10::PolicyLMidDim];
		auto packMid = [&](int k, __m256i lo, __m256i hi) {
			__m256i p = _mm256_packs_epi32(_mm256_srai_epi32(lo, 14), _mm256_srai_epi32(hi, 14));
			p = _mm256_max_epi16(_mm256_permute4x64_epi64(p, 0xD8), zero);
			_mm256_store_si256(reinterpret_cast<__m256i*>(mid[k]), p);
		};
		packMid(0, AccOp::toI32(m0lo), AccOp::toI32(m0hi));
		packMid(1, AccOp::toI32(m1lo), AccOp::toI32(m1hi));
		packMid(2, AccOp::toI32(m2lo), AccOp::toI32(m2hi));
		packMid(3, AccOp::toI32(m3lo), AccOp::toI32(m3hi));

		AccOp::R a0lo = b2Lo, a0hi = b2Hi;
		AccOp::R a1lo = b2Lo, a1hi = b2Hi;
		AccOp::R a2lo = b2Lo, a2hi = b2Hi;
		AccOp::R a3lo = b2Lo, a3hi = b2Hi;

		for (int c = 0; c < mix10::PolicyLMidDim / 2; ++c) {
			int32_t v0, v1, v2, v3;
			std::memcpy(&v0, mid[0] + c * 2, 4);
			std::memcpy(&v1, mid[1] + c * 2, 4);
			std::memcpy(&v2, mid[2] + c * 2, 4);
			std::memcpy(&v3, mid[3] + c * 2, 4);
			const __m256i in0 = _mm256_set1_epi32(v0);
			const __m256i in1 = _mm256_set1_epi32(v1);
			const __m256i in2 = _mm256_set1_epi32(v2);
			const __m256i in3 = _mm256_set1_epi32(v3);

			const int16_t* wBase = pw2W + c * mix10::PolicyLOutDim * 2;
			const __m256i wLo = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 0));
			const __m256i wHi = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + 16));

			AccOp::dot2_i16(a0lo, in0, wLo);
			AccOp::dot2_i16(a1lo, in1, wLo);
			AccOp::dot2_i16(a2lo, in2, wLo);
			AccOp::dot2_i16(a3lo, in3, wLo);
			AccOp::dot2_i16(a0hi, in0, wHi);
			AccOp::dot2_i16(a1hi, in1, wHi);
			AccOp::dot2_i16(a2hi, in2, wHi);
			AccOp::dot2_i16(a3hi, in3, wHi);
		}

		if (rem == 4) {
			scorePolicy4(scores + i, AccOp::toI32(a0lo), AccOp::toI32(a0hi), AccOp::toI32(a1lo), AccOp::toI32(a1hi),
						 AccOp::toI32(a2lo), AccOp::toI32(a2hi), AccOp::toI32(a3lo), AccOp::toI32(a3hi), outWLo, outWHi,
						 outBias4);
		} else {
			alignas(16) float tmp[4];
			scorePolicy4(tmp, AccOp::toI32(a0lo), AccOp::toI32(a0hi), AccOp::toI32(a1lo), AccOp::toI32(a1hi),
						 AccOp::toI32(a2lo), AccOp::toI32(a2hi), AccOp::toI32(a3lo), AccOp::toI32(a3hi), outWLo, outWHi,
						 outBias4);
			for (int k = 0; k < rem; ++k)
				scores[i + k] = tmp[k];
		}
	}
}

#define MOMOKU_INSTANTIATE_MIX10_AVX2(F)                                                                               \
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

MOMOKU_INSTANTIATE_MIX10_AVX2(64)
MOMOKU_INSTANTIATE_MIX10_AVX2(96)
#undef MOMOKU_INSTANTIATE_MIX10_AVX2

#undef NNUE_FORCE_INLINE

} // namespace Momoku::NNUE::backend
