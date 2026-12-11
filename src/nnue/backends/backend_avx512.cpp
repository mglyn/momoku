// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Native x86-64 AVX-512 F/BW/DQ (+ optional AVX512-VNNI/VL) Mix9SVQ NNUE backend
// (512-bit ZMM, zero-permute crelu/dot2, fused starBlock, 16-ZMM register-resident policy, zero SIMDe).

#include "../backend.h"

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__)
#error "backend_avx512.cpp requires native AVX512 F/BW/DQ"
#endif
#if defined(USE_VNNI) && !defined(_MSC_VER) && (!defined(__AVX512VNNI__) || !defined(__AVX512VL__))
#error "AVX512VNNI requires native AVX512 VNNI/VL"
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

constexpr bool UsePrebiasedSigned = HasVnni;

#if defined(__GNUC__) && !defined(__clang__)
struct AccOp {
#if defined(USE_VNNI)
	using R = int32_t __attribute__((vector_size(64)));
#else
	using R = uint32_t __attribute__((vector_size(64)));
#endif

	static NNUE_FORCE_INLINE R fromI32(__m512i v) {
		return reinterpret_cast<R>(v);
	}
	static NNUE_FORCE_INLINE __m512i toI32(R v) {
		return reinterpret_cast<__m512i>(v);
	}
	static NNUE_FORCE_INLINE void dot4_u7i8(R& acc, __m512i a, __m512i b) {
#if defined(USE_VNNI)
		acc = __builtin_ia32_vpdpbusd_v16si(acc, reinterpret_cast<R>(a), reinterpret_cast<R>(b));
#else
		__m512i prod = _mm512_maddubs_epi16(a, b);
		acc += reinterpret_cast<R>(_mm512_madd_epi16(prod, _mm512_set1_epi16(1)));
#endif
	}
	static NNUE_FORCE_INLINE void dot4_i8i8(R& acc, __m512i a, __m512i b) {
		const __m512i hi = _mm512_set1_epi8(static_cast<char>(0x80));
#if defined(USE_VNNI)
		__m512i msb = _mm512_and_si512(a, hi);
		__m512i low7 = _mm512_andnot_si512(hi, a);
		acc = __builtin_ia32_vpdpbusd_v16si(acc, reinterpret_cast<R>(low7), reinterpret_cast<R>(b));
		R msbDot = __builtin_ia32_vpdpbusd_v16si(reinterpret_cast<R>(_mm512_setzero_si512()), reinterpret_cast<R>(msb),
												 reinterpret_cast<R>(b));
		acc = reinterpret_cast<R>(_mm512_sub_epi32(reinterpret_cast<__m512i>(acc), reinterpret_cast<__m512i>(msbDot)));
#else
		const __m512i one = _mm512_set1_epi16(1);
		__m512i msb = _mm512_maddubs_epi16(_mm512_and_si512(a, hi), b);
		__m512i low7 = _mm512_maddubs_epi16(_mm512_andnot_si512(hi, a), b);
		acc += reinterpret_cast<R>(_mm512_madd_epi16(low7, one)) - reinterpret_cast<R>(_mm512_madd_epi16(msb, one));
#endif
	}
	static NNUE_FORCE_INLINE void dot2_i16(R& acc, __m512i a, __m512i b) {
#if defined(USE_VNNI)
		acc = __builtin_ia32_vpdpwssd_v16si(acc, reinterpret_cast<R>(a), reinterpret_cast<R>(b));
#else
		acc += reinterpret_cast<R>(_mm512_madd_epi16(a, b));
#endif
	}
};
#else
struct AccOp {
	using R = __m512i;

	static NNUE_FORCE_INLINE R fromI32(__m512i v) {
		return v;
	}
	static NNUE_FORCE_INLINE __m512i toI32(R v) {
		return v;
	}
	static NNUE_FORCE_INLINE void dot4_u7i8(R& acc, __m512i a, __m512i b) {
#if defined(USE_VNNI)
		acc = _mm512_dpbusd_epi32(acc, a, b);
#else
		__m512i prod = _mm512_maddubs_epi16(a, b);
		acc = _mm512_add_epi32(acc, _mm512_madd_epi16(prod, _mm512_set1_epi16(1)));
#endif
	}
	static NNUE_FORCE_INLINE void dot4_i8i8(R& acc, __m512i a, __m512i b) {
		const __m512i hi = _mm512_set1_epi8(static_cast<char>(0x80));
		__m512i msb = _mm512_and_si512(a, hi);
		__m512i low7 = _mm512_andnot_si512(hi, a);
#if defined(USE_VNNI)
		acc = _mm512_dpbusd_epi32(acc, low7, b);
		msb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), msb, b);
		acc = _mm512_sub_epi32(acc, msb);
#else
		const __m512i one = _mm512_set1_epi16(1);
		msb = _mm512_madd_epi16(_mm512_maddubs_epi16(msb, b), one);
		low7 = _mm512_madd_epi16(_mm512_maddubs_epi16(low7, b), one);
		acc = _mm512_add_epi32(acc, _mm512_sub_epi32(low7, msb));
#endif
	}
	static NNUE_FORCE_INLINE void dot2_i16(R& acc, __m512i a, __m512i b) {
#if defined(USE_VNNI)
		acc = _mm512_dpwssd_epi32(acc, a, b);
#else
		acc = _mm512_add_epi32(acc, _mm512_madd_epi16(a, b));
#endif
	}
};
#endif

template <int OutSize, int InSize> void preprocessCreluInputCols(int8_t weight[OutSize * InSize]) {
	constexpr int Block = 64;
	static_assert(InSize % Block == 0);
	int8_t buf[Block];
	for (int base = 0; base < OutSize * InSize; base += Block) {
		int8_t* blk = weight + base;
		for (int dst = 0; dst < Block; ++dst) {
			const int lane = dst >> 4;
			const int grp = (dst >> 2) & 3;
			const int elem = dst & 3;
			const int src = grp * 16 + lane * 4 + elem;
			buf[dst] = blk[src];
		}
		std::memcpy(blk, buf, Block);
	}
}

template <int OutSize, int InSize> void preprocessDot2InputCols(int8_t weight[OutSize * InSize]) {
	constexpr int Block = 64;
	static_assert(InSize % Block == 0);
	int8_t buf[Block];
	for (int base = 0; base < OutSize * InSize; base += Block) {
		int8_t* blk = weight + base;
		for (int wIdx = 0; wIdx < Block / 2; ++wIdx) {
			const int lane = wIdx >> 3;
			const int half = (wIdx >> 2) & 1;
			const int grp = wIdx & 3;
			const int p = half * 16 + grp * 4 + lane;
			buf[2 * wIdx + 0] = blk[2 * p + 0];
			buf[2 * wIdx + 1] = blk[2 * p + 1];
		}
		std::memcpy(blk, buf, Block);
	}
}

template <int DynamicSize, int HyperInSize> void preprocessDynamicPack32(int8_t* weight, int32_t* bias) {
	constexpr int Block = 32;
	static_assert(DynamicSize % Block == 0);
	using Row = std::array<int8_t, HyperInSize>;
	Row rowBuf[Block];
	int32_t biasBuf[Block];
	for (int base = 0; base < DynamicSize; base += Block) {
		for (int i = 0; i < Block; ++i) {
			const int half = i >> 4;
			const int lane = (i >> 2) & 3;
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

NNUE_FORCE_INLINE __m512i pack4I32ToI8NoPerm(__m512i a0, __m512i a1, __m512i a2, __m512i a3, bool doRelu) {
	__m512i p01 = _mm512_srai_epi16(_mm512_packs_epi32(a0, a1), 7);
	__m512i p23 = _mm512_srai_epi16(_mm512_packs_epi32(a2, a3), 7);
	__m512i res = _mm512_packs_epi16(p01, p23);
	if (doRelu)
		res = _mm512_max_epi8(res, _mm512_setzero_si512());
	return res;
}

template <int Size, int Shift, bool NoReLU>
NNUE_FORCE_INLINE void creluI32ToI8NoPerm(int8_t out[Size], const int32_t in[Size]) {
	static_assert(Size % 64 == 0);
	const __m512i zero = _mm512_setzero_si512();
	for (int i = 0; i < Size; i += 64) {
		__m512i v0 = _mm512_load_si512(in + i + 0);
		__m512i v1 = _mm512_load_si512(in + i + 16);
		__m512i v2 = _mm512_load_si512(in + i + 32);
		__m512i v3 = _mm512_load_si512(in + i + 48);
		__m512i p01 = _mm512_packs_epi32(v0, v1);
		__m512i p23 = _mm512_packs_epi32(v2, v3);
		if constexpr (Shift > 0) {
			p01 = _mm512_srai_epi16(p01, Shift);
			p23 = _mm512_srai_epi16(p23, Shift);
		}
		__m512i res = _mm512_packs_epi16(p01, p23);
		if constexpr (!NoReLU)
			res = _mm512_max_epi8(res, zero);
		_mm512_store_si512(out + i, res);
	}
}

template <int OutSize>
NNUE_FORCE_INLINE void dot2U7I8NoPerm(int8_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) {
	static_assert(OutSize % 64 == 0);
	for (int i = 0; i < OutSize; i += 64) {
		__m512i a0 = _mm512_load_si512(u7 + 2 * i + 0);
		__m512i a1 = _mm512_load_si512(u7 + 2 * i + 64);
		__m512i b0 = _mm512_load_si512(i8 + 2 * i + 0);
		__m512i b1 = _mm512_load_si512(i8 + 2 * i + 64);
		__m512i d0 = _mm512_srai_epi16(_mm512_maddubs_epi16(a0, b0), 7);
		__m512i d1 = _mm512_srai_epi16(_mm512_maddubs_epi16(a1, b1), 7);
		_mm512_store_si512(out + i, _mm512_packs_epi16(d0, d1));
	}
}

template <int OutSize, int InSize, bool SignedInput>
void linearI8(int32_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
			  const int32_t bias[OutSize]) {
	static_assert(OutSize % 16 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 16;
	constexpr int MaxAccRegs = 16;
	[[maybe_unused]] const __m512i signFlip = _mm512_set1_epi8(static_cast<char>(0x80));

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		AccOp::R acc[TileN];
		for (int t = 0; t < TileN; ++t)
			acc[t] = AccOp::fromI32(_mm512_load_si512(bias + (j0 + t) * 16));

		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, in + i * 4, sizeof(packed));
			__m512i in0 = _mm512_set1_epi32(packed);
			if constexpr (SignedInput && UsePrebiasedSigned)
				in0 = _mm512_xor_si512(in0, signFlip);
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const __m512i wt = _mm512_load_si512(wBase + (j0 + t) * 64);
				if constexpr (SignedInput && !UsePrebiasedSigned)
					AccOp::dot4_i8i8(acc[t], in0, wt);
				else
					AccOp::dot4_u7i8(acc[t], in0, wt);
			}
		}

		for (int t = 0; t < TileN; ++t)
			_mm512_store_si512(out + (j0 + t) * 16, AccOp::toI32(acc[t]));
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
	static_assert(OutSize % 16 == 0 && InSize % 4 == 0);
	constexpr int NumChunks = InSize / 4;
	constexpr int OutBatches = OutSize / 16;
	constexpr int MaxAccRegs = 16;
	constexpr int TileJ = (MaxAccRegs / BatchN) > 0 ? (MaxAccRegs / BatchN) : 1;
	[[maybe_unused]] const __m512i signFlip = _mm512_set1_epi8(static_cast<char>(0x80));

	auto runTile = [&](int j0, auto tileTag) {
		constexpr int TileN = decltype(tileTag)::value;
		AccOp::R acc[BatchN][TileN];
		for (int t = 0; t < TileN; ++t) {
			const AccOp::R b0 = AccOp::fromI32(_mm512_load_si512(bias + (j0 + t) * 16));
			for (int k = 0; k < BatchN; ++k)
				acc[k][t] = b0;
		}

		for (int i = 0; i < NumChunks; ++i) {
			__m512i inVec[BatchN];
			for (int k = 0; k < BatchN; ++k) {
				int32_t packed;
				std::memcpy(&packed, inputs[k] + i * 4, sizeof(packed));
				__m512i v = _mm512_set1_epi32(packed);
				if constexpr (SignedInput && UsePrebiasedSigned)
					v = _mm512_xor_si512(v, signFlip);
				inVec[k] = v;
			}
			const int8_t* wBase = weight + i * OutSize * 4;
			for (int t = 0; t < TileN; ++t) {
				const __m512i wj = _mm512_load_si512(wBase + (j0 + t) * 64);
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
				_mm512_store_si512(outputs[k] + (j0 + t) * 16, AccOp::toI32(acc[k][t]));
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

inline void linearI8Out4(int32_t out[4], const int8_t in[ValueDim], const int8_t weight[4 * ValueDim],
						 const int32_t bias[4]) {
	const __m512i inv = _mm512_load_si512(in);
	AccOp::R s0 = AccOp::fromI32(_mm512_setzero_si512());
	AccOp::R s1 = s0, s2 = s0, s3 = s0;
	AccOp::dot4_u7i8(s0, inv, _mm512_load_si512(weight + 0 * ValueDim));
	AccOp::dot4_u7i8(s1, inv, _mm512_load_si512(weight + 1 * ValueDim));
	AccOp::dot4_u7i8(s2, inv, _mm512_load_si512(weight + 2 * ValueDim));
	AccOp::dot4_u7i8(s3, inv, _mm512_load_si512(weight + 3 * ValueDim));

	auto fold256 = [](__m512i v) {
		return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
	};
	__m256i h01 = _mm256_hadd_epi32(fold256(AccOp::toI32(s0)), fold256(AccOp::toI32(s1)));
	__m256i h23 = _mm256_hadd_epi32(fold256(AccOp::toI32(s2)), fold256(AccOp::toI32(s3)));
	__m256i h = _mm256_hadd_epi32(h01, h23);
	__m128i res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
	res = _mm_add_epi32(res, _mm_load_si128(reinterpret_cast<const __m128i*>(bias)));
	_mm_store_si128(reinterpret_cast<__m128i*>(out), res);
}

// Fused AVX-512 StarBlock (64 -> 128/128 -> 64 -> 64): keeps up1 (8 ZMM) + up2 (8 ZMM)
// resident in 16 accumulators for a single pass over input, then runs down in 4 ZMMs.
void starBlockFused(int8_t out[ValueDim], const int8_t in[FeatureDim], const StarBlockWeight<ValueDim, FeatureDim>& w) {
	constexpr int NumChunks = FeatureDim / 4;
	AccOp::R u1[8], u2[8];
	for (int t = 0; t < 8; ++t) {
		u1[t] = AccOp::fromI32(_mm512_load_si512(w.value_corner_up1.bias + t * 16));
		u2[t] = AccOp::fromI32(_mm512_load_si512(w.value_corner_up2.bias + t * 16));
	}
	for (int i = 0; i < NumChunks; ++i) {
		int32_t packed;
		std::memcpy(&packed, in + i * 4, sizeof(packed));
		const __m512i in0 = _mm512_set1_epi32(packed);
		const int8_t* w1Base = w.value_corner_up1.weight + i * 128 * 4;
		const int8_t* w2Base = w.value_corner_up2.weight + i * 128 * 4;
		for (int t = 0; t < 8; ++t) {
			AccOp::dot4_u7i8(u1[t], in0, _mm512_load_si512(w1Base + t * 64));
			AccOp::dot4_u7i8(u2[t], in0, _mm512_load_si512(w2Base + t * 64));
		}
	}

	const __m512i up1Lo =
		pack4I32ToI8NoPerm(AccOp::toI32(u1[0]), AccOp::toI32(u1[1]), AccOp::toI32(u1[2]), AccOp::toI32(u1[3]), true);
	const __m512i up1Hi =
		pack4I32ToI8NoPerm(AccOp::toI32(u1[4]), AccOp::toI32(u1[5]), AccOp::toI32(u1[6]), AccOp::toI32(u1[7]), true);
	const __m512i up2Lo =
		pack4I32ToI8NoPerm(AccOp::toI32(u2[0]), AccOp::toI32(u2[1]), AccOp::toI32(u2[2]), AccOp::toI32(u2[3]), false);
	const __m512i up2Hi =
		pack4I32ToI8NoPerm(AccOp::toI32(u2[4]), AccOp::toI32(u2[5]), AccOp::toI32(u2[6]), AccOp::toI32(u2[7]), false);

	const __m512i d0 = _mm512_srai_epi16(_mm512_maddubs_epi16(up1Lo, up2Lo), 7);
	const __m512i d1 = _mm512_srai_epi16(_mm512_maddubs_epi16(up1Hi, up2Hi), 7);
	alignas(64) int8_t dotsum[ValueDim];
	_mm512_store_si512(dotsum, _mm512_packs_epi16(d0, d1));

	[[maybe_unused]] const __m512i signFlip = _mm512_set1_epi8(static_cast<char>(0x80));
	AccOp::R da0 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 0));
	AccOp::R da1 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 16));
	AccOp::R da2 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 32));
	AccOp::R da3 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 48));
	const int8_t* dw = w.value_corner_down.weight;
	for (int i = 0; i < ValueDim / 4; ++i) {
		int32_t packed;
		std::memcpy(&packed, dotsum + i * 4, sizeof(packed));
		__m512i in0 = _mm512_set1_epi32(packed);
		if constexpr (UsePrebiasedSigned) {
			in0 = _mm512_xor_si512(in0, signFlip);
			AccOp::dot4_u7i8(da0, in0, _mm512_load_si512(dw + 0));
			AccOp::dot4_u7i8(da1, in0, _mm512_load_si512(dw + 64));
			AccOp::dot4_u7i8(da2, in0, _mm512_load_si512(dw + 128));
			AccOp::dot4_u7i8(da3, in0, _mm512_load_si512(dw + 192));
		} else {
			AccOp::dot4_i8i8(da0, in0, _mm512_load_si512(dw + 0));
			AccOp::dot4_i8i8(da1, in0, _mm512_load_si512(dw + 64));
			AccOp::dot4_i8i8(da2, in0, _mm512_load_si512(dw + 128));
			AccOp::dot4_i8i8(da3, in0, _mm512_load_si512(dw + 192));
		}
		dw += ValueDim * 4;
	}
	_mm512_store_si512(
		out, pack4I32ToI8NoPerm(AccOp::toI32(da0), AccOp::toI32(da1), AccOp::toI32(da2), AccOp::toI32(da3), true));
}

template <int OutSize, int InSize>
void starBlock4(int8_t* out0, int8_t* out1, int8_t* out2, int8_t* out3, const int8_t* in0, const int8_t* in1,
				const int8_t* in2, const int8_t* in3, const StarBlockWeight<OutSize, InSize>& w) {
	alignas(64) int32_t upi32[4][OutSize * 2];
	alignas(64) int8_t up1[4][OutSize * 2];
	alignas(64) int8_t up2[4][OutSize * 2];
	int32_t* const upOut[4] = {upi32[0], upi32[1], upi32[2], upi32[3]};
	const int8_t* const inAll[4] = {in0, in1, in2, in3};

	linearI8Batch<4, OutSize * 2, InSize, false>(upOut, inAll, w.value_corner_up1.weight, w.value_corner_up1.bias);
	for (int k = 0; k < 4; ++k)
		creluI32ToI8NoPerm<OutSize * 2, 7, false>(up1[k], upi32[k]);

	linearI8Batch<4, OutSize * 2, InSize, false>(upOut, inAll, w.value_corner_up2.weight, w.value_corner_up2.bias);
	for (int k = 0; k < 4; ++k)
		creluI32ToI8NoPerm<OutSize * 2, 7, true>(up2[k], upi32[k]);

	alignas(64) int8_t dotsum[4][OutSize];
	for (int k = 0; k < 4; ++k)
		dot2U7I8NoPerm<OutSize>(dotsum[k], up1[k], up2[k]);

	alignas(64) int32_t downi32[4][OutSize];
	int32_t* const downOut[4] = {downi32[0], downi32[1], downi32[2], downi32[3]};
	const int8_t* const downIn[4] = {dotsum[0], dotsum[1], dotsum[2], dotsum[3]};
	linearI8Batch<4, OutSize, OutSize, true>(downOut, downIn, w.value_corner_down.weight, w.value_corner_down.bias);

	creluI32ToI8NoPerm<OutSize, 7, false>(out0, downi32[0]);
	creluI32ToI8NoPerm<OutSize, 7, false>(out1, downi32[1]);
	creluI32ToI8NoPerm<OutSize, 7, false>(out2, downi32[2]);
	creluI32ToI8NoPerm<OutSize, 7, false>(out3, downi32[3]);
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType& valueSum) {
	for (int off = 0; off < FeatureDim; off += 16) {
		__m512i acc = _mm512_load_si512(valueSum.group[0][0].data() + off);
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[0][1].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[0][2].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[1][0].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[1][1].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[1][2].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[2][0].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[2][1].data() + off));
		acc = _mm512_add_epi32(acc, _mm512_load_si512(valueSum.group[2][2].data() + off));
		_mm512_store_si512(global + off, acc);
	}
}

NNUE_FORCE_INLINE void scorePolicy4(float* dst, __m512i a0, __m512i a1, __m512i a2, __m512i a3, __m512 outW,
									__m128 outBias4) {
	const __m512i zero = _mm512_setzero_si512();
	auto to128 = [&](__m512i a) -> __m128 {
		const __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_max_epi32(a, zero)), outW);
		const __m256 f8 = _mm256_add_ps(_mm512_castps512_ps256(f), _mm512_extractf32x8_ps(f, 1));
		return _mm_add_ps(_mm256_castps256_ps128(f8), _mm256_extractf128_ps(f8, 1));
	};
	__m128 r0 = to128(a0);
	__m128 r1 = to128(a1);
	__m128 r2 = to128(a2);
	__m128 r3 = to128(a3);
	_MM_TRANSPOSE4_PS(r0, r1, r2, r3);
	const __m128 s = _mm_add_ps(_mm_add_ps(r0, r2), _mm_add_ps(r1, r3));
	_mm_storeu_ps(dst, _mm_add_ps(s, outBias4));
}

NNUE_FORCE_INLINE void accumulateConvAndValue(const __m512i convWReg[9], int cx, int cy, __m512i oldFeats[2],
											  __m512i newFeats[2], std::array<int16_t, FeatDWConvDim>* deltaConv,
											  ValueSumType& valueSumNew) {
	const __m512i oldScaled = _mm512_slli_epi16(oldFeats[0], 2);
	const __m512i newScaled = _mm512_slli_epi16(newFeats[0], 2);
	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int wIdx = 8 - dy * 3 - dx;
			int16_t* convPtr = deltaConv[rowOff + dx].data();
			const __m512i delta = _mm512_sub_epi16(_mm512_mulhi_epi16(convWReg[wIdx], newScaled),
												   _mm512_mulhi_epi16(convWReg[wIdx], oldScaled));
			_mm512_store_si512(convPtr, _mm512_add_epi16(_mm512_load_si512(convPtr), delta));
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	const __m512i diff = _mm512_sub_epi16(newFeats[1], oldFeats[1]);
	const __m512i d0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(diff));
	const __m512i d1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(diff, 1));
	_mm512_store_si512(vGroup + 32, _mm512_add_epi32(_mm512_load_si512(vGroup + 32), d0));
	_mm512_store_si512(vGroup + 48, _mm512_add_epi32(_mm512_load_si512(vGroup + 48), d1));
}

} // namespace

const char* isaName() {
#if defined(USE_VNNI)
	return "AVX512VNNI F/BW/DQ/VL native";
#else
	return "AVX512 F/BW/DQ native (VNNI off)";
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
	}
}

void accumInit(const Weight& w, const std::array<uint32_t, 4>* indexTable, std::array<int16_t, FeatureDim>* mapSum,
			   std::array<int16_t, FeatDWConvDim>* mapConv, ValueSumType& valueSum0) {
	const __m512i zero = _mm512_setzero_si512();
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	__m512i convWReg[9];
	for (int k = 0; k < 9; ++k)
		convWReg[k] = _mm512_load_si512(w.feature_dwconv_weight[k]);

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			__m512i sumLo = zero, sumHi = zero;
			for (int dir = 0; dir < 4; ++dir) {
				const int m = dir / 2;
				const int cb = w.mapping_index[m][indexTable[innerIdx][dir]];
				sumLo = _mm512_add_epi16(sumLo, _mm512_load_si512(w.codebook[m][cb] + 0));
				sumHi = _mm512_add_epi16(sumHi, _mm512_load_si512(w.codebook[m][cb] + 32));
			}
			_mm512_store_si512(ms + 0, sumLo);
			_mm512_store_si512(ms + 32, sumHi);

			const __m512i convIn = _mm512_slli_epi16(_mm512_max_epi16(sumLo, zero), 2);
			for (int dy = 0; dy <= 2; ++dy) {
				for (int dx = 0; dx <= 2; ++dx) {
					const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
					int16_t* dst = mapConv[outerIdx].data();
					_mm512_store_si512(dst, _mm512_add_epi16(_mm512_load_si512(dst),
															 _mm512_mulhi_epi16(convWReg[8 - dy * 3 - dx], convIn)));
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const __m512i featHi = _mm512_max_epi16(sumHi, zero);
			_mm512_store_si512(vGroup + 32, _mm512_add_epi32(_mm512_load_si512(vGroup + 32),
															 _mm512_cvtepi16_epi32(_mm512_castsi512_si256(featHi))));
			_mm512_store_si512(vGroup + 48,
							   _mm512_add_epi32(_mm512_load_si512(vGroup + 48),
												_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(featHi, 1))));
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const __m512i feat = _mm512_max_epi16(_mm512_load_si512(mapConv[outerIdx].data()), zero);
			_mm512_store_si512(vGroup + 0, _mm512_add_epi32(_mm512_load_si512(vGroup + 0),
															_mm512_cvtepi16_epi32(_mm512_castsi512_si256(feat))));
			_mm512_store_si512(vGroup + 16,
							   _mm512_add_epi32(_mm512_load_si512(vGroup + 16),
												_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(feat, 1))));
		}
	}
}

void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerOldCb[4], const uint16_t centerNewCb[4], const OnePointChange* changes,
					   int changeCount, std::array<int16_t, FeatureDim>* mapSum,
					   std::array<int16_t, FeatDWConvDim>* deltaConv, const ValueSumType& valueSumOld,
					   ValueSumType& valueSumNew) {
	const __m512i zero = _mm512_setzero_si512();
	for (int gi = 0; gi < ValueGroupGrid; ++gi)
		for (int gj = 0; gj < ValueGroupGrid; ++gj)
			for (int off = 0; off < FeatureDim; off += 16)
				_mm512_store_si512(valueSumNew.group[gi][gj].data() + off,
								   _mm512_load_si512(valueSumOld.group[gi][gj].data() + off));

	// Hoist all 9 depthwise conv weights into ZMM registers once per move.
	__m512i convWReg[9];
	for (int k = 0; k < 9; ++k)
		convWReg[k] = _mm512_load_si512(w.feature_dwconv_weight[k]);

	{
		__m512i oldFeats[2], newFeats[2];
		for (int b = 0; b < 2; ++b) {
			const int off = b * 32;
			oldFeats[b] = _mm512_load_si512(mapSum[centerOldIdx].data() + off);
			__m512i cur = oldFeats[b];
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldCb[dir] != centerNewCb[dir]) {
					const int m = dir / 2;
					const __m512i oldM = _mm512_load_si512(w.codebook[m][centerOldCb[dir]] + off);
					const __m512i newM = _mm512_load_si512(w.codebook[m][centerNewCb[dir]] + off);
					cur = _mm512_add_epi16(_mm512_sub_epi16(cur, oldM), newM);
				}
			}
			_mm512_store_si512(mapSum[centerNewIdx].data() + off, cur);
			oldFeats[b] = _mm512_max_epi16(oldFeats[b], zero);
			newFeats[b] = _mm512_max_epi16(cur, zero);
		}
		accumulateConvAndValue(convWReg, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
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
		__m512i oldFeats[2], newFeats[2];
		for (int b = 0; b < 2; ++b) {
			const int off = b * 32;
			const __m512i oldM = _mm512_load_si512(w.codebook[c.mappingIdx][c.oldCodebookIdx] + off);
			const __m512i newM = _mm512_load_si512(w.codebook[c.mappingIdx][c.newCodebookIdx] + off);
			oldFeats[b] = _mm512_load_si512(mapSum[c.oldMapIdx].data() + off);
			newFeats[b] = _mm512_add_epi16(_mm512_sub_epi16(oldFeats[b], oldM), newM);
			_mm512_store_si512(mapSum[c.newMapIdx].data() + off, newFeats[b]);
			oldFeats[b] = _mm512_max_epi16(oldFeats[b], zero);
			newFeats[b] = _mm512_max_epi16(newFeats[b], zero);
		}
		accumulateConvAndValue(convWReg, c.x, c.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
	const auto& gMasks = TouchedGroupMasks[centerInnerIdx];
	const __m512i zero = _mm512_setzero_si512();

	for (int g = 0; g < NumValueGroups; ++g) {
		uint32_t mask = gMasks[g];
		if (!mask)
			continue;

		int32_t* vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
		__m512i acc0 = _mm512_load_si512(vGroup + 0);
		__m512i acc1 = _mm512_load_si512(vGroup + 16);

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

			const __m512i oldF0 = _mm512_load_si512(mapConv[old0].data());
			const __m512i oldF1 = _mm512_load_si512(mapConv[old1].data());
			const __m512i delF0 = _mm512_load_si512(deltaConv[o0].data());
			const __m512i delF1 = _mm512_load_si512(deltaConv[o1].data());
			_mm512_store_si512(deltaConv[o0].data(), zero);
			_mm512_store_si512(deltaConv[o1].data(), zero);
			const __m512i newF0 = _mm512_add_epi16(oldF0, delF0);
			const __m512i newF1 = _mm512_add_epi16(oldF1, delF1);
			_mm512_store_si512(mapConv[newMapConvIdx].data(), newF0);
			_mm512_store_si512(mapConv[newMapConvIdx + 1].data(), newF1);
			const __m512i df0 = _mm512_sub_epi16(_mm512_max_epi16(newF0, zero), _mm512_max_epi16(oldF0, zero));
			const __m512i df1 = _mm512_sub_epi16(_mm512_max_epi16(newF1, zero), _mm512_max_epi16(oldF1, zero));
			acc0 = _mm512_add_epi32(acc0, _mm512_add_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(df0)),
														   _mm512_cvtepi16_epi32(_mm512_castsi512_si256(df1))));
			acc1 = _mm512_add_epi32(acc1, _mm512_add_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(df0, 1)),
														   _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(df1, 1))));
			newMapConvIdx += 2;
		}
		if (mask) {
			const int bit = std::countr_zero(mask);
			const int outerIdx = baseOuter + GroupBitToOuterOff[bit];
			const int oldMapConvIdx = prevOuterTbl[outerIdx];
			curOuterTbl[outerIdx] = static_cast<uint16_t>(newMapConvIdx);

			const __m512i oldF = _mm512_load_si512(mapConv[oldMapConvIdx].data());
			const __m512i delF = _mm512_load_si512(deltaConv[outerIdx].data());
			_mm512_store_si512(deltaConv[outerIdx].data(), zero);
			const __m512i newF = _mm512_add_epi16(oldF, delF);
			_mm512_store_si512(mapConv[newMapConvIdx].data(), newF);
			const __m512i df = _mm512_sub_epi16(_mm512_max_epi16(newF, zero), _mm512_max_epi16(oldF, zero));
			acc0 = _mm512_add_epi32(acc0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(df)));
			acc1 = _mm512_add_epi32(acc1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(df, 1)));
			++newMapConvIdx;
		}

		_mm512_store_si512(vGroup + 0, acc0);
		_mm512_store_si512(vGroup + 16, acc1);
	}
	return newMapConvIdx;
}

std::tuple<float, float, float> evalValueHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket) {
	alignas(64) int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	alignas(64) int8_t layer0[FeatureDim + ValueDim * 4];
	creluI32ToI8NoPerm<FeatureDim, 8, true>(layer0, globalSum);

	alignas(64) int8_t group0[ValueGroupGrid][ValueGroupGrid][FeatureDim];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8NoPerm<FeatureDim, 5, true>(group0[i][j], valueSum.group[i][j].data());

	alignas(64) int8_t group1[ValueGroupGrid][ValueGroupGrid][ValueDim];
	starBlock4<ValueDim, FeatureDim>(group1[0][0], group1[0][2], group1[2][0], group1[2][2], group0[0][0], group0[0][2],
									 group0[2][0], group0[2][2], bucket.value_corner);
	starBlock4<ValueDim, FeatureDim>(group1[0][1], group1[1][0], group1[1][2], group1[2][1], group0[0][1], group0[1][0],
									 group0[1][2], group0[2][1], bucket.value_edge);
	starBlockFused(group1[1][1], group0[1][1], bucket.value_center);

	alignas(64) int8_t group2[2][2][ValueDim];
	{
		const __m512i v00 = _mm512_load_si512(group1[0][0]);
		const __m512i v01 = _mm512_load_si512(group1[0][1]);
		const __m512i v02 = _mm512_load_si512(group1[0][2]);
		const __m512i v10 = _mm512_load_si512(group1[1][0]);
		const __m512i v11 = _mm512_load_si512(group1[1][1]);
		const __m512i v12 = _mm512_load_si512(group1[1][2]);
		const __m512i v20 = _mm512_load_si512(group1[2][0]);
		const __m512i v21 = _mm512_load_si512(group1[2][1]);
		const __m512i v22 = _mm512_load_si512(group1[2][2]);

		const __m512i a01 = _mm512_avg_epu8(v00, v01);
		const __m512i a11 = _mm512_avg_epu8(v10, v11);
		const __m512i b01 = _mm512_avg_epu8(v01, v02);
		const __m512i b11 = _mm512_avg_epu8(v11, v12);
		_mm512_store_si512(group2[0][0], _mm512_avg_epu8(a01, a11));
		_mm512_store_si512(group2[0][1], _mm512_avg_epu8(b01, b11));
		_mm512_store_si512(group2[1][0], _mm512_avg_epu8(a11, _mm512_avg_epu8(v20, v21)));
		_mm512_store_si512(group2[1][1], _mm512_avg_epu8(b11, _mm512_avg_epu8(v21, v22)));
	}

	starBlock4<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim, layer0 + FeatureDim + 1 * ValueDim,
								   layer0 + FeatureDim + 2 * ValueDim, layer0 + FeatureDim + 3 * ValueDim, group2[0][0],
								   group2[0][1], group2[1][0], group2[1][1], bucket.value_quad);

	alignas(64) int32_t layer1i32[ValueDim];
	alignas(64) int8_t layer1[ValueDim];
	linearI8<ValueDim, FeatureDim + ValueDim * 4, false>(layer1i32, layer0, bucket.value_l1.weight,
														 bucket.value_l1.bias);
	creluI32ToI8NoPerm<ValueDim, 7, false>(layer1, layer1i32);

	alignas(64) int32_t layer2i32[ValueDim];
	alignas(64) int8_t layer2[ValueDim];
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
	alignas(64) int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	alignas(64) int8_t layer0[FeatureDim];
	creluI32ToI8NoPerm<FeatureDim, 8, true>(layer0, globalSum);

	alignas(64) int32_t layer1i32[PolicyDim * 2];
	alignas(64) int8_t layer1[PolicyDim * 2];
	linearI8<PolicyDim * 2, FeatureDim, false>(layer1i32, layer0, bucket.policy_pwconv_layer_l1.weight,
											   bucket.policy_pwconv_layer_l1.bias);
	creluI32ToI8NoPerm<PolicyDim * 2, 7, false>(layer1, layer1i32);

	constexpr int OutSize = PolicyPWConvDim * PolicyDim + PolicyPWConvDim; // 528 = 33 * 16
	constexpr int NumChunks = (PolicyDim * 2) / 4;						   // 16
	const int8_t* l2W = bucket.policy_pwconv_layer_l2.weight;
	const int32_t* l2B = bucket.policy_pwconv_layer_l2.bias;

	// Compute the 33 int32 output batches in 2 balanced tiles (16 + 17) and pack directly
	// into 16 register-resident int16 weight ZMMs + bias ZMM.
	__m512i w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
	{
		AccOp::R acc[16];
		for (int t = 0; t < 16; ++t)
			acc[t] = AccOp::fromI32(_mm512_load_si512(l2B + t * 16));
		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, layer1 + i * 4, sizeof(packed));
			const __m512i in0 = _mm512_set1_epi32(packed);
			const int8_t* wBase = l2W + i * OutSize * 4;
			for (int t = 0; t < 16; ++t)
				AccOp::dot4_u7i8(acc[t], in0, _mm512_load_si512(wBase + t * 64));
		}
		w0 = _mm512_packs_epi32(AccOp::toI32(acc[0]), AccOp::toI32(acc[1]));
		w1 = _mm512_packs_epi32(AccOp::toI32(acc[2]), AccOp::toI32(acc[3]));
		w2 = _mm512_packs_epi32(AccOp::toI32(acc[4]), AccOp::toI32(acc[5]));
		w3 = _mm512_packs_epi32(AccOp::toI32(acc[6]), AccOp::toI32(acc[7]));
		w4 = _mm512_packs_epi32(AccOp::toI32(acc[8]), AccOp::toI32(acc[9]));
		w5 = _mm512_packs_epi32(AccOp::toI32(acc[10]), AccOp::toI32(acc[11]));
		w6 = _mm512_packs_epi32(AccOp::toI32(acc[12]), AccOp::toI32(acc[13]));
		w7 = _mm512_packs_epi32(AccOp::toI32(acc[14]), AccOp::toI32(acc[15]));
	}

	__m512i pwBias;
	{
		AccOp::R acc[17];
		for (int t = 0; t < 17; ++t)
			acc[t] = AccOp::fromI32(_mm512_load_si512(l2B + (16 + t) * 16));
		for (int i = 0; i < NumChunks; ++i) {
			int32_t packed;
			std::memcpy(&packed, layer1 + i * 4, sizeof(packed));
			const __m512i in0 = _mm512_set1_epi32(packed);
			const int8_t* wBase = l2W + i * OutSize * 4 + 16 * 64;
			for (int t = 0; t < 17; ++t)
				AccOp::dot4_u7i8(acc[t], in0, _mm512_load_si512(wBase + t * 64));
		}
		w8 = _mm512_packs_epi32(AccOp::toI32(acc[0]), AccOp::toI32(acc[1]));
		w9 = _mm512_packs_epi32(AccOp::toI32(acc[2]), AccOp::toI32(acc[3]));
		w10 = _mm512_packs_epi32(AccOp::toI32(acc[4]), AccOp::toI32(acc[5]));
		w11 = _mm512_packs_epi32(AccOp::toI32(acc[6]), AccOp::toI32(acc[7]));
		w12 = _mm512_packs_epi32(AccOp::toI32(acc[8]), AccOp::toI32(acc[9]));
		w13 = _mm512_packs_epi32(AccOp::toI32(acc[10]), AccOp::toI32(acc[11]));
		w14 = _mm512_packs_epi32(AccOp::toI32(acc[12]), AccOp::toI32(acc[13]));
		w15 = _mm512_packs_epi32(AccOp::toI32(acc[14]), AccOp::toI32(acc[15]));
		pwBias = _mm512_slli_epi32(AccOp::toI32(acc[16]), 7);
	}

	const __m512 outW = _mm512_loadu_ps(bucket.policy_output_weight);
	const __m128 outBias4 = _mm_set1_ps(bucket.policy_output_bias);
	const __m512i zero = _mm512_setzero_si512();
	const AccOp::R biasAcc = AccOp::fromI32(pwBias);

	for (int i = 0; i < count; i += 4) {
		const int rem = std::min(4, count - i);
		const int16_t* p0 = mapConv[curOuterTbl[InnerToOuter[candidates[i + 0]]]].data();
		const int16_t* p1 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 1 ? 1 : 0)]]]].data();
		const int16_t* p2 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 2 ? 2 : 0)]]]].data();
		const int16_t* p3 = mapConv[curOuterTbl[InnerToOuter[candidates[i + (rem > 3 ? 3 : 0)]]]].data();

		AccOp::R a0 = biasAcc, a1 = biasAcc, a2 = biasAcc, a3 = biasAcc;
		auto step = [&](int c, __m512i wc) {
			int32_t v0, v1, v2, v3;
			std::memcpy(&v0, p0 + c * 2, 4);
			std::memcpy(&v1, p1 + c * 2, 4);
			std::memcpy(&v2, p2 + c * 2, 4);
			std::memcpy(&v3, p3 + c * 2, 4);
			AccOp::dot2_i16(a0, _mm512_max_epi16(_mm512_set1_epi32(v0), zero), wc);
			AccOp::dot2_i16(a1, _mm512_max_epi16(_mm512_set1_epi32(v1), zero), wc);
			AccOp::dot2_i16(a2, _mm512_max_epi16(_mm512_set1_epi32(v2), zero), wc);
			AccOp::dot2_i16(a3, _mm512_max_epi16(_mm512_set1_epi32(v3), zero), wc);
		};
		step(0, w0);
		step(1, w1);
		step(2, w2);
		step(3, w3);
		step(4, w4);
		step(5, w5);
		step(6, w6);
		step(7, w7);
		step(8, w8);
		step(9, w9);
		step(10, w10);
		step(11, w11);
		step(12, w12);
		step(13, w13);
		step(14, w14);
		step(15, w15);

		if (rem == 4) {
			scorePolicy4(scores + i, AccOp::toI32(a0), AccOp::toI32(a1), AccOp::toI32(a2), AccOp::toI32(a3), outW,
						 outBias4);
		} else {
			alignas(16) float tmp[4];
			scorePolicy4(tmp, AccOp::toI32(a0), AccOp::toI32(a1), AccOp::toI32(a2), AccOp::toI32(a3), outW, outBias4);
			for (int k = 0; k < rem; ++k)
				scores[i + k] = tmp[k];
		}
	}
}

#undef NNUE_FORCE_INLINE

} // namespace Momoku::NNUE::backend
