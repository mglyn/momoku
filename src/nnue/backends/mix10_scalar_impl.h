// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Pure C++20 0-ULP reference implementation of Mix10 NNUE operators (zero SIMD intrinsics).
// Used by backend_scalar.cpp (as the golden oracle and SCALAR backend) and as a portable
// fallback for non-x86 backends until native kernels are added.

#pragma once

#include "../backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace Momoku::NNUE::backend::mix10_scalar_detail {

constexpr int16_t wrapAdd16(int16_t a, int16_t b) noexcept {
	return static_cast<int16_t>(static_cast<uint16_t>(a) + static_cast<uint16_t>(b));
}

constexpr int16_t wrapSub16(int16_t a, int16_t b) noexcept {
	return static_cast<int16_t>(static_cast<uint16_t>(a) - static_cast<uint16_t>(b));
}

template <int Shift> constexpr int16_t wrapSlli16(int16_t a) noexcept {
	return static_cast<int16_t>(static_cast<uint16_t>(a) << Shift);
}

constexpr int16_t mulhi16(int16_t a, int16_t b) noexcept {
	return static_cast<int16_t>((static_cast<int32_t>(a) * static_cast<int32_t>(b)) >> 16);
}

constexpr int16_t clamp16(int32_t v) noexcept {
	return static_cast<int16_t>(std::clamp<int32_t>(v, -32768, 32767));
}

constexpr int8_t clamp8(int16_t v) noexcept {
	return static_cast<int8_t>(std::clamp<int16_t>(v, -128, 127));
}

constexpr int8_t avgU8(int8_t a, int8_t b) noexcept {
	return static_cast<int8_t>(
		(static_cast<uint32_t>(static_cast<uint8_t>(a)) + static_cast<uint32_t>(static_cast<uint8_t>(b)) + 1u) >> 1);
}

template <int Size, int Shift, bool NoReLU>
inline void creluI32ToI8(int8_t out[Size], const int32_t in[Size]) noexcept {
	for (int i = 0; i < Size; ++i) {
		int16_t s16 = clamp16(in[i]);
		if constexpr (Shift > 0)
			s16 = static_cast<int16_t>(s16 >> Shift);
		int8_t s8 = clamp8(s16);
		if constexpr (!NoReLU)
			s8 = s8 > 0 ? s8 : int8_t(0);
		out[i] = s8;
	}
}

template <int Size, int Shift, bool NoReLU>
inline void creluI32ToI16(int16_t out[Size], const int32_t in[Size]) noexcept {
	for (int i = 0; i < Size; ++i) {
		int32_t v = in[i];
		if constexpr (Shift > 0)
			v >>= Shift;
		int16_t s16 = clamp16(v);
		if constexpr (!NoReLU)
			s16 = s16 > 0 ? s16 : int16_t(0);
		out[i] = s16;
	}
}

template <int OutSize, int InSize, bool SignedInput>
inline void linearI8(int32_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
					 const int32_t bias[OutSize]) noexcept {
	for (int o = 0; o < OutSize; ++o) {
		uint32_t acc = static_cast<uint32_t>(bias[o]);
		const int8_t* row = weight + o * InSize;
		for (int k = 0; k < InSize; ++k) {
			const int32_t a =
				SignedInput ? static_cast<int32_t>(in[k]) : static_cast<int32_t>(static_cast<uint8_t>(in[k]));
			acc += static_cast<uint32_t>(a * static_cast<int32_t>(row[k]));
		}
		out[o] = static_cast<int32_t>(acc);
	}
}

template <int OutSize>
inline void dot2U7I8(int8_t out[OutSize], const int8_t u7[OutSize * 2], const int8_t i8[OutSize * 2]) noexcept {
	for (int i = 0; i < OutSize; ++i) {
		const int32_t p0 = static_cast<int32_t>(static_cast<uint8_t>(u7[2 * i])) * static_cast<int32_t>(i8[2 * i]);
		const int32_t p1 =
			static_cast<int32_t>(static_cast<uint8_t>(u7[2 * i + 1])) * static_cast<int32_t>(i8[2 * i + 1]);
		const int16_t s16 = static_cast<int16_t>(clamp16(p0 + p1) >> 7);
		out[i] = clamp8(s16);
	}
}

template <int OutSize, int InSize>
inline void starBlockScalar(int8_t out[OutSize], const int8_t in[InSize],
							const StarBlockWeight<OutSize, InSize>& w) noexcept {
	int32_t upi32[OutSize * 2];
	int8_t up1[OutSize * 2];
	int8_t up2[OutSize * 2];

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up1.weight, w.value_corner_up1.bias);
	creluI32ToI8<OutSize * 2, 7, false>(up1, upi32);

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up2.weight, w.value_corner_up2.bias);
	creluI32ToI8<OutSize * 2, 7, true>(up2, upi32);

	int8_t dotsum[OutSize];
	dot2U7I8<OutSize>(dotsum, up1, up2);

	int32_t downi32[OutSize];
	linearI8<OutSize, OutSize, true>(downi32, dotsum, w.value_corner_down.weight, w.value_corner_down.bias);
	creluI32ToI8<OutSize, 7, false>(out, downi32);
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType& valueSum) noexcept {
	for (int c = 0; c < FeatureDim; ++c) {
		uint32_t sum = 0;
		for (int gi = 0; gi < ValueGroupGrid; ++gi)
			for (int gj = 0; gj < ValueGroupGrid; ++gj)
				sum += static_cast<uint32_t>(valueSum.group[gi][gj][c]);
		global[c] = static_cast<int32_t>(sum);
	}
}

inline float scorePolicy16(const int32_t acc[Mix10PolicyLOutDim], const float outW[Mix10PolicyLOutDim],
						   float outBias) noexcept {
	float p[Mix10PolicyLOutDim];
	for (int i = 0; i < Mix10PolicyLOutDim; ++i)
		p[i] = static_cast<float>(acc[i] > 0 ? acc[i] : 0) * outW[i];
	float s8[8];
	for (int i = 0; i < 8; ++i)
		s8[i] = p[i] + p[i + 8];
	float s4[4];
	for (int i = 0; i < 4; ++i)
		s4[i] = s8[i] + s8[i + 4];
	return ((s4[0] + s4[2]) + (s4[1] + s4[3])) + outBias;
}

inline void accumulateConvAndValue(const Mix10TrunkView& w, int cx, int cy, const int16_t oldFeats[FeatureDim],
								   const int16_t newFeats[FeatureDim], std::array<int16_t, FeatDWConvDim>* deltaConv,
								   ValueSumType& valueSumNew) noexcept {
	int16_t oldScaled[FeatDWConvDim];
	int16_t newScaled[FeatDWConvDim];
	for (int c = 0; c < FeatDWConvDim; ++c) {
		oldScaled[c] = wrapSlli16<2>(oldFeats[c]);
		newScaled[c] = wrapSlli16<2>(newFeats[c]);
	}

	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convW = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* dst = deltaConv[rowOff + dx].data();
			for (int c = 0; c < FeatDWConvDim; ++c) {
				const int16_t d = wrapSub16(mulhi16(convW[c], newScaled[c]), mulhi16(convW[c], oldScaled[c]));
				dst[c] = wrapAdd16(dst[c], d);
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int c = FeatDWConvDim; c < FeatureDim; ++c) {
		const int16_t diff = wrapSub16(newFeats[c], oldFeats[c]);
		vGroup[c] = static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(diff)));
	}
}

inline void preprocessWeights(Mix10Weight&) noexcept {}
inline void starPreprocessWeights(Mix10StarWeight&) noexcept {}

inline void accumInit(const Mix10TrunkView& w, const std::array<uint32_t, 4>* indexTable,
					  std::array<int16_t, FeatureDim>* mapSum, std::array<int16_t, FeatDWConvDim>* mapConv,
					  ValueSumType& valueSum0) {
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, FeatDWConvDim * sizeof(int16_t));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			std::memset(ms, 0, FeatureDim * sizeof(int16_t));
			for (int dir = 0; dir < 4; ++dir) {
				const int16_t* src = w.mapping[dir / 2][indexTable[innerIdx][dir]];
				for (int c = 0; c < FeatureDim; ++c)
					ms[c] = wrapAdd16(ms[c], src[c]);
			}

			int16_t convIn[FeatDWConvDim];
			for (int c = 0; c < FeatDWConvDim; ++c)
				convIn[c] = wrapSlli16<2>(ms[c] > 0 ? ms[c] : int16_t(0));
			for (int dy = 0; dy <= 2; ++dy) {
				for (int dx = 0; dx <= 2; ++dx) {
					const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
					const int16_t* convW = w.feature_dwconv_weight[8 - dy * 3 - dx];
					int16_t* dst = mapConv[outerIdx].data();
					for (int c = 0; c < FeatDWConvDim; ++c)
						dst[c] = wrapAdd16(dst[c], mulhi16(convW[c], convIn[c]));
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int c = FeatDWConvDim; c < FeatureDim; ++c) {
				const int16_t r = ms[c] > 0 ? ms[c] : int16_t(0);
				vGroup[c] = static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(r)));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const int16_t* mc = mapConv[outerIdx].data();
			for (int c = 0; c < FeatDWConvDim; ++c) {
				const int16_t r = mc[c] > 0 ? mc[c] : int16_t(0);
				vGroup[c] = static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(r)));
			}
		}
	}
}

inline void accumApplyChanges(const Mix10TrunkView& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
							  const uint32_t centerNewShapes[4], const Mix10OnePointChange* changes, int changeCount,
							  std::array<int16_t, FeatureDim>* mapSum, std::array<int16_t, FeatDWConvDim>* deltaConv,
							  const ValueSumType& valueSumOld, ValueSumType& valueSumNew) {
	valueSumNew = valueSumOld;

	{
		int16_t oldFeats[FeatureDim];
		int16_t newFeats[FeatureDim];
		const int16_t* oldSrc = mapSum[centerOldIdx].data();
		int16_t* newDst = mapSum[centerNewIdx].data();
		const int16_t* m0 = w.mapping[0][centerNewShapes[0]];
		const int16_t* m1 = w.mapping[0][centerNewShapes[1]];
		const int16_t* m2 = w.mapping[1][centerNewShapes[2]];
		const int16_t* m3 = w.mapping[1][centerNewShapes[3]];
		for (int c = 0; c < FeatureDim; ++c) {
			const int16_t cur = wrapAdd16(wrapAdd16(m0[c], m1[c]), wrapAdd16(m2[c], m3[c]));
			newDst[c] = cur;
			oldFeats[c] = oldSrc[c] > 0 ? oldSrc[c] : int16_t(0);
			newFeats[c] = cur > 0 ? cur : int16_t(0);
		}
		accumulateConvAndValue(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	for (int i = 0; i < changeCount; ++i) {
		const Mix10OnePointChange& ch = changes[i];
		int16_t oldFeats[FeatureDim];
		int16_t newFeats[FeatureDim];
		const int16_t* oldM = w.mapping[ch.mappingIdx][ch.oldShape];
		const int16_t* newM = w.mapping[ch.mappingIdx][ch.newShape];
		const int16_t* oldSrc = mapSum[ch.oldMapIdx].data();
		int16_t* newDst = mapSum[ch.newMapIdx].data();
		for (int c = 0; c < FeatureDim; ++c) {
			const int16_t oldV = oldSrc[c];
			const int16_t newV = wrapAdd16(wrapSub16(oldV, oldM[c]), newM[c]);
			newDst[c] = newV;
			oldFeats[c] = oldV > 0 ? oldV : int16_t(0);
			newFeats[c] = newV > 0 ? newV : int16_t(0);
		}
		accumulateConvAndValue(w, ch.x, ch.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

inline void evalLargeHead(const ValueSumType& valueSum, const Mix10Weight::HeadBucket& bucket,
						  int8_t outLargeFeature[ValueDim], int32_t outValueL3[4]) {
	int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	int8_t smallIn[FeatureDim];
	creluI32ToI8<FeatureDim, 8, true>(smallIn, globalSum);

	int32_t tmp64[ValueDim];
	int8_t smallL1[ValueDim];
	linearI8<ValueDim, FeatureDim, false>(tmp64, smallIn, bucket.value_small_l1.weight, bucket.value_small_l1.bias);
	creluI32ToI8<ValueDim, 7, false>(smallL1, tmp64);

	int8_t smallFeat[ValueDim];
	linearI8<ValueDim, ValueDim, false>(tmp64, smallL1, bucket.value_small_l2.weight, bucket.value_small_l2.bias);
	creluI32ToI8<ValueDim, 7, false>(smallFeat, tmp64);

	int32_t gateI32[FeatureDim * 2];
	int8_t gate[FeatureDim * 2];
	linearI8<FeatureDim * 2, ValueDim, false>(gateI32, smallFeat, bucket.value_gate.weight, bucket.value_gate.bias);
	creluI32ToI8<FeatureDim * 2, 7, true>(gate, gateI32);

	int8_t group0In[ValueGroupGrid][ValueGroupGrid][FeatureDim];
	int8_t group0[ValueGroupGrid][ValueGroupGrid][FeatureDim];
	for (int i = 0; i < ValueGroupGrid; ++i) {
		for (int j = 0; j < ValueGroupGrid; ++j) {
			creluI32ToI8<FeatureDim, 5, true>(group0In[i][j], valueSum.group[i][j].data());
			dot2U7I8<FeatureDim / 2>(group0[i][j], group0In[i][j], gate);
			dot2U7I8<FeatureDim / 2>(group0[i][j] + FeatureDim / 2, group0In[i][j], gate + FeatureDim);
		}
	}

	auto runSignedGroup = [&](int8_t out[ValueDim], const int8_t in[FeatureDim],
							  const FCWeight<ValueDim, FeatureDim>& fc) {
		int32_t acc[ValueDim];
		linearI8<ValueDim, FeatureDim, true>(acc, in, fc.weight, fc.bias);
		creluI32ToI8<ValueDim, 7, false>(out, acc);
	};

	int8_t group1[ValueGroupGrid][ValueGroupGrid][ValueDim];
	runSignedGroup(group1[0][0], group0[0][0], bucket.value_corner);
	runSignedGroup(group1[0][2], group0[0][2], bucket.value_corner);
	runSignedGroup(group1[2][0], group0[2][0], bucket.value_corner);
	runSignedGroup(group1[2][2], group0[2][2], bucket.value_corner);
	runSignedGroup(group1[0][1], group0[0][1], bucket.value_edge);
	runSignedGroup(group1[1][0], group0[1][0], bucket.value_edge);
	runSignedGroup(group1[1][2], group0[1][2], bucket.value_edge);
	runSignedGroup(group1[2][1], group0[2][1], bucket.value_edge);
	runSignedGroup(group1[1][1], group0[1][1], bucket.value_center);

	int8_t group2[2][2][ValueDim];
	for (int c = 0; c < ValueDim; ++c) {
		group2[0][0][c] = avgU8(avgU8(group1[0][0][c], group1[0][1][c]), avgU8(group1[1][0][c], group1[1][1][c]));
		group2[0][1][c] = avgU8(avgU8(group1[0][1][c], group1[0][2][c]), avgU8(group1[1][1][c], group1[1][2][c]));
		group2[1][0][c] = avgU8(avgU8(group1[1][0][c], group1[1][1][c]), avgU8(group1[2][0][c], group1[2][1][c]));
		group2[1][1][c] = avgU8(avgU8(group1[1][1][c], group1[1][2][c]), avgU8(group1[2][1][c], group1[2][2][c]));
	}

	int8_t layer0[ValueDim * 5];
	std::memcpy(layer0, smallFeat, ValueDim);
	auto runQuad = [&](int8_t out[ValueDim], const int8_t in[ValueDim]) {
		int32_t acc[ValueDim];
		linearI8<ValueDim, ValueDim, false>(acc, in, bucket.value_quad.weight, bucket.value_quad.bias);
		creluI32ToI8<ValueDim, 7, false>(out, acc);
	};
	runQuad(layer0 + 1 * ValueDim, group2[0][0]);
	runQuad(layer0 + 2 * ValueDim, group2[0][1]);
	runQuad(layer0 + 3 * ValueDim, group2[1][0]);
	runQuad(layer0 + 4 * ValueDim, group2[1][1]);

	int8_t layer1[ValueDim];
	linearI8<ValueDim, ValueDim * 5, false>(tmp64, layer0, bucket.value_l1.weight, bucket.value_l1.bias);
	creluI32ToI8<ValueDim, 7, false>(layer1, tmp64);

	linearI8<ValueDim, ValueDim, false>(tmp64, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8<ValueDim, 7, false>(outLargeFeature, tmp64);

	linearI8<4, ValueDim, false>(outValueL3, outLargeFeature, bucket.value_l3.weight, bucket.value_l3.bias);
}

inline void evalPolicyHeadImpl(const int8_t largeFeature[ValueDim], const Mix10PolicyHeadView& policy,
							   const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
							   const int* candidates, int count, float* scores) {
	int32_t p0i32[ValueDim];
	int8_t p0[ValueDim];
	linearI8<ValueDim, ValueDim, false>(p0i32, largeFeature, policy.pw0.weight, policy.pw0.bias);
	creluI32ToI8<ValueDim, 7, false>(p0, p0i32);

	constexpr int Pw1WSize = Mix10PolicyLMidDim * Mix10PolicyLInDim;
	int32_t pw1Raw[Pw1WSize + Mix10PolicyLMidDim];
	linearI8<Pw1WSize + Mix10PolicyLMidDim, ValueDim, false>(pw1Raw, p0, policy.pw1.weight, policy.pw1.bias);
	int16_t pw1W[Pw1WSize];
	creluI32ToI16<Pw1WSize, 0, true>(pw1W, pw1Raw);
	int32_t pw1B[Mix10PolicyLMidDim];
	for (int o = 0; o < Mix10PolicyLMidDim; ++o)
		pw1B[o] = static_cast<int32_t>(static_cast<uint32_t>(pw1Raw[Pw1WSize + o]) << 7);

	constexpr int Pw2WSize = Mix10PolicyLOutDim * Mix10PolicyLMidDim;
	int32_t pw2Raw[Pw2WSize + Mix10PolicyLOutDim];
	linearI8<Pw2WSize + Mix10PolicyLOutDim, ValueDim, false>(pw2Raw, p0, policy.pw2.weight, policy.pw2.bias);
	int16_t pw2W[Pw2WSize];
	creluI32ToI16<Pw2WSize, 0, true>(pw2W, pw2Raw);
	int32_t pw2B[Mix10PolicyLOutDim];
	for (int o = 0; o < Mix10PolicyLOutDim; ++o)
		pw2B[o] = static_cast<int32_t>(static_cast<uint32_t>(pw2Raw[Pw2WSize + o]) << 7);

	for (int idx = 0; idx < count; ++idx) {
		const int outerIdx = InnerToOuter[candidates[idx]];
		const int16_t* feat = mapConv[curOuterTbl[outerIdx]].data();

		int32_t h1i32[Mix10PolicyLMidDim];
		for (int o = 0; o < Mix10PolicyLMidDim; ++o) {
			uint32_t sum = static_cast<uint32_t>(pw1B[o]);
			const int16_t* row = pw1W + o * Mix10PolicyLInDim;
			for (int k = 0; k < Mix10PolicyLInDim; ++k) {
				const int32_t x = feat[k] > 0 ? int32_t(feat[k]) : 0;
				sum += static_cast<uint32_t>(x * int32_t(row[k]));
			}
			h1i32[o] = static_cast<int32_t>(sum);
		}

		int16_t h1i16[Mix10PolicyLMidDim];
		creluI32ToI16<Mix10PolicyLMidDim, 14, false>(h1i16, h1i32);

		int32_t h2i32[Mix10PolicyLOutDim];
		for (int o = 0; o < Mix10PolicyLOutDim; ++o) {
			uint32_t sum = static_cast<uint32_t>(pw2B[o]);
			const int16_t* row = pw2W + o * Mix10PolicyLMidDim;
			for (int k = 0; k < Mix10PolicyLMidDim; ++k)
				sum += static_cast<uint32_t>(int32_t(h1i16[k]) * int32_t(row[k]));
			h2i32[o] = static_cast<int32_t>(sum);
		}

		scores[idx] = scorePolicy16(h2i32, policy.outputWeight, policy.outputBias);
	}
}

inline void evalPolicyHead(const int8_t largeFeature[ValueDim], const Mix10Weight::HeadBucket& bucket,
						   const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						   const int* candidates, int count, float* scores) {
	evalPolicyHeadImpl(largeFeature, mix10PolicyHeadView(bucket), mapConv, curOuterTbl, candidates, count, scores);
}

inline void starEvalLargeHead(const ValueSumType& valueSum, const Mix10StarWeight::HeadBucket& bucket,
							  int8_t outLargeFeature[ValueDim], int32_t outValueL3[4]) {
	int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	int8_t layer0[FeatureDim + ValueDim * 4];
	creluI32ToI8<FeatureDim, 8, true>(layer0, globalSum);

	int8_t group0[ValueGroupGrid][ValueGroupGrid][FeatureDim];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8<FeatureDim, 5, true>(group0[i][j], valueSum.group[i][j].data());

	int8_t group1[ValueGroupGrid][ValueGroupGrid][ValueDim];
	starBlockScalar<ValueDim, FeatureDim>(group1[0][0], group0[0][0], bucket.value_corner);
	starBlockScalar<ValueDim, FeatureDim>(group1[0][2], group0[0][2], bucket.value_corner);
	starBlockScalar<ValueDim, FeatureDim>(group1[2][0], group0[2][0], bucket.value_corner);
	starBlockScalar<ValueDim, FeatureDim>(group1[2][2], group0[2][2], bucket.value_corner);

	starBlockScalar<ValueDim, FeatureDim>(group1[0][1], group0[0][1], bucket.value_edge);
	starBlockScalar<ValueDim, FeatureDim>(group1[1][0], group0[1][0], bucket.value_edge);
	starBlockScalar<ValueDim, FeatureDim>(group1[1][2], group0[1][2], bucket.value_edge);
	starBlockScalar<ValueDim, FeatureDim>(group1[2][1], group0[2][1], bucket.value_edge);

	starBlockScalar<ValueDim, FeatureDim>(group1[1][1], group0[1][1], bucket.value_center);

	int8_t group2[2][2][ValueDim];
	for (int c = 0; c < ValueDim; ++c) {
		group2[0][0][c] = avgU8(avgU8(group1[0][0][c], group1[0][1][c]), avgU8(group1[1][0][c], group1[1][1][c]));
		group2[0][1][c] = avgU8(avgU8(group1[0][1][c], group1[0][2][c]), avgU8(group1[1][1][c], group1[1][2][c]));
		group2[1][0][c] = avgU8(avgU8(group1[1][0][c], group1[1][1][c]), avgU8(group1[2][0][c], group1[2][1][c]));
		group2[1][1][c] = avgU8(avgU8(group1[1][1][c], group1[1][2][c]), avgU8(group1[2][1][c], group1[2][2][c]));
	}

	starBlockScalar<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim, group2[0][0], bucket.value_quad);
	starBlockScalar<ValueDim, ValueDim>(layer0 + FeatureDim + 1 * ValueDim, group2[0][1], bucket.value_quad);
	starBlockScalar<ValueDim, ValueDim>(layer0 + FeatureDim + 2 * ValueDim, group2[1][0], bucket.value_quad);
	starBlockScalar<ValueDim, ValueDim>(layer0 + FeatureDim + 3 * ValueDim, group2[1][1], bucket.value_quad);

	int32_t tmp64[ValueDim];
	int8_t layer1[ValueDim];
	linearI8<ValueDim, FeatureDim + ValueDim * 4, false>(tmp64, layer0, bucket.value_l1.weight, bucket.value_l1.bias);
	creluI32ToI8<ValueDim, 7, false>(layer1, tmp64);

	linearI8<ValueDim, ValueDim, false>(tmp64, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8<ValueDim, 7, false>(outLargeFeature, tmp64);

	linearI8<4, ValueDim, false>(outValueL3, outLargeFeature, bucket.value_l3.weight, bucket.value_l3.bias);
}

inline void starEvalPolicyHead(const int8_t largeFeature[ValueDim], const Mix10StarWeight::HeadBucket& bucket,
							   const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
							   const int* candidates, int count, float* scores) {
	evalPolicyHeadImpl(largeFeature, mix10PolicyHeadView(bucket), mapConv, curOuterTbl, candidates, count, scores);
}

} // namespace Momoku::NNUE::backend::mix10_scalar_detail
