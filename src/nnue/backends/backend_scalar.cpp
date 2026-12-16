// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Pure C++20 reference backend for Mix9SVQ NNUE (zero SIMD intrinsics).
// Serves both as the active backend for SCALAR builds and as the
// golden numerical oracle for cross-checking every SIMD backend in unit tests.

#include "../backend.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>

namespace Momoku::NNUE::backend::scalar {
namespace {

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

template <int Size, int Shift, bool NoReLU> void creluI32ToI8(int8_t out[Size], const int32_t in[Size]) noexcept {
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

template <int OutSize, int InSize, bool SignedInput>
void linearI8(int32_t out[OutSize], const int8_t in[InSize], const int8_t weight[OutSize * InSize],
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

template <int OutSize, int InSize>
void starBlockScalar(int8_t out[OutSize], const int8_t in[InSize], const StarBlockWeight<OutSize, InSize>& w) noexcept {
	int32_t upi32[OutSize * 2];
	int8_t up1[OutSize * 2];
	int8_t up2[OutSize * 2];

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up1.weight, w.value_corner_up1.bias);
	creluI32ToI8<OutSize * 2, 7, false>(up1, upi32);

	linearI8<OutSize * 2, InSize, false>(upi32, in, w.value_corner_up2.weight, w.value_corner_up2.bias);
	creluI32ToI8<OutSize * 2, 7, true>(up2, upi32);

	int8_t dotsum[OutSize];
	for (int i = 0; i < OutSize; ++i) {
		const int32_t p0 = static_cast<int32_t>(static_cast<uint8_t>(up1[2 * i])) * static_cast<int32_t>(up2[2 * i]);
		const int32_t p1 =
			static_cast<int32_t>(static_cast<uint8_t>(up1[2 * i + 1])) * static_cast<int32_t>(up2[2 * i + 1]);
		const int16_t s16 = static_cast<int16_t>(clamp16(p0 + p1) >> 7);
		dotsum[i] = clamp8(s16);
	}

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

// Unified IEEE-754 float reduction order: (L0 + L2) + (L1 + L3) after folding 16 -> 8 -> 4.
// Every SIMD backend reproduces this exact tree so policy logits match bit-for-bit across ISAs.
inline float scorePolicy16(const int32_t acc[PolicyPWConvDim], const float outW[PolicyPWConvDim],
						   float outBias) noexcept {
	float p[PolicyPWConvDim];
	for (int i = 0; i < PolicyPWConvDim; ++i)
		p[i] = static_cast<float>(acc[i] > 0 ? acc[i] : 0) * outW[i];
	float s8[8];
	for (int i = 0; i < 8; ++i)
		s8[i] = p[i] + p[i + 8];
	float s4[4];
	for (int i = 0; i < 4; ++i)
		s4[i] = s8[i] + s8[i + 4];
	return ((s4[0] + s4[2]) + (s4[1] + s4[3])) + outBias;
}

inline void accumulateConvAndValue(const Weight& w, int cx, int cy, const int16_t oldFeats[FeatureDim],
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

} // namespace

const char* isaName() {
	return "SCALAR (pure C++ reference)";
}

void preprocessWeights(Weight&) {}

void accumInit(const Weight& w, const std::array<uint32_t, 4>* indexTable, std::array<int16_t, FeatureDim>* mapSum,
			   std::array<int16_t, FeatDWConvDim>* mapConv, ValueSumType& valueSum0) {
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			std::memset(ms, 0, FeatureDim * sizeof(int16_t));
			for (int dir = 0; dir < 4; ++dir) {
				const int m = dir / 2;
				const int cb = w.mapping_index[m][indexTable[innerIdx][dir]];
				const int16_t* src = w.codebook[m][cb];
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

void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerOldCb[4], const uint16_t centerNewCb[4], const OnePointChange* changes,
					   int changeCount, std::array<int16_t, FeatureDim>* mapSum,
					   std::array<int16_t, FeatDWConvDim>* deltaConv, const ValueSumType& valueSumOld,
					   ValueSumType& valueSumNew) {
	valueSumNew = valueSumOld;

	// Center cell merged across all 4 directions.
	{
		int16_t oldFeats[FeatureDim];
		int16_t newFeats[FeatureDim];
		const int16_t* oldSrc = mapSum[centerOldIdx].data();
		int16_t* newDst = mapSum[centerNewIdx].data();
		for (int c = 0; c < FeatureDim; ++c) {
			int16_t cur = oldSrc[c];
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldCb[dir] != centerNewCb[dir]) {
					const int m = dir / 2;
					cur = wrapAdd16(wrapSub16(cur, w.codebook[m][centerOldCb[dir]][c]),
									w.codebook[m][centerNewCb[dir]][c]);
				}
			}
			newDst[c] = cur;
			oldFeats[c] = oldSrc[c] > 0 ? oldSrc[c] : int16_t(0);
			newFeats[c] = cur > 0 ? cur : int16_t(0);
		}
		accumulateConvAndValue(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	// Incremental updates along the 4 star rays.
	for (int i = 0; i < changeCount; ++i) {
		const OnePointChange& ch = changes[i];
		int16_t oldFeats[FeatureDim];
		int16_t newFeats[FeatureDim];
		const int16_t* oldCb = w.codebook[ch.mappingIdx][ch.oldCodebookIdx];
		const int16_t* newCb = w.codebook[ch.mappingIdx][ch.newCodebookIdx];
		const int16_t* oldSrc = mapSum[ch.oldMapIdx].data();
		int16_t* newDst = mapSum[ch.newMapIdx].data();
		for (int c = 0; c < FeatureDim; ++c) {
			const int16_t oldV = oldSrc[c];
			const int16_t newV = wrapAdd16(wrapSub16(oldV, oldCb[c]), newCb[c]);
			newDst[c] = newV;
			oldFeats[c] = oldV > 0 ? oldV : int16_t(0);
			newFeats[c] = newV > 0 ? newV : int16_t(0);
		}
		accumulateConvAndValue(w, ch.x, ch.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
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
			for (int c = 0; c < FeatDWConvDim; ++c) {
				const int16_t oldF = oldRow[c];
				const int16_t delF = delRow[c];
				delRow[c] = 0;
				const int16_t newF = wrapAdd16(oldF, delF);
				newRow[c] = newF;
				const int16_t rNew = newF > 0 ? newF : int16_t(0);
				const int16_t rOld = oldF > 0 ? oldF : int16_t(0);
				const int16_t diff = wrapSub16(rNew, rOld);
				vGroup[c] =
					static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(diff)));
			}
			++newMapConvIdx;
		}
	}
	return newMapConvIdx;
}

std::tuple<float, float, float> evalValueHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket) {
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

	int32_t layer1i32[ValueDim];
	int8_t layer1[ValueDim];
	linearI8<ValueDim, FeatureDim + ValueDim * 4, false>(layer1i32, layer0, bucket.value_l1.weight,
														 bucket.value_l1.bias);
	creluI32ToI8<ValueDim, 7, false>(layer1, layer1i32);

	int32_t layer2i32[ValueDim];
	int8_t layer2[ValueDim];
	linearI8<ValueDim, ValueDim, false>(layer2i32, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8<ValueDim, 7, false>(layer2, layer2i32);

	int32_t layer3i32[4];
	linearI8<4, ValueDim, false>(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

void evalPolicyHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket,
					const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
					const int* candidates, int count, float* scores) {
	int32_t globalSum[FeatureDim];
	sumValueGroups(globalSum, valueSum);

	int8_t layer0[FeatureDim];
	creluI32ToI8<FeatureDim, 8, true>(layer0, globalSum);

	int32_t layer1i32[PolicyDim * 2];
	int8_t layer1[PolicyDim * 2];
	linearI8<PolicyDim * 2, FeatureDim, false>(layer1i32, layer0, bucket.policy_pwconv_layer_l1.weight,
											   bucket.policy_pwconv_layer_l1.bias);
	creluI32ToI8<PolicyDim * 2, 7, false>(layer1, layer1i32);

	constexpr int DynWSize = PolicyPWConvDim * PolicyDim;
	int32_t layer2i32[DynWSize + PolicyPWConvDim];
	linearI8<DynWSize + PolicyPWConvDim, PolicyDim * 2, false>(layer2i32, layer1, bucket.policy_pwconv_layer_l2.weight,
															   bucket.policy_pwconv_layer_l2.bias);

	int16_t pwconvW[DynWSize];
	for (int i = 0; i < DynWSize; ++i)
		pwconvW[i] = clamp16(layer2i32[i]);

	int32_t pwconvB[PolicyPWConvDim];
	for (int o = 0; o < PolicyPWConvDim; ++o)
		pwconvB[o] = static_cast<int32_t>(static_cast<uint32_t>(layer2i32[DynWSize + o]) << 7);

	for (int idx = 0; idx < count; ++idx) {
		const int outerIdx = InnerToOuter[candidates[idx]];
		const int16_t* feat = mapConv[curOuterTbl[outerIdx]].data();
		int32_t acc[PolicyPWConvDim];
		for (int o = 0; o < PolicyPWConvDim; ++o) {
			uint32_t sum = static_cast<uint32_t>(pwconvB[o]);
			const int16_t* row = pwconvW + o * PolicyDim;
			for (int k = 0; k < PolicyDim; ++k) {
				const int32_t x = feat[k] > 0 ? int32_t(feat[k]) : 0;
				sum += static_cast<uint32_t>(x * int32_t(row[k]));
			}
			acc[o] = static_cast<int32_t>(sum);
		}
		scores[idx] = scorePolicy16(acc, bucket.policy_output_weight, bucket.policy_output_bias);
	}
}

namespace {

template <int F> inline void sumMix10ValueGroups(int32_t global[F], const mix10::ValueSumType<F>& valueSum) noexcept {
	for (int c = 0; c < F; ++c) {
		uint32_t sum = 0;
		for (int gi = 0; gi < ValueGroupGrid; ++gi)
			for (int gj = 0; gj < ValueGroupGrid; ++gj)
				sum += static_cast<uint32_t>(valueSum.group[gi][gj][c]);
		global[c] = static_cast<int32_t>(sum);
	}
}

template <int OutSize>
inline void dot2U8I8Scalar(int8_t out[OutSize], const int8_t u8[OutSize * 2], const int8_t i8[OutSize * 2]) noexcept {
	for (int i = 0; i < OutSize; ++i) {
		const int32_t p0 = static_cast<int32_t>(static_cast<uint8_t>(u8[2 * i])) * static_cast<int32_t>(i8[2 * i]);
		const int32_t p1 =
			static_cast<int32_t>(static_cast<uint8_t>(u8[2 * i + 1])) * static_cast<int32_t>(i8[2 * i + 1]);
		const int16_t s16 = static_cast<int16_t>(clamp16(p0 + p1) >> 7);
		out[i] = clamp8(s16);
	}
}

template <int OutSize, int InSize, bool ReLUInput>
inline void linearI16Scalar(int32_t out[OutSize], const int16_t in[InSize], const int16_t weight[OutSize * InSize],
							const int32_t bias[OutSize]) noexcept {
	for (int o = 0; o < OutSize; ++o) {
		uint32_t sum = static_cast<uint32_t>(bias[o]);
		const int16_t* row = weight + o * InSize;
		for (int k = 0; k < InSize; ++k) {
			const int32_t x = ReLUInput ? (in[k] > 0 ? int32_t(in[k]) : 0) : int32_t(in[k]);
			sum += static_cast<uint32_t>(x * int32_t(row[k]));
		}
		out[o] = static_cast<int32_t>(sum);
	}
}

template <int F>
inline void accumulateMix10ConvAndValue(const mix10::Weight<F>& w, int cx, int cy, const int16_t oldFeats[F],
										const int16_t newFeats[F], std::array<int16_t, mix10::FeatDWConvDim>* deltaConv,
										mix10::ValueSumType<F>& valueSumNew) noexcept {
	int16_t oldScaled[mix10::FeatDWConvDim];
	int16_t newScaled[mix10::FeatDWConvDim];
	for (int c = 0; c < mix10::FeatDWConvDim; ++c) {
		oldScaled[c] = wrapSlli16<2>(oldFeats[c]);
		newScaled[c] = wrapSlli16<2>(newFeats[c]);
	}

	const int outerBase = cy * OuterBoardDim + cx;
	for (int dy = 0, rowOff = outerBase; dy <= 2; ++dy, rowOff += OuterBoardDim) {
		for (int dx = 0; dx <= 2; ++dx) {
			const int16_t* convW = w.feature_dwconv_weight[8 - dy * 3 - dx];
			int16_t* dst = deltaConv[rowOff + dx].data();
			for (int c = 0; c < mix10::FeatDWConvDim; ++c) {
				const int16_t d = wrapSub16(mulhi16(convW[c], newScaled[c]), mulhi16(convW[c], oldScaled[c]));
				dst[c] = wrapAdd16(dst[c], d);
			}
		}
	}

	int32_t* vGroup = valueSumNew.group[GroupIndex15[cy]][GroupIndex15[cx]].data();
	for (int c = mix10::FeatDWConvDim; c < F; ++c) {
		const int16_t diff = wrapSub16(newFeats[c], oldFeats[c]);
		vGroup[c] = static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(diff)));
	}
}

template <int F>
inline void updateMix10SharedSmallScalar(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket) {
	if (valueSum.small_valid)
		return;

	int32_t globalSum[F];
	sumMix10ValueGroups<F>(globalSum, valueSum);

	int8_t layer0[F];
	creluI32ToI8<F, 8, true>(layer0, globalSum);

	int32_t layer1i32[mix10::ValueDim];
	int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, F, false>(layer1i32, layer0, bucket.value_small_l1.weight, bucket.value_small_l1.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	int32_t layer2i32[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer2i32, layer1, bucket.value_small_l2.weight,
													  bucket.value_small_l2.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(valueSum.small_value_feature.data(), layer2i32);
	valueSum.small_valid = true;
}

template <int F>
inline void updateMix10SharedLargeScalar(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket) {
	if (valueSum.large_valid)
		return;

	updateMix10SharedSmallScalar<F>(valueSum, bucket);

	int8_t group0In[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i)
		for (int j = 0; j < ValueGroupGrid; ++j)
			creluI32ToI8<F, 5, true>(group0In[i][j], valueSum.group[i][j].data());

	int32_t gatei32[F * 2];
	int8_t gate[F * 2];
	linearI8<F * 2, mix10::ValueDim, false>(gatei32, valueSum.small_value_feature.data(), bucket.value_gate.weight,
											bucket.value_gate.bias);
	creluI32ToI8<F * 2, 7, true>(gate, gatei32);

	int8_t group0[ValueGroupGrid][ValueGroupGrid][F];
	for (int i = 0; i < ValueGroupGrid; ++i) {
		for (int j = 0; j < ValueGroupGrid; ++j) {
			dot2U8I8Scalar<F / 2>(group0[i][j], group0In[i][j], gate);
			dot2U8I8Scalar<F / 2>(group0[i][j] + F / 2, group0In[i][j], gate + F);
		}
	}

	auto runGroupLinear = [](int8_t out[mix10::ValueDim], const int8_t in[F],
							 const FCWeight<mix10::ValueDim, F>& fc) noexcept {
		int32_t tmp[mix10::ValueDim];
		linearI8<mix10::ValueDim, F, true>(tmp, in, fc.weight, fc.bias);
		creluI32ToI8<mix10::ValueDim, 7, false>(out, tmp);
	};

	int8_t group1[ValueGroupGrid][ValueGroupGrid][mix10::ValueDim];
	runGroupLinear(group1[0][0], group0[0][0], bucket.value_corner);
	runGroupLinear(group1[0][2], group0[0][2], bucket.value_corner);
	runGroupLinear(group1[2][0], group0[2][0], bucket.value_corner);
	runGroupLinear(group1[2][2], group0[2][2], bucket.value_corner);
	runGroupLinear(group1[0][1], group0[0][1], bucket.value_edge);
	runGroupLinear(group1[1][0], group0[1][0], bucket.value_edge);
	runGroupLinear(group1[1][2], group0[1][2], bucket.value_edge);
	runGroupLinear(group1[2][1], group0[2][1], bucket.value_edge);
	runGroupLinear(group1[1][1], group0[1][1], bucket.value_center);

	int8_t group2[2][2][mix10::ValueDim];
	for (int c = 0; c < mix10::ValueDim; ++c) {
		group2[0][0][c] = avgU8(avgU8(group1[0][0][c], group1[0][1][c]), avgU8(group1[1][0][c], group1[1][1][c]));
		group2[0][1][c] = avgU8(avgU8(group1[0][1][c], group1[0][2][c]), avgU8(group1[1][1][c], group1[1][2][c]));
		group2[1][0][c] = avgU8(avgU8(group1[1][0][c], group1[1][1][c]), avgU8(group1[2][0][c], group1[2][1][c]));
		group2[1][1][c] = avgU8(avgU8(group1[1][1][c], group1[1][2][c]), avgU8(group1[2][1][c], group1[2][2][c]));
	}

	int8_t layer0[mix10::ValueDim * 5];
	std::memcpy(layer0, valueSum.small_value_feature.data(), mix10::ValueDim);
	auto runQuad = [&](int qIdx, const int8_t in[mix10::ValueDim]) noexcept {
		int32_t tmp[mix10::ValueDim];
		linearI8<mix10::ValueDim, mix10::ValueDim, false>(tmp, in, bucket.value_quad.weight, bucket.value_quad.bias);
		creluI32ToI8<mix10::ValueDim, 7, false>(layer0 + (1 + qIdx) * mix10::ValueDim, tmp);
	};
	runQuad(0, group2[0][0]);
	runQuad(1, group2[0][1]);
	runQuad(2, group2[1][0]);
	runQuad(3, group2[1][1]);

	int32_t layer1i32[mix10::ValueDim];
	int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim * 5, false>(layer1i32, layer0, bucket.value_l1.weight,
														  bucket.value_l1.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	int32_t layer2i32[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer2i32, layer1, bucket.value_l2.weight, bucket.value_l2.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(valueSum.large_value_feature.data(), layer2i32);
	valueSum.large_valid = true;
}

} // namespace

template <int F> void preprocessMix10Weights(mix10::Weight<F>&) {}

template <int F>
void mix10AccumInit(const mix10::Weight<F>& w, const std::array<uint32_t, 4>* indexTable,
					std::array<int16_t, F>* mapSum, std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
					mix10::ValueSumType<F>& valueSum0) {
	for (int i = 0; i < OuterCells; ++i)
		std::memcpy(mapConv[i].data(), w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	std::memset(&valueSum0, 0, sizeof(valueSum0));

	for (int y = 0, innerIdx = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x, ++innerIdx) {
			int16_t* ms = mapSum[innerIdx].data();
			std::memset(ms, 0, F * sizeof(int16_t));
			for (int dir = 0; dir < 4; ++dir) {
				const int m = dir / 2;
				const uint32_t rowIdx = w.rowIndex(m, indexTable[innerIdx][dir]);
				const int16_t* src = w.rowPtr(m, rowIdx);
				for (int c = 0; c < F; ++c)
					ms[c] = wrapAdd16(ms[c], src[c]);
			}

			int16_t convIn[mix10::FeatDWConvDim];
			for (int c = 0; c < mix10::FeatDWConvDim; ++c)
				convIn[c] = wrapSlli16<2>(ms[c] > 0 ? ms[c] : int16_t(0));
			for (int dy = 0; dy <= 2; ++dy) {
				for (int dx = 0; dx <= 2; ++dx) {
					const int outerIdx = (y + dy) * OuterBoardDim + (x + dx);
					const int16_t* convW = w.feature_dwconv_weight[8 - dy * 3 - dx];
					int16_t* dst = mapConv[outerIdx].data();
					for (int c = 0; c < mix10::FeatDWConvDim; ++c)
						dst[c] = wrapAdd16(dst[c], mulhi16(convW[c], convIn[c]));
				}
			}

			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			for (int c = mix10::FeatDWConvDim; c < F; ++c) {
				const int16_t r = ms[c] > 0 ? ms[c] : int16_t(0);
				vGroup[c] = static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(r)));
			}
		}
	}

	for (int y = 0, outerIdx = OuterBoardDim + 1; y < BoardDim; ++y, outerIdx += 2) {
		for (int x = 0; x < BoardDim; ++x, ++outerIdx) {
			int32_t* vGroup = valueSum0.group[GroupIndex15[y]][GroupIndex15[x]].data();
			const int16_t* mc = mapConv[outerIdx].data();
			for (int c = 0; c < mix10::FeatDWConvDim; ++c) {
				const int16_t r = mc[c] > 0 ? mc[c] : int16_t(0);
				vGroup[c] = static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(r)));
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
	std::memcpy(valueSumNew.group, valueSumOld.group, sizeof(valueSumNew.group));
	valueSumNew.small_valid = false;
	valueSumNew.large_valid = false;

	{
		int16_t oldFeats[F];
		int16_t newFeats[F];
		const int16_t* oldSrc = mapSum[centerOldIdx].data();
		int16_t* newDst = mapSum[centerNewIdx].data();
		for (int c = 0; c < F; ++c) {
			int16_t cur = oldSrc[c];
			for (int dir = 0; dir < 4; ++dir) {
				if (centerOldRow[dir] != centerNewRow[dir]) {
					const int m = dir / 2;
					cur =
						wrapAdd16(wrapSub16(cur, w.rowPtr(m, centerOldRow[dir])[c]), w.rowPtr(m, centerNewRow[dir])[c]);
				}
			}
			newDst[c] = cur;
			oldFeats[c] = oldSrc[c] > 0 ? oldSrc[c] : int16_t(0);
			newFeats[c] = cur > 0 ? cur : int16_t(0);
		}
		accumulateMix10ConvAndValue<F>(w, centerX, centerY, oldFeats, newFeats, deltaConv, valueSumNew);
	}

	for (int i = 0; i < changeCount; ++i) {
		const mix10::OnePointChange& ch = changes[i];
		int16_t oldFeats[F];
		int16_t newFeats[F];
		const int16_t* oldRow = w.rowPtr(ch.mappingIdx, ch.oldRowIdx);
		const int16_t* newRow = w.rowPtr(ch.mappingIdx, ch.newRowIdx);
		const int16_t* oldSrc = mapSum[ch.oldMapIdx].data();
		int16_t* newDst = mapSum[ch.newMapIdx].data();
		for (int c = 0; c < F; ++c) {
			const int16_t oldV = oldSrc[c];
			const int16_t newV = wrapAdd16(wrapSub16(oldV, oldRow[c]), newRow[c]);
			newDst[c] = newV;
			oldFeats[c] = oldV > 0 ? oldV : int16_t(0);
			newFeats[c] = newV > 0 ? newV : int16_t(0);
		}
		accumulateMix10ConvAndValue<F>(w, ch.x, ch.y, oldFeats, newFeats, deltaConv, valueSumNew);
	}
}

template <int F>
int mix10AccumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
						   std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
						   std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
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
			for (int c = 0; c < mix10::FeatDWConvDim; ++c) {
				const int16_t oldF = oldRow[c];
				const int16_t delF = delRow[c];
				delRow[c] = 0;
				const int16_t newF = wrapAdd16(oldF, delF);
				newRow[c] = newF;
				const int16_t rNew = newF > 0 ? newF : int16_t(0);
				const int16_t rOld = oldF > 0 ? oldF : int16_t(0);
				const int16_t diff = wrapSub16(rNew, rOld);
				vGroup[c] =
					static_cast<int32_t>(static_cast<uint32_t>(vGroup[c]) + static_cast<uint32_t>(int32_t(diff)));
			}
			++newMapConvIdx;
		}
	}
	return newMapConvIdx;
}

template <int F>
std::tuple<float, float, float> mix10EvalValueSmall(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	updateMix10SharedSmallScalar<F>(valueSum, bucket);
	int32_t layer3i32[4];
	linearI8<4, mix10::ValueDim, false>(layer3i32, valueSum.small_value_feature.data(), bucket.value_small_l3.weight,
										bucket.value_small_l3.bias);
	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

template <int F>
std::tuple<float, float, float> mix10EvalValueLarge(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	updateMix10SharedLargeScalar<F>(valueSum, bucket);
	int32_t layer3i32[4];
	linearI8<4, mix10::ValueDim, false>(layer3i32, valueSum.large_value_feature.data(), bucket.value_l3.weight,
										bucket.value_l3.bias);
	constexpr float scale = 1.0f / (128 * 128);
	return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

template <int F>
void mix10EvalPolicySmall(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedSmallScalar<F>(valueSum, bucket);

	int32_t layer1i32[mix10::ValueDim];
	int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer1i32, valueSum.small_value_feature.data(),
													  bucket.policy_small_pwconv_weight_1.weight,
													  bucket.policy_small_pwconv_weight_1.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	constexpr int DynWSize = mix10::PolicySOutDim * mix10::PolicySInDim;
	int32_t layer2i32[DynWSize + mix10::PolicySOutDim];
	linearI8<DynWSize + mix10::PolicySOutDim, mix10::ValueDim, false>(
		layer2i32, layer1, bucket.policy_small_pwconv_weight_2.weight, bucket.policy_small_pwconv_weight_2.bias);

	int16_t pwW[DynWSize];
	for (int i = 0; i < DynWSize; ++i)
		pwW[i] = clamp16(layer2i32[i]);
	int32_t pwB[mix10::PolicySOutDim];
	for (int o = 0; o < mix10::PolicySOutDim; ++o)
		pwB[o] = static_cast<int32_t>(static_cast<uint32_t>(layer2i32[DynWSize + o]) << 7);

	for (int idx = 0; idx < count; ++idx) {
		const int outerIdx = InnerToOuter[candidates[idx]];
		const int16_t* feat = mapConv[curOuterTbl[outerIdx]].data();
		int32_t acc[mix10::PolicySOutDim];
		linearI16Scalar<mix10::PolicySOutDim, mix10::PolicySInDim, true>(acc, feat, pwW, pwB);
		scores[idx] = scorePolicy16(acc, bucket.policy_small_output_weight, bucket.policy_small_output_bias);
	}
}

template <int F>
void mix10EvalPolicyLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	updateMix10SharedLargeScalar<F>(valueSum, bucket);

	int32_t layer1i32[mix10::ValueDim];
	int8_t layer1[mix10::ValueDim];
	linearI8<mix10::ValueDim, mix10::ValueDim, false>(layer1i32, valueSum.large_value_feature.data(),
													  bucket.policy_large_pwconv_weight_0.weight,
													  bucket.policy_large_pwconv_weight_0.bias);
	creluI32ToI8<mix10::ValueDim, 7, false>(layer1, layer1i32);

	constexpr int DynW1Size = mix10::PolicyLMidDim * mix10::PolicyLInDim;
	int32_t layer2i32[DynW1Size + mix10::PolicyLMidDim];
	linearI8<DynW1Size + mix10::PolicyLMidDim, mix10::ValueDim, false>(
		layer2i32, layer1, bucket.policy_large_pwconv_weight_1.weight, bucket.policy_large_pwconv_weight_1.bias);
	int16_t pw1W[DynW1Size];
	for (int i = 0; i < DynW1Size; ++i)
		pw1W[i] = clamp16(layer2i32[i]);
	int32_t pw1B[mix10::PolicyLMidDim];
	for (int o = 0; o < mix10::PolicyLMidDim; ++o)
		pw1B[o] = static_cast<int32_t>(static_cast<uint32_t>(layer2i32[DynW1Size + o]) << 7);

	constexpr int DynW2Size = mix10::PolicyLOutDim * mix10::PolicyLMidDim;
	int32_t layer3i32[DynW2Size + mix10::PolicyLOutDim];
	linearI8<DynW2Size + mix10::PolicyLOutDim, mix10::ValueDim, false>(
		layer3i32, layer1, bucket.policy_large_pwconv_weight_2.weight, bucket.policy_large_pwconv_weight_2.bias);
	int16_t pw2W[DynW2Size];
	for (int i = 0; i < DynW2Size; ++i)
		pw2W[i] = clamp16(layer3i32[i]);
	int32_t pw2B[mix10::PolicyLOutDim];
	for (int o = 0; o < mix10::PolicyLOutDim; ++o)
		pw2B[o] = static_cast<int32_t>(static_cast<uint32_t>(layer3i32[DynW2Size + o]) << 7);

	for (int idx = 0; idx < count; ++idx) {
		const int outerIdx = InnerToOuter[candidates[idx]];
		const int16_t* feat = mapConv[curOuterTbl[outerIdx]].data();
		int32_t p1i32[mix10::PolicyLMidDim];
		int16_t p1i16[mix10::PolicyLMidDim];
		linearI16Scalar<mix10::PolicyLMidDim, mix10::PolicyLInDim, true>(p1i32, feat, pw1W, pw1B);
		for (int o = 0; o < mix10::PolicyLMidDim; ++o) {
			const int16_t v = clamp16(p1i32[o] >> 14);
			p1i16[o] = v > 0 ? v : int16_t(0);
		}
		int32_t p2i32[mix10::PolicyLOutDim];
		linearI16Scalar<mix10::PolicyLOutDim, mix10::PolicyLMidDim, false>(p2i32, p1i16, pw2W, pw2B);
		scores[idx] = scorePolicy16(p2i32, bucket.policy_large_output_weight, bucket.policy_large_output_bias);
	}
}

#define MOMOKU_INSTANTIATE_MIX10_SCALAR(F)                                                                             \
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

MOMOKU_INSTANTIATE_MIX10_SCALAR(64)
MOMOKU_INSTANTIATE_MIX10_SCALAR(96)
#undef MOMOKU_INSTANTIATE_MIX10_SCALAR

} // namespace Momoku::NNUE::backend::scalar

#ifdef MOMOKU_NNUE_ACTIVE_BACKEND_SCALAR
namespace Momoku::NNUE::backend {

const char* isaName() {
	return scalar::isaName();
}
void preprocessWeights(Weight& w) {
	scalar::preprocessWeights(w);
}
void accumInit(const Weight& w, const std::array<uint32_t, 4>* indexTable, std::array<int16_t, FeatureDim>* mapSum,
			   std::array<int16_t, FeatDWConvDim>* mapConv, ValueSumType& valueSum0) {
	scalar::accumInit(w, indexTable, mapSum, mapConv, valueSum0);
}
void accumApplyChanges(const Weight& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
					   const uint16_t centerOldCb[4], const uint16_t centerNewCb[4], const OnePointChange* changes,
					   int changeCount, std::array<int16_t, FeatureDim>* mapSum,
					   std::array<int16_t, FeatDWConvDim>* deltaConv, const ValueSumType& valueSumOld,
					   ValueSumType& valueSumNew) {
	scalar::accumApplyChanges(w, centerX, centerY, centerOldIdx, centerNewIdx, centerOldCb, centerNewCb, changes,
							  changeCount, mapSum, deltaConv, valueSumOld, valueSumNew);
}
int accumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
					  std::array<int16_t, FeatDWConvDim>* mapConv, std::array<int16_t, FeatDWConvDim>* deltaConv,
					  ValueSumType& valueSumNew) {
	return scalar::accumCommitGroups(centerInnerIdx, newMapConvIdx, prevOuterTbl, curOuterTbl, mapConv, deltaConv,
									 valueSumNew);
}
std::tuple<float, float, float> evalValueHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket) {
	return scalar::evalValueHead(valueSum, bucket);
}
void evalPolicyHead(const ValueSumType& valueSum, const Weight::HeadBucket& bucket,
					const std::array<int16_t, FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
					const int* candidates, int count, float* scores) {
	scalar::evalPolicyHead(valueSum, bucket, mapConv, curOuterTbl, candidates, count, scores);
}

template <int F> void preprocessMix10Weights(mix10::Weight<F>& w) {
	scalar::preprocessMix10Weights<F>(w);
}
template <int F>
void mix10AccumInit(const mix10::Weight<F>& w, const std::array<uint32_t, 4>* indexTable,
					std::array<int16_t, F>* mapSum, std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
					mix10::ValueSumType<F>& valueSum0) {
	scalar::mix10AccumInit<F>(w, indexTable, mapSum, mapConv, valueSum0);
}
template <int F>
void mix10AccumApplyChanges(const mix10::Weight<F>& w, int centerX, int centerY, int centerOldIdx, int centerNewIdx,
							const uint32_t centerOldRow[4], const uint32_t centerNewRow[4],
							const mix10::OnePointChange* changes, int changeCount, std::array<int16_t, F>* mapSum,
							std::array<int16_t, mix10::FeatDWConvDim>* deltaConv,
							const mix10::ValueSumType<F>& valueSumOld, mix10::ValueSumType<F>& valueSumNew) {
	scalar::mix10AccumApplyChanges<F>(w, centerX, centerY, centerOldIdx, centerNewIdx, centerOldRow, centerNewRow,
									  changes, changeCount, mapSum, deltaConv, valueSumOld, valueSumNew);
}
template <int F>
int mix10AccumCommitGroups(int centerInnerIdx, int newMapConvIdx, const uint16_t* prevOuterTbl, uint16_t* curOuterTbl,
						   std::array<int16_t, mix10::FeatDWConvDim>* mapConv,
						   std::array<int16_t, mix10::FeatDWConvDim>* deltaConv, mix10::ValueSumType<F>& valueSumNew) {
	return scalar::mix10AccumCommitGroups<F>(centerInnerIdx, newMapConvIdx, prevOuterTbl, curOuterTbl, mapConv,
											 deltaConv, valueSumNew);
}
template <int F>
std::tuple<float, float, float> mix10EvalValueSmall(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	return scalar::mix10EvalValueSmall<F>(valueSum, bucket);
}
template <int F>
std::tuple<float, float, float> mix10EvalValueLarge(mix10::ValueSumType<F>& valueSum,
													const mix10::HeadBucket<F>& bucket) {
	return scalar::mix10EvalValueLarge<F>(valueSum, bucket);
}
template <int F>
void mix10EvalPolicySmall(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	scalar::mix10EvalPolicySmall<F>(valueSum, bucket, mapConv, curOuterTbl, candidates, count, scores);
}
template <int F>
void mix10EvalPolicyLarge(mix10::ValueSumType<F>& valueSum, const mix10::HeadBucket<F>& bucket,
						  const std::array<int16_t, mix10::FeatDWConvDim>* mapConv, const uint16_t* curOuterTbl,
						  const int* candidates, int count, float* scores) {
	scalar::mix10EvalPolicyLarge<F>(valueSum, bucket, mapConv, curOuterTbl, candidates, count, scores);
}

#define MOMOKU_INSTANTIATE_MIX10_ACTIVE(F)                                                                             \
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

MOMOKU_INSTANTIATE_MIX10_ACTIVE(64)
MOMOKU_INSTANTIATE_MIX10_ACTIVE(96)
#undef MOMOKU_INSTANTIATE_MIX10_ACTIVE

} // namespace Momoku::NNUE::backend
#endif
