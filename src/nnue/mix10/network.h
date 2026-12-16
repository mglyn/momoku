// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include "../common.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace Momoku::NNUE::mix10 {

inline constexpr uint32_t ArchHashBase = 0xb53b0258u;
inline constexpr int FeatDWConvDim = 32;
inline constexpr int ValueDim = 64;
inline constexpr int NumHeadBucket = 1;

inline constexpr int PolicySInDim = std::max(FeatDWConvDim / 2, 16);
inline constexpr int PolicySOutDim = std::max(FeatDWConvDim / 4, 16);
inline constexpr int PolicyLInDim = std::max(FeatDWConvDim, 16);
inline constexpr int PolicyLMidDim = std::max(FeatDWConvDim / 2, 16);
inline constexpr int PolicyLOutDim = std::max(FeatDWConvDim / 4, 16);

static_assert(PolicySInDim == 16 && PolicySOutDim == 16);
static_assert(PolicyLInDim == 32 && PolicyLMidDim == 16 && PolicyLOutDim == 16);

template <int FeatureDim> struct alignas(64) HeadBucket {
	static_assert(FeatureDim == 64 || FeatureDim == 96);
	static_assert(FeatDWConvDim <= FeatureDim);
	static_assert(ValueDim <= FeatureDim);

	// 3  Small Policy dynamic pointwise conv
	FCWeight<ValueDim, ValueDim> policy_small_pwconv_weight_1;
	FCWeight<PolicySOutDim*(PolicySInDim + 1), ValueDim> policy_small_pwconv_weight_2;

	// 4  Large Policy dynamic pointwise conv
	FCWeight<ValueDim, ValueDim> policy_large_pwconv_weight_0;
	FCWeight<PolicyLMidDim*(PolicyLInDim + 1), ValueDim> policy_large_pwconv_weight_1;
	FCWeight<PolicyLOutDim*(PolicyLMidDim + 1), ValueDim> policy_large_pwconv_weight_2;

	// 5  Small Value Head MLP (layer 1, 2, 3)
	FCWeight<ValueDim, FeatureDim> value_small_l1;
	FCWeight<ValueDim, ValueDim> value_small_l2;
	FCWeight<4, ValueDim> value_small_l3;

	// 6  Large Value Gate & Group MLP
	char __padding_to_64bytes_0[48];
	FCWeight<FeatureDim * 2, ValueDim> value_gate;
	FCWeight<ValueDim, FeatureDim> value_corner;
	FCWeight<ValueDim, FeatureDim> value_edge;
	FCWeight<ValueDim, FeatureDim> value_center;
	FCWeight<ValueDim, ValueDim> value_quad;

	// 7  Large Value Head MLP (layer 1, 2, 3)
	FCWeight<ValueDim, ValueDim * 5> value_l1;
	FCWeight<ValueDim, ValueDim> value_l2;
	FCWeight<4, ValueDim> value_l3;

	// 8  Policy output linear
	char __padding_to_64bytes_1[48];
	float policy_small_output_weight[PolicySOutDim];
	float policy_large_output_weight[PolicyLOutDim];
	float policy_small_output_bias;
	float policy_large_output_bias;

	char __padding_to_64bytes_2[56];
};

static_assert(offsetof(HeadBucket<64>, value_gate) % 64 == 0);
static_assert(offsetof(HeadBucket<64>, policy_small_output_weight) % 64 == 0);
static_assert(offsetof(HeadBucket<64>, policy_large_output_weight) % 64 == 0);
static_assert(sizeof(HeadBucket<64>) % 64 == 0);

static_assert(offsetof(HeadBucket<96>, value_gate) % 64 == 0);
static_assert(offsetof(HeadBucket<96>, policy_small_output_weight) % 64 == 0);
static_assert(offsetof(HeadBucket<96>, policy_large_output_weight) % 64 == 0);
static_assert(sizeof(HeadBucket<96>) % 64 == 0);

// Unified in-memory Mix10 / Mix10VQ / Mix10VQDictionary weight container.
// For uncompressed Mix10: isVQ == false, tableRows == ShapeNum, mappingIndex is empty.
// For Mix10VQ / Mix10VQDictionary: isVQ == true, tableRows == codebookSize (16384 or 65536),
// and mappingIndex[m][shape] maps each 11-cell line shape into mappingTable[m].
template <int FeatureDim> struct alignas(64) Weight {
	static constexpr int FeatureDimValue = FeatureDim;
	using Bucket = HeadBucket<FeatureDim>;
	using Row = std::array<int16_t, FeatureDim>;

	ArchKind archKind = FeatureDim == 64 ? ArchKind::Mix10_64 : ArchKind::Mix10_96;
	bool isVQ = false;
	size_t tableRows = 0;

	LargeAlignedArray<Row> mappingTable[2];
	std::unique_ptr<uint16_t[]> mappingIndex[2];

	alignas(64) int16_t feature_dwconv_weight[9][FeatDWConvDim]{};
	alignas(64) int16_t feature_dwconv_bias[FeatDWConvDim]{};
	alignas(64) Bucket buckets[NumHeadBucket]{};

	uint32_t rowIndex(int mappingIdx, uint32_t shape) const noexcept {
		return isVQ ? static_cast<uint32_t>(mappingIndex[mappingIdx][shape]) : shape;
	}

	const int16_t* rowPtr(int mappingIdx, uint32_t rowIdx) const noexcept {
		return mappingTable[mappingIdx][rowIdx].data();
	}

	std::shared_ptr<Weight> clone(bool useHugePages) const {
		auto copy = makeLargeSharedIf<Weight>(useHugePages);
		copy->archKind = archKind;
		copy->isVQ = isVQ;
		copy->tableRows = tableRows;
		for (int m = 0; m < 2; ++m) {
			copy->mappingTable[m] = makeLargeAlignedArray<Row>(tableRows, useHugePages);
			if (tableRows > 0)
				std::memcpy(copy->mappingTable[m].get(), mappingTable[m].get(), tableRows * sizeof(Row));
			if (isVQ) {
				copy->mappingIndex[m] = std::make_unique<uint16_t[]>(ShapeNum);
				std::memcpy(copy->mappingIndex[m].get(), mappingIndex[m].get(), ShapeNum * sizeof(uint16_t));
			}
		}
		std::memcpy(copy->feature_dwconv_weight, feature_dwconv_weight, sizeof(feature_dwconv_weight));
		std::memcpy(copy->feature_dwconv_bias, feature_dwconv_bias, sizeof(feature_dwconv_bias));
		std::memcpy(copy->buckets, buckets, sizeof(buckets));
		return copy;
	}
};

template <int FeatureDim> struct alignas(64) ValueSumType {
	static constexpr int NGroup = ValueGroupGrid;

	std::array<int32_t, FeatureDim> group[NGroup][NGroup];
	alignas(64) std::array<int8_t, ValueDim> small_value_feature;
	alignas(64) std::array<int8_t, ValueDim> large_value_feature;
	bool small_valid = false;
	bool large_valid = false;
};

static_assert(offsetof(ValueSumType<64>, group) % 64 == 0);
static_assert(offsetof(ValueSumType<64>, small_value_feature) % 64 == 0);
static_assert(offsetof(ValueSumType<64>, large_value_feature) % 64 == 0);
static_assert(offsetof(ValueSumType<96>, group) % 64 == 0);
static_assert(offsetof(ValueSumType<96>, small_value_feature) % 64 == 0);
static_assert(offsetof(ValueSumType<96>, large_value_feature) % 64 == 0);

struct OnePointChange {
	int8_t x;
	int8_t y;
	int16_t mappingIdx;
	int16_t oldMapIdx;
	int16_t newMapIdx;
	uint32_t oldRowIdx;
	uint32_t newRowIdx;
};

} // namespace Momoku::NNUE::mix10
