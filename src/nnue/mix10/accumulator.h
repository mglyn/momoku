// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include "../backend.h"
#include "network.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <tuple>

namespace Momoku::NNUE::mix10 {

// Versioned incremental accumulator for Mix10 / Mix10VQ / Mix10VQDictionary.
// Shares the same 4-ray + 3x3 depthwise-conv incremental update geometry as
// Mix9sVQ, while caching both small_value_feature and large_value_feature per
// ply so tiered Value/Policy queries avoid recomputing the shared heads.
template <int FeatureDim> class Accumulator {
  public:
	explicit Accumulator(const Weight<FeatureDim>& w);
	void move(const Weight<FeatureDim>& w, int pieceColor, int x, int y);
	void undo() {
		assert(currentVersion > 0);
		--currentVersion;
	}
	std::tuple<float, float, float> evaluateValue(const Weight<FeatureDim>& w, EvalTier tier = EvalTier::Large);
	void evaluatePolicy(const Weight<FeatureDim>& w, const int* candidates, int count, float* scores,
						EvalTier tier = EvalTier::Large);

  private:
	static constexpr int boardSize = BoardDim;
	static constexpr int outerBoardSize = OuterBoardDim;
	static constexpr int cells = BoardCells;
	static constexpr int outerCells = OuterCells;
	struct ChangeNum {
		uint16_t inner, outer;
	};

	int currentVersion = 0;
	ChangeNum versionChangeNumTable[cells + 1];
	uint16_t versionInnerIndexTable[(cells + 1) * cells];
	uint16_t versionOuterIndexTable[(cells + 1) * outerCells];
	std::array<uint32_t, 4> indexTable[7646];
	alignas(64) std::array<int16_t, FeatureDim> mapSum[7646];
	alignas(64) std::array<int16_t, FeatDWConvDim> mapConv[23699];
	ValueSumType<FeatureDim> valueSumTable[cells + 1];
	alignas(64) std::array<int16_t, FeatDWConvDim> deltaConv[outerCells];
};

extern template class Accumulator<64>;
extern template class Accumulator<96>;

} // namespace Momoku::NNUE::mix10
