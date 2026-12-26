// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "accumulator.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <numeric>

namespace Momoku::NNUE::mix10 {

template <int FeatureDim> Accumulator<FeatureDim>::Accumulator(const Weight<FeatureDim>& w) {
	versionChangeNumTable[0] = {cells, outerCells};
	std::iota(versionInnerIndexTable, versionInnerIndexTable + cells, uint16_t(0));
	std::iota(versionOuterIndexTable, versionOuterIndexTable + outerCells, uint16_t(0));
	initEmptyLineIndexTable(indexTable);
	std::memset(deltaConv, 0, sizeof(deltaConv));
	backend::mix10AccumInit<FeatureDim>(w, indexTable, mapSum, mapConv, valueSumTable[0]);
}

template <int FeatureDim>
void Accumulator<FeatureDim>::move(const Weight<FeatureDim>& w, int pieceColor, int x, int y) {
	assert(pieceColor == 0 || pieceColor == 1);

	const int innerVersionIdxBasePrev = currentVersion * cells;
	const int outerVersionIdxBasePrev = currentVersion * outerCells;
	const int innerVersionIdxBase = innerVersionIdxBasePrev + cells;
	const int outerVersionIdxBase = outerVersionIdxBasePrev + outerCells;
	const ChangeNum changeNum = versionChangeNumTable[currentVersion];
	std::copy_n(versionInnerIndexTable + innerVersionIdxBasePrev, cells, versionInnerIndexTable + innerVersionIdxBase);
	std::copy_n(versionOuterIndexTable + outerVersionIdxBasePrev, outerCells,
				versionOuterIndexTable + outerVersionIdxBase);

	OnePointChange changeTable[4 * 10];
	int changeCount = 0;
	const int dPower3 = pieceColor + 1;
	const int boardSizeSub1 = boardSize - 1;
	int newMapIdx = changeNum.inner;

	// Update center cell (x, y) once across all 4 directions.
	const int centerInnerIdx = boardSize * y + x;
	const int centerOldIdx = versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx];
	const int centerNewIdx = newMapIdx++;
	uint32_t centerOldRow[4];
	uint32_t centerNewRow[4];
	indexTable[centerNewIdx] = indexTable[centerOldIdx];
	for (int dir = 0; dir < 4; dir++) {
		const uint32_t oldShape = indexTable[centerOldIdx][dir];
		const uint32_t newShape = oldShape + dPower3 * Power3[5];
		assert(newShape < ShapeNum);
		indexTable[centerNewIdx][dir] = newShape;
		const int mappingIdx = dir / 2;
		centerOldRow[dir] = w.rowIndex(mappingIdx, oldShape);
		centerNewRow[dir] = w.rowIndex(mappingIdx, newShape);
	}
	versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx] = static_cast<uint16_t>(centerNewIdx);

	struct RayShape {
		uint32_t oldShape;
		uint32_t newShape;
	} rayShapes[4 * 10];

	for (int dist = -RayRadius; dist <= RayRadius; dist++) {
		if (dist == 0)
			continue;
		for (int dir = 0; dir < 4; dir++) {
			const int mappingIdx = dir / 2;
			const int xi = x + dist * DX[dir];
			const int yi = y + dist * DY[dir];

			if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
				continue;

			const int innerIdx = boardSize * yi + xi;
			const int oldIdx = versionInnerIndexTable[innerVersionIdxBase + innerIdx];
			const uint32_t oldShape = indexTable[oldIdx][dir];
			indexTable[newMapIdx] = indexTable[oldIdx];
			const uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * Power3[dist + RayRadius];
			assert(newShape < ShapeNum);

			if (w.isVQ) {
				prefetchLine(&w.mappingIndex[mappingIdx][oldShape]);
				prefetchLine(&w.mappingIndex[mappingIdx][newShape]);
			} else {
				prefetchFeatureRows<FeatureDim>(w.rowPtr(mappingIdx, oldShape));
				prefetchFeatureRows<FeatureDim>(w.rowPtr(mappingIdx, newShape));
			}

			versionInnerIndexTable[innerVersionIdxBase + innerIdx] = static_cast<uint16_t>(newMapIdx);
			rayShapes[changeCount] = {oldShape, newShape};
			OnePointChange& c = changeTable[changeCount++];
			c.x = static_cast<int8_t>(xi);
			c.y = static_cast<int8_t>(yi);
			c.mappingIdx = static_cast<int16_t>(mappingIdx);
			c.oldMapIdx = static_cast<int16_t>(oldIdx);
			c.newMapIdx = static_cast<int16_t>(newMapIdx++);
		}
	}

	if (w.isVQ) {
		for (int i = 0; i < changeCount; i++) {
			OnePointChange& c = changeTable[i];
			c.oldRowIdx = w.mappingIndex[c.mappingIdx][rayShapes[i].oldShape];
			c.newRowIdx = w.mappingIndex[c.mappingIdx][rayShapes[i].newShape];
		}
	} else {
		for (int i = 0; i < changeCount; i++) {
			OnePointChange& c = changeTable[i];
			c.oldRowIdx = rayShapes[i].oldShape;
			c.newRowIdx = rayShapes[i].newShape;
		}
	}

	auto& valueSumOld = valueSumTable[currentVersion];
	auto& valueSumNew = valueSumTable[currentVersion + 1];

	backend::mix10AccumApplyChanges<FeatureDim>(w, x, y, centerOldIdx, centerNewIdx, centerOldRow, centerNewRow,
												changeTable, changeCount, mapSum, deltaConv, valueSumOld, valueSumNew);

	const int newMapConvIdx = backend::mix10AccumCommitGroups<FeatureDim>(
		centerInnerIdx, changeNum.outer, versionOuterIndexTable + outerVersionIdxBasePrev,
		versionOuterIndexTable + outerVersionIdxBase, mapConv, deltaConv, valueSumNew);

	currentVersion++;
	versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), uint16_t(newMapConvIdx)};
}

template <int FeatureDim>
std::tuple<float, float, float> Accumulator<FeatureDim>::evaluateValue(const Weight<FeatureDim>& w, EvalTier tier) {
	if (tier == EvalTier::Small)
		return backend::mix10EvalValueSmall<FeatureDim>(valueSumTable[currentVersion], w.buckets[0]);
	return backend::mix10EvalValueLarge<FeatureDim>(valueSumTable[currentVersion], w.buckets[0]);
}

template <int FeatureDim>
void Accumulator<FeatureDim>::evaluatePolicy(const Weight<FeatureDim>& w, const int* candidates, int count,
											 float* scores, EvalTier tier) {
	const uint16_t* curOuterTbl = versionOuterIndexTable + currentVersion * outerCells;
	if (tier == EvalTier::Small) {
		backend::mix10EvalPolicySmall<FeatureDim>(valueSumTable[currentVersion], w.buckets[0], mapConv, curOuterTbl,
												  candidates, count, scores);
	} else {
		backend::mix10EvalPolicyLarge<FeatureDim>(valueSumTable[currentVersion], w.buckets[0], mapConv, curOuterTbl,
												  candidates, count, scores);
	}
}

template class Accumulator<64>;
template class Accumulator<96>;

} // namespace Momoku::NNUE::mix10
