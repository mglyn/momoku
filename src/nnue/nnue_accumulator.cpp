/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2022  Rapfi developers
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "nnue_accumulator.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <numeric>

namespace Momoku::NNUE {

namespace {
void initLineIndexTable(std::array<uint32_t, 4>* indexTable) {
	constexpr int length = 11; // length of line shape
	constexpr int half = length / 2;

	auto get_border_encoding = [=](int left, int right) -> uint32_t {
		assert(0 <= left && left <= half);
		assert(0 <= right && right <= half);

		if (left == half && right == half)
			return 0;
		else if (right == half) {
			uint32_t code = 2 * Power3[length];
			int left_dist = half - left;
			for (int i = 1; i < left_dist; i++)
				code += 1 * Power3[length - i];
			return code;
		} else {
			uint32_t code = 1 * Power3[length];
			int left_dist = half - left;
			int right_dist = half - right;
			int right_twos = std::min(left_dist, right_dist);
			int left_twos = std::min(left_dist, right_dist - 1);

			for (int i = 0; i < right_twos; i++)
				code += 2 * Power3[i];
			for (int i = 0; i < left_twos; i++)
				code += 2 * Power3[length - 1 - i];

			for (int i = right_twos; i < right_dist - 1; i++)
				code += 1 * Power3[i];
			for (int i = left_twos; i < left_dist - 1; i++)
				code += 1 * Power3[length - 1 - i];

			return code;
		}
	};

	for (int y = 0; y < BoardDim; y++)
		for (int x = 0; x < BoardDim; x++) {
			auto& idxs = indexTable[y * BoardDim + x];
			int distx0 = std::min(x, half);
			int distx1 = std::min(BoardDim - 1 - x, half);
			int disty0 = std::min(y, half);
			int disty1 = std::min(BoardDim - 1 - y, half);

			idxs[0] = get_border_encoding(distx0, distx1);
			idxs[1] = get_border_encoding(disty0, disty1);
			idxs[2] = get_border_encoding(std::min(distx0, disty1), std::min(distx1, disty0));
			idxs[3] = get_border_encoding(std::min(distx0, disty0), std::min(distx1, disty1));

			assert(idxs[0] < ShapeNum);
			assert(idxs[1] < ShapeNum);
			assert(idxs[2] < ShapeNum);
			assert(idxs[3] < ShapeNum);
		}
}
} // namespace

/// Init the line-shape codes of all cells for an empty board (version 0).
void Accumulator::initIndexTable() {
	initLineIndexTable(indexTable);
}

Accumulator::Accumulator(const Weight& w) {
	init(w);
}

void Accumulator::init(const Weight& w) {
	currentVersion = 0;
	versionChangeNumTable[0] = {cells, outerCells};
	std::iota(versionInnerIndexTable, versionInnerIndexTable + cells, 0);
	std::iota(versionOuterIndexTable, versionOuterIndexTable + outerCells, 0);
	initIndexTable();
	std::memset(deltaConv, 0, sizeof(deltaConv));
	backend::accumInit(w, indexTable, mapSum, mapConv, valueSumTable[0]);
}

void Accumulator::move(const Weight& w, int pieceColor, int x, int y) {
	assert(pieceColor == 0 || pieceColor == 1);

	// Copy version info to the next ply.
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
	// Placing a stone replaces all four directional shapes at (x, y), so the new
	// feature sum is built directly from the four replacement codebook rows
	// without looking up or subtracting the old center codebook rows.
	const int centerInnerIdx = boardSize * y + x;
	const int centerOldIdx = versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx];
	const int centerNewIdx = newMapIdx++;
	uint32_t centerNewShapes[4];
	indexTable[centerNewIdx] = indexTable[centerOldIdx];
	for (int dir = 0; dir < 4; dir++) {
		const uint32_t oldShape = indexTable[centerOldIdx][dir];
		const uint32_t newShape = oldShape + dPower3 * Power3[5];
		assert(newShape < ShapeNum);
		indexTable[centerNewIdx][dir] = newShape;
		centerNewShapes[dir] = newShape;
		prefetchLine(&w.mapping_index[dir / 2][newShape]);
	}
	versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx] = centerNewIdx;

	struct RayShape {
		uint32_t oldShape;
		uint32_t newShape;
	} rayShapes[4 * 10];

	// Interleave the four ray directions by distance to reduce overlapping 3x3
	// deltaConv patches and valueSum groups between consecutive updates.
	for (int dist = -RayRadius; dist <= RayRadius; dist++) {
		if (dist == 0)
			continue;
		for (int dir = 0; dir < 4; dir++) {
			const int mappingIdx = dir / 2; // 0,1 -> 0; 2,3 -> 1
			const int xi = x + dist * DX[dir];
			const int yi = y + dist * DY[dir];

			// Branchless bounds check: xi < 0 || xi >= boardSize || yi < 0 || yi >= boardSize
			if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
				continue;

			const int innerIdx = boardSize * yi + xi;
			const int oldIdx = versionInnerIndexTable[innerVersionIdxBase + innerIdx];
			const uint32_t oldShape = indexTable[oldIdx][dir];
			indexTable[newMapIdx] = indexTable[oldIdx];
			const uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * Power3[dist + RayRadius];
			assert(newShape < ShapeNum);

			prefetchLine(&w.mapping_index[mappingIdx][oldShape]);
			prefetchLine(&w.mapping_index[mappingIdx][newShape]);

			versionInnerIndexTable[innerVersionIdxBase + innerIdx] = newMapIdx;
			rayShapes[changeCount] = {oldShape, newShape};
			OnePointChange& c = changeTable[changeCount++];
			c.x = static_cast<int8_t>(xi);
			c.y = static_cast<int8_t>(yi);
			c.mappingIdx = static_cast<int16_t>(mappingIdx);
			c.oldMapIdx = static_cast<int16_t>(oldIdx);
			c.newMapIdx = static_cast<int16_t>(newMapIdx++);
		}
	}
	uint16_t centerNewCb[4];
	for (int dir = 0; dir < 4; dir++)
		centerNewCb[dir] = w.mapping_index[dir / 2][centerNewShapes[dir]];
	for (int i = 0; i < changeCount; i++) {
		OnePointChange& c = changeTable[i];
		c.oldCodebookIdx = w.mapping_index[c.mappingIdx][rayShapes[i].oldShape];
		c.newCodebookIdx = w.mapping_index[c.mappingIdx][rayShapes[i].newShape];
	}

	auto& valueSumOld = valueSumTable[currentVersion];
	auto& valueSumNew = valueSumTable[currentVersion + 1];

	backend::accumApplyChanges(w, x, y, centerOldIdx, centerNewIdx, centerNewCb, changeTable, changeCount, mapSum,
							   deltaConv, valueSumOld, valueSumNew);

	const int newMapConvIdx =
		backend::accumCommitGroups(centerInnerIdx, changeNum.outer, versionOuterIndexTable + outerVersionIdxBasePrev,
								   versionOuterIndexTable + outerVersionIdxBase, mapConv, deltaConv, valueSumNew);

	currentVersion++;
	versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), uint16_t(newMapConvIdx)};
}

Mix10Accumulator::Mix10Accumulator(const Mix10Weight& w) {
	init(w);
}

Mix10Accumulator::Mix10Accumulator(const Mix10StarWeight& w) {
	init(w);
}

void Mix10Accumulator::initTrunk(const Mix10TrunkView& trunk) {
	currentVersion = 0;
	versionChangeNumTable[0] = {cells, outerCells};
	std::iota(versionInnerIndexTable, versionInnerIndexTable + cells, 0);
	std::iota(versionOuterIndexTable, versionOuterIndexTable + outerCells, 0);
	initLineIndexTable(indexTable);
	std::memset(deltaConv, 0, sizeof(deltaConv));
	headCache[0].valid = false;
	headCache[0].weight = nullptr;
	backend::mix10AccumInit(trunk, indexTable, mapSum, mapConv, valueSumTable[0]);
}

void Mix10Accumulator::init(const Mix10Weight& w) {
	initTrunk(mix10TrunkView(w));
}

void Mix10Accumulator::init(const Mix10StarWeight& w) {
	initTrunk(mix10TrunkView(w));
}

void Mix10Accumulator::moveTrunk(const Mix10TrunkView& trunk, int pieceColor, int x, int y) {
	assert(pieceColor == 0 || pieceColor == 1);

	const int innerVersionIdxBasePrev = currentVersion * cells;
	const int outerVersionIdxBasePrev = currentVersion * outerCells;
	const int innerVersionIdxBase = innerVersionIdxBasePrev + cells;
	const int outerVersionIdxBase = outerVersionIdxBasePrev + outerCells;
	const ChangeNum changeNum = versionChangeNumTable[currentVersion];
	std::copy_n(versionInnerIndexTable + innerVersionIdxBasePrev, cells, versionInnerIndexTable + innerVersionIdxBase);
	std::copy_n(versionOuterIndexTable + outerVersionIdxBasePrev, outerCells,
				versionOuterIndexTable + outerVersionIdxBase);

	Mix10OnePointChange changeTable[4 * 10];
	int changeCount = 0;
	const int dPower3 = pieceColor + 1;
	const int boardSizeSub1 = boardSize - 1;
	int newMapIdx = changeNum.inner;

	// Direct 4-direction replacement at center cell (x, y).
	const int centerInnerIdx = boardSize * y + x;
	const int centerOldIdx = versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx];
	const int centerNewIdx = newMapIdx++;
	uint32_t centerNewShapes[4];
	indexTable[centerNewIdx] = indexTable[centerOldIdx];
	for (int dir = 0; dir < 4; dir++) {
		const uint32_t oldShape = indexTable[centerOldIdx][dir];
		const uint32_t newShape = oldShape + dPower3 * Power3[5];
		assert(newShape < ShapeNum);
		indexTable[centerNewIdx][dir] = newShape;
		centerNewShapes[dir] = newShape;
		prefetchFeature(trunk.mapping[dir / 2][newShape]);
	}
	versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx] = static_cast<uint16_t>(centerNewIdx);

	// Interleave the four ray directions by distance to reduce overlapping 3x3
	// deltaConv patches and valueSum groups between consecutive updates.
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

			if (changeCount < 4) {
				prefetchFeature(trunk.mapping[mappingIdx][oldShape]);
				prefetchFeature(trunk.mapping[mappingIdx][newShape]);
			}

			versionInnerIndexTable[innerVersionIdxBase + innerIdx] = static_cast<uint16_t>(newMapIdx);
			Mix10OnePointChange& c = changeTable[changeCount++];
			c.x = static_cast<int8_t>(xi);
			c.y = static_cast<int8_t>(yi);
			c.mappingIdx = static_cast<int16_t>(mappingIdx);
			c.oldMapIdx = static_cast<int16_t>(oldIdx);
			c.newMapIdx = static_cast<int16_t>(newMapIdx++);
			c.oldShape = oldShape;
			c.newShape = newShape;
		}
	}

	auto& valueSumOld = valueSumTable[currentVersion];
	auto& valueSumNew = valueSumTable[currentVersion + 1];

	backend::mix10AccumApplyChanges(trunk, x, y, centerOldIdx, centerNewIdx, centerNewShapes, changeTable, changeCount,
									mapSum, deltaConv, valueSumOld, valueSumNew);

	const int newMapConvIdx =
		backend::accumCommitGroups(centerInnerIdx, changeNum.outer, versionOuterIndexTable + outerVersionIdxBasePrev,
								   versionOuterIndexTable + outerVersionIdxBase, mapConv, deltaConv, valueSumNew);

	currentVersion++;
	versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), uint16_t(newMapConvIdx)};
	headCache[currentVersion].valid = false;
	headCache[currentVersion].weight = nullptr;
}

void Mix10Accumulator::move(const Mix10Weight& w, int pieceColor, int x, int y) {
	moveTrunk(mix10TrunkView(w), pieceColor, x, y);
}

void Mix10Accumulator::move(const Mix10StarWeight& w, int pieceColor, int x, int y) {
	moveTrunk(mix10TrunkView(w), pieceColor, x, y);
}

} // namespace Momoku::NNUE
