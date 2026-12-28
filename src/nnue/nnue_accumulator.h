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

#pragma once

#include "backend.h"
#include "network.h"

#include <array>
#include <cassert>

namespace Momoku::NNUE {

/// Power3[i] = 3^i, used to compose base-3 line-shape codes.
inline constexpr auto Power3 = []() {
	auto pow3 = std::array<int, 16>{};
	for (size_t i = 0; i < pow3.size(); i++)
		pow3[i] = i ? 3 * pow3[i - 1] : 1;
	return pow3;
}();

/// Direction steps of the four update lines (right, down, up-right, down-right).
inline constexpr int DX[4] = {1, 0, 1, 1};
inline constexpr int DY[4] = {0, 1, -1, 1};

// Each version stores row indices. A move appends changed rows, so undo only
// rewinds the version. Capacities are Rapfi's bounds for a full 15x15 board.
class Accumulator {
  public:
	Accumulator() = default;
	explicit Accumulator(const Weight& w);
	void init(const Weight& w);
	void move(const Weight& w, int pieceColor, int x, int y);
	void undo() {
		assert(currentVersion > 0);
		--currentVersion;
	}
	std::tuple<float, float, float> evaluateValue(const Weight& w) const;
	void evaluatePolicy(const Weight& w, const int* candidates, int count, float* scores) const;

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
	ValueSumType valueSumTable[cells + 1];
	alignas(64) std::array<int16_t, FeatDWConvDim> deltaConv[outerCells];

	void initIndexTable();
};

class Mix10Accumulator {
  public:
	Mix10Accumulator() = default;
	explicit Mix10Accumulator(const Mix10Weight& w);
	explicit Mix10Accumulator(const Mix10StarWeight& w);
	void init(const Mix10Weight& w);
	void init(const Mix10StarWeight& w);
	void move(const Mix10Weight& w, int pieceColor, int x, int y);
	void move(const Mix10StarWeight& w, int pieceColor, int x, int y);
	void undo() {
		assert(currentVersion > 0);
		--currentVersion;
	}
	int version() const noexcept {
		return currentVersion;
	}
	std::tuple<float, float, float> evaluateValue(const Mix10Weight& w) const;
	std::array<float, 4> evaluateValueWithGauge(const Mix10Weight& w) const;
	void evaluatePolicy(const Mix10Weight& w, const int* candidates, int count, float* scores,
						int ttCandidate = -1) const;
	std::tuple<float, float, float> evaluateValue(const Mix10StarWeight& w) const;
	std::array<float, 4> evaluateValueWithGauge(const Mix10StarWeight& w) const;
	void evaluatePolicy(const Mix10StarWeight& w, const int* candidates, int count, float* scores,
						int ttCandidate = -1) const;

  private:
	static constexpr int boardSize = BoardDim;
	static constexpr int outerBoardSize = OuterBoardDim;
	static constexpr int cells = BoardCells;
	static constexpr int outerCells = OuterCells;
	struct ChangeNum {
		uint16_t inner, outer;
	};
	struct alignas(64) HeadCache {
		alignas(64) int8_t largeFeature[ValueDim];
		alignas(16) int32_t valueL3[4];
		const void* weight = nullptr;
		bool valid = false;
	};

	void initTrunk(const Mix10TrunkView& trunk);
	void moveTrunk(const Mix10TrunkView& trunk, int pieceColor, int x, int y);
	const HeadCache& ensureLargeHead(const Mix10Weight& w) const;
	const HeadCache& ensureStarLargeHead(const Mix10StarWeight& w) const;

	int currentVersion = 0;
	ChangeNum versionChangeNumTable[cells + 1];
	uint16_t versionInnerIndexTable[(cells + 1) * cells];
	uint16_t versionOuterIndexTable[(cells + 1) * outerCells];
	std::array<uint32_t, 4> indexTable[7646];
	alignas(64) std::array<int16_t, FeatureDim> mapSum[7646];
	alignas(64) std::array<int16_t, FeatDWConvDim> mapConv[23699];
	ValueSumType valueSumTable[cells + 1];
	mutable HeadCache headCache[cells + 1];
	alignas(64) std::array<int16_t, FeatDWConvDim> deltaConv[outerCells];
};

} // namespace Momoku::NNUE
