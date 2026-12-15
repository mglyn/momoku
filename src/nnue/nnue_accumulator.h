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

// Each version stores row indices. A move appends changed rows, so undo only
// rewinds the version. Capacities are Rapfi's bounds for a full 15x15 board.
class Accumulator {
  public:
	explicit Accumulator(const Weight& w);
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

} // namespace Momoku::NNUE
