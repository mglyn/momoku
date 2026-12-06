// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.
//
// Momoku is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3 of the License.
//
// Momoku is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Momoku. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include "position.h"

#include <vector>

// Swap1 opening rule helpers modeled on Rapfi's Opening module:
//   - ply 0: play the canonical 15x15 Freestyle Swap1 equilibrium square (c, 1) = (7, 1).
//   - ply 1: expand border/corner root candidates so White can refute edge openings
//            (e.g. (0, 0)) instead of being trapped inside CAND_RANGE = 2.
//   - ply 1 (when swapable): swap if White's best searched evaluation is negative.
namespace Opening {

constexpr bool isNearBorder(int boardSize, Square sq, int dist) {
	const int x = sq.x();
	const int y = sq.y();
	const int hi = boardSize - 1 - dist;
	return x <= dist || y <= dist || x >= hi || y >= hi;
}

inline Square swap1BalanceMove(int boardSize) {
	const int c = boardSize / 2;
	if (boardSize >= 13)
		return Square(c, 1);
	return Square(c, c);
}

inline bool shouldSwap1(const Position& pos, Value bestValue) {
	return pos.cntMove() == 1 && is_valid(bestValue) && bestValue < VALUE_ZERO;
}

inline void expandSwap1Candidates(Position& pos, const std::vector<Square>& seq) {
	const int boardSize = pos.gameSize();
	const Square center(boardSize / 2, boardSize / 2);
	for (Square sq : seq) {
		if (isNearBorder(boardSize, sq, 0)) {
			pos.expand_candidate(sq, 4);
			pos.expand_candidate(center, 1);
		} else if (isNearBorder(boardSize, sq, 2)) {
			pos.expand_candidate(sq, 3);
		} else {
			break;
		}
	}
}

} // namespace Opening
