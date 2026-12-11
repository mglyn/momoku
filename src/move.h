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

#ifndef MOVE
#define MOVE

#include <vector>

#include "common.h"
#include "history.h"
#include "position.h"
#include "search_params.h"

enum PickerMod {
	P_main,
	P_VCF,
};

struct ExtMove {
	Square sq = Square::NONE;
	int16_t val = 0;
	int16_t policyVal = 0;
	ExtMove() = default;
	ExtMove(Square sq) : sq(sq), val(0), policyVal(0) {};
	ExtMove(Square sq, int val)
		: sq(sq), val(static_cast<int16_t>(std::clamp(val, -30000, 30000))),
		  policyVal(static_cast<int16_t>(std::clamp(val, -30000, 30000))) {}
};
static_assert(sizeof(ExtMove) == 8, "ExtMove must stay 8 bytes");

class MovePicker {
	const Position& pos;
	const MainHistory* mainHistory;
	const CounterMoveHistory* counterMoveHistory;
	const ContinuationHistory* cont1History;
	const ContinuationHistory* cont2History;
	const SearchParams* params;
	Depth searchDepth;

	Square ttMove;
	int stage;
	bool hasPolicy;
	int16_t curScore;
	int16_t curPolicyScore;
	ExtMove moves[MAX_MOVE];
	ExtMove *cur, *end;

	bool shouldUseNnuePolicy() const;
	void genMove();
	void extraScore();
	void genVCFMove();

  public:
	MovePicker(PickerMod mod, const Position& pos, const MainHistory* mh, const CounterMoveHistory* ch, Square ttMove,
			   const SearchParams* params = nullptr, Depth depth = 0, const ContinuationHistory* c1 = nullptr,
			   const ContinuationHistory* c2 = nullptr);

	Square nextMove();
	bool hasPolicyScore() const {
		return hasPolicy;
	}
	int curMoveScore() const {
		return curScore;
	}
	int curMovePolicyScore() const {
		return curPolicyScore;
	}
};

std::vector<Square> genRootMove(const Position& pos);
std::vector<Square> genT4H3Defence(const Position& pos);
#endif
