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

#include <type_traits>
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
	ExtMove() = default;
	ExtMove(Square sq) : sq(sq), val(0) {};
	ExtMove(Square sq, int val) : sq(sq), val(static_cast<int16_t>(std::clamp(val, -30000, 30000))) {}
};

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
	bool wideRange;
	bool wideExpanded;
	bool usedCompactCandidates;
	int16_t curScore;
	int curIdx;
	int endIdx;

	// Structure-of-Arrays without default zero-initialization:
	//   1) Previously, `ExtMove` default-initialized every slot (`sq = NONE`, `val = 0`),
	//      forcing a 1,808 B `rep stos` zero-fill on every search/qsearch entry even on
	//      TT cutoffs, RFP cutoffs, stand-pat exits, and forced opT5 replies.
	//   2) Packing `int16_t` scores contiguously (2 B/move vs 8 B/move) lets the compiler
	//      auto-vectorize max selection over `moveVals`.
	// Only entries in `[curIdx, endIdx)` are valid.
	static_assert(std::is_trivially_default_constructible_v<Square>,
				  "Square must remain trivially default-constructible to avoid per-node zero-fill");
	alignas(32) int16_t moveVals[MAX_MOVE];
	Square moveSqs[MAX_MOVE];
	float polTopGap = 0.0f;
	Square polTop1Sq = Square::NONE;
	bool curIsTop1 = false;

	static int16_t clampMoveScore(int score) {
		return static_cast<int16_t>(std::clamp(score, -30000, 30000));
	}
	void pushMove(Square sq, int16_t val = 0) {
		moveSqs[endIdx] = sq;
		moveVals[endIdx++] = val;
	}
	// Used only when `extraScore()` will immediately overwrite `moveVals` (NNUE policy path).
	void pushUnscoredMove(Square sq) {
		moveSqs[endIdx++] = sq;
	}
	Square popBestMove(int16_t* outScore = nullptr);

	bool shouldUseNnuePolicy() const;
	void genMove();
	void extraScore();
	void genVCFMove();

  public:
	MovePicker(PickerMod mod, const Position& pos, const MainHistory* mh, const CounterMoveHistory* ch, Square ttMove,
			   const SearchParams* params = nullptr, Depth depth = 0, const ContinuationHistory* c1 = nullptr,
			   const ContinuationHistory* c2 = nullptr, bool wideRange = false);

	Square nextMove();
	// Lazily expand the disjoint SQUARE3_LINE4 \ SQUARE2_LINE3 remainder after
	// compact candidates are exhausted (used on losing-defense fallback nodes).
	bool tryExpandWide();
	bool hasPolicyScore() const {
		return hasPolicy;
	}
	int curMoveScore() const {
		return curScore;
	}
	float policyTopGap() const {
		return polTopGap;
	}
	bool isPolicyTop1() const {
		return curIsTop1;
	}
};

std::vector<Square> genRootMove(const Position& pos);
std::vector<Square> genT4H3Defence(const Position& pos);
#endif
