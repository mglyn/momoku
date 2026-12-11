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

#include "move.h"
#include "misc.h"
#include "nnue.h"
#include "search.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>

template <typename Comparator> void insertionSort(ExtMove* cur, ExtMove* end, Comparator comp) {

	for (ExtMove *sortedEnd = cur, *p = cur + 1; p < end; ++p) {
		ExtMove tmp = *p, *q;
		*p = *++sortedEnd;
		for (q = sortedEnd; q != cur && comp(*(q - 1), tmp); --q)
			*q = *(q - 1);
		*q = tmp;
	}
}

enum MoveStage {
	M_main_tt,
	M_main_init,
	M_main,

	M_VCF_tt,
	M_VCF_init,
	M_VCF,
};

namespace {

constexpr std::array<int, 8> LINE_DEFENCE_OFFSETS{-4, -3, -2, -1, 1, 2, 3, 4};

bool hasT4H3DefenceObligation(const Position& pos) {
	if (pos.cntMove() == 0)
		return false;

	const Piece us = pos.side_to_move(), opponent = ~us;
	const StateInfo& state = pos.st();
	return !state.cntT[T5][us] && !state.cntT[T5][opponent] && !state.cntT[TH4][us] && !state.cntT[TH4][opponent] &&
		   state.cntT[T4H3][opponent];
}

bool remainsCombinedWin(FType type) {
	return type == TDH3 || type >= T4H3;
}

// Find all five-completing empty squares on an opponent L_BLOCK_FOUR line through `attack`.
// Returns 1 for every standard block four (and >= 2 only for degenerate double-four
// patterns such as X_XXX_X classified as L_BLOCK_FOUR).
int findB4CompletionSquares(const Position& pos, Piece opponent, Square attack, int direction, Square out[8]) {
	const uint64_t code = pos.lineCode(attack, direction);
	const uint64_t oppCode = static_cast<uint64_t>(opponent) + 1ULL; // C_P1 = 1, C_P2 = 2
	uint32_t occ = 1U << 4; // `attack` itself sits at the 9-cell window centre (slot 4)
	for (int bit = 0; bit < 8; ++bit) {
		const int idx = bit < 4 ? bit : bit + 1;
		if (((code >> (2 * idx)) & 0b11ULL) == oppCode)
			occ |= 1U << idx;
	}

	int count = 0;
	for (int bit = 0; bit < 8; ++bit) {
		const int idx = bit < 4 ? bit : bit + 1;
		if (((code >> (2 * idx)) & 0b11ULL) != C_Empty)
			continue;
		const uint32_t m = occ | (1U << idx);
		if ((m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4)) != 0)
			out[count++] = Square(attack._sq + LINE_DEFENCE_OFFSETS[bit] * Direction4[direction]);
	}
	return count;
}

// Collect our own B3+ counter-defence squares along the 4 lines passing through
// the opponent's block-four completion square `b4Pos`. Playing any such square
// arms `b4Pos` into a counter-T4 (>= L_BLOCK_FOUR), so if the opponent executes
// T4H3, our forced reply at `b4Pos` creates an immediate counter-T5 on tempo.
template <typename Emit> void collectB3CounterDefences(const Position& pos, Piece us, Square b4Pos, Emit&& emit) {
	for (int d = 0; d < 4; ++d) {
		for (int step : {-1, 1}) {
			for (int dist = 1; dist <= 4; ++dist) {
				const Square sq(b4Pos._sq + step * dist * Direction4[d]);
				if (pos.notin(sq))
					break;
				const Piece piece = pos[sq];
				if (piece == us)
					continue;
				if (piece == Empty) {
					if (pos.linePattern(us, sq, d) >= Eval::L_THREE_GAPPED)
						emit(sq);
					continue;
				}
				break;
			}
		}
	}
}

// Collect exact defences against opponent T4H3 threats (matching Rapfi's
// findB4F3Defence contract):
//  - Returns false if every opponent T4H3 already has a unique five-completing
//    square `b4Pos` where `us` holds >= T4 (our forced reply at `b4Pos` already
//    creates a counter-T5, so direct defence is unnecessary and callers fall
//    back to full candidate generation).
//  - Otherwise returns true and emits direct defences, B3+ counter-defences
//    through each `b4Pos`, and own forcing counter-threats (>= T4).
template <typename Emit> bool collectT4H3Defence(const Position& pos, Emit&& emit) {
	const Piece us = pos.side_to_move(), opponent = ~us;
	const StateInfo& state = pos.st();
	std::bitset<BOARD_SIZE> emitted;
	bool hasUnneutralizedT4H3 = false;

	auto append = [&](Square square) {
		assert(!pos.notin(square) && pos[square] == Empty);
		if (!emitted.test(square._sq)) {
			emitted.set(square._sq);
			emit(square);
		}
	};

	for (int x = state.range.x1; x <= state.range.x2; ++x) {
		for (int y = state.range.y1; y <= state.range.y2; ++y) {
			const Square attack(x, y);
			if (pos[attack] != Empty || pos.type(opponent, attack) != T4H3)
				continue;

			std::array<Eval::LinePattern, 4> patterns{};
			int b4Dir = -1;
			Square b4Squares[8]{};
			int b4Count = 0;
			for (int direction = 0; direction < 4; ++direction) {
				patterns[direction] = pos.linePattern(opponent, attack, direction);
				if (Eval::lineThreat(patterns[direction]) == T4) {
					b4Dir = direction;
					b4Count = findB4CompletionSquares(pos, opponent, attack, direction, b4Squares);
				}
			}

			// If we already hold >= T4 at the opponent's unique five-completing
			// square, our forced reply counters with a T5 on tempo, neutralizing
			// this T4H3 without requiring direct defence.
			if (b4Count == 1 && pos.type(us, b4Squares[0]) >= T4)
				continue;

			hasUnneutralizedT4H3 = true;

			// Occupying the attack square always prevents the combined threat.
			append(attack);

			// Any own B3+ move along the 4 lines through `b4Pos` arms `b4Pos`
			// into a counter-T4 (covering B3, TH3, and TDH3 refutations).
			if (b4Count == 1)
				collectB3CounterDefences(pos, us, b4Squares[0], append);

			for (int direction = 0; direction < 4; ++direction) {
				const FType lineType = Eval::lineThreat(patterns[direction]);
				if (lineType != TH3 && lineType != T4)
					continue;

				// A mask bit guarantees this direction falls below TH3 after the
				// defender occupies it. Ignore the direction when another unchanged
				// line would still leave a double-three or four-three forced win.
				auto reduced = patterns;
				reduced[direction] = Eval::L_NONE;
				if (remainsCombinedWin(Eval::combine(reduced[0], reduced[1], reduced[2], reduced[3]).type()))
					continue;

				const uint8_t mask = Eval::lineDefenceMask(pos.lineCode(attack, direction), opponent);
				for (int bit = 0; bit < 8; ++bit) {
					if (mask & (1U << bit))
						append(Square(attack._sq + LINE_DEFENCE_OFFSETS[bit] * Direction4[direction]));
				}
				if (direction == b4Dir) {
					for (int i = 0; i < b4Count; ++i)
						append(b4Squares[i]);
				}
			}
		}
	}

	if (!hasUnneutralizedT4H3)
		return false;

	// A forcing counter-threat can answer on tempo and must not be pruned by
	// the direct-defence generator. This matches Momoku's VCF move contract.
	if (state.cntT[T4][us] || state.cntT[T4H3][us] || state.cntT[TH4][us] || state.cntT[T5][us]) {
		for (int x = state.range.x1; x <= state.range.x2; ++x) {
			for (int y = state.range.y1; y <= state.range.y2; ++y) {
				const Square square(x, y);
				if (pos[square] == Empty && pos.type(us, square) >= T4)
					append(square);
			}
		}
	}
	return true;
}

bool isT4H3Defence(const Position& pos, Square move) {
	bool found = false;
	if (!collectT4H3Defence(pos, [&](Square square) { found = found || square == move; }))
		return true;
	return found;
}

bool isValidMainTTMove(const Position& pos, Square move) {
	if (!move.is_ok() || pos[move] != Empty)
		return false;
	if (pos.cntMove() == 0)
		return move == Square(pos.gameSize() / 2, pos.gameSize() / 2);

	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	if (st.cntT[T5][us])
		return pos.type(us, move) == T5;
	if (st.cntT[T5][op])
		return pos.type(op, move) == T5;
	if (st.cntT[TH4][us])
		return pos.type(us, move) == TH4;
	if (st.cntT[TH4][op])
		return pos.type(us, move) >= T4 || pos.type(op, move) >= T4;
	if (st.cntT[T4H3][op])
		return isT4H3Defence(pos, move);
	return true;
}

bool isValidVCFTTMove(const Position& pos, Square move) {
	if (!move.is_ok() || pos[move] != Empty)
		return false;
	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	if (st.move == Square::NONE)
		return false;
	if (st.cntT[T5][us])
		return pos.type(us, move) == T5;
	if (st.cntT[T5][op])
		return pos.type(op, move) == T5;
	return pos.type(us, move) >= T4;
}

inline int scorePolicy(const Position& pos, Piece us, Square sq, const SearchParams* params) {
	if (!params || (params->policySelfWeight == 100 && params->policyOppWeight == 100))
		return pos.policyScore(us, sq);
	return pos.policyScore(us, sq, params->policySelfWeight, params->policyOppWeight);
}

} // namespace

MovePicker::MovePicker(PickerMod mod, const Position& pos, const MainHistory* mh, const CounterMoveHistory* ch,
					   Square ttMove, const SearchParams* params, Depth depth, const ContinuationHistory* c1,
					   const ContinuationHistory* c2)
	: pos(pos), mainHistory(mh), counterMoveHistory(ch), cont1History(c1), cont2History(c2), params(params),
	  searchDepth(depth), ttMove(ttMove), hasPolicy(false), curScore(0), curPolicyScore(0), cur(moves), end(moves) {

	stage = mod == P_main ? M_main_tt : M_VCF_tt;
	const bool ttValid = mod == P_main ? isValidMainTTMove(pos, ttMove) : isValidVCFTTMove(pos, ttMove);
	stage += !ttValid;
}

bool MovePicker::shouldUseNnuePolicy() const {
	if (!params || params->nnuePolicyWeight <= 0 || searchDepth < params->nnuePolicyMinDepth || !Nnue::enabled() ||
		pos.cntMove() == 0)
		return false;
	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	return !st.cntT[T5][us] && !st.cntT[T5][op] && !st.cntT[TH4][us];
}

Square MovePicker::nextMove() {
	auto cmp = [](const ExtMove& a, const ExtMove& b) { return a.val < b.val; };

	switch (stage) {

	case M_main_tt:
	case M_VCF_tt:

		stage++;

		return ttMove;

	case M_main_init:

		genMove();
		extraScore();
		// insertionSort(cur, end, cmp);

		stage++;
		[[fallthrough]];

	case M_main:

		if (cur < end) {
			std::swap(*std::max_element(cur, end, cmp), *cur);
			curScore = cur->val;
			curPolicyScore = cur->policyVal;
			return (*cur++).sq;
		}
		/*if (cur < end)
			return (*cur++).sq;*/

		return Square::NONE;

	case M_VCF_init:

		genVCFMove();

		stage++;
		[[fallthrough]];

	case M_VCF:

		// select best move and sort
		if (cur < end) {
			std::swap(*std::max_element(cur, end, cmp), *cur);
			return (*cur++).sq;
		}

		return Square::NONE;
	}

	assert(0);
	return Square::NONE;
}

void MovePicker::genMove() {

	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();

	[[unlikely]] if (pos.cntMove() == 0) { // first move
		if (Square sq(pos.gameSize() / 2, pos.gameSize() / 2); sq != ttMove)
			*end++ = ExtMove(sq);
	}

	else if (st.cntT[T5][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == T5 && pos[sq] == Empty && sq != ttMove)
					*end++ = ExtMove(sq);
			}
		}
	}

	else if (const int opponentT5Count = st.cntT[T5][op]; opponentT5Count) {
		const bool cachedT5 = pos.type(op, st.T5Square) == T5 && pos[st.T5Square] == Empty;
		bool scanForT5 = !cachedT5;

		if (cachedT5) {
			if (st.T5Square != ttMove)
				*end++ = ExtMove(st.T5Square);
			else
				// ttMove was already returned in M_main_tt. For the normal one-T5
				// contract there is nothing else to generate.
				scanForT5 = opponentT5Count > 1;
		}

		if (scanForT5) {
			for (int i = st.range.x1; i <= st.range.x2; i++) {
				for (int j = st.range.y1; j <= st.range.y2; j++) {
					if (Square sq(i, j); pos.type(op, sq) == T5 && pos[sq] == Empty && sq != ttMove) {
						*end++ = ExtMove(sq);
					}
				}
			}
		}
	}

	else if (st.cntT[TH4][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == TH4 && pos[sq] == Empty && sq != ttMove)
					*end++ = ExtMove(sq);
			}
		}
	}

	else if (st.cntT[TH4][op]) {
		const bool useNnue = shouldUseNnuePolicy();
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j);
					(pos.type(us, sq) >= T4 || pos.type(op, sq) >= T4) && pos[sq] == Empty && sq != ttMove) {
					*end++ = useNnue ? ExtMove(sq) : ExtMove(sq, scorePolicy(pos, us, sq, params));
				}
			}
		}
	}

	else {
		const bool useNnue = shouldUseNnuePolicy();
		bool restrictedT4H3 = false;
		if (st.cntT[T4H3][op]) {
			restrictedT4H3 = collectT4H3Defence(pos, [&](Square square) {
				if (square != ttMove)
					*end++ = useNnue ? ExtMove(square) : ExtMove(square, scorePolicy(pos, us, square, params));
			});
		}
		if (!restrictedT4H3) {
			const uint16_t* cols = pos.candCols();
			if (st.range.x1 <= st.range.x2 && st.range.y1 <= st.range.y2) {
				const uint32_t yMask = ((1U << (st.range.y2 - st.range.y1 + 1)) - 1U) << st.range.y1;
				for (int x = st.range.x1; x <= st.range.x2; ++x) {
					uint32_t bits = static_cast<uint32_t>(cols[x]) & yMask;
					while (bits) {
						const int y = std::countr_zero(bits);
						bits &= bits - 1;
						const Square sq(x, y);
						if (sq != ttMove)
							*end++ = useNnue ? ExtMove(sq) : ExtMove(sq, scorePolicy(pos, us, sq, params));
					}
				}
			}
		}
	}
}

void MovePicker::genVCFMove() {

	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();

	Square lastMove = st.move;

	[[unlikely]] if (lastMove == Square::NONE)
		return;

	else if (st.cntT[T5][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == T5 && pos[sq] == Empty && sq != ttMove)
					*end++ = ExtMove(sq);
			}
		}
	}

	else if (st.cntT[T5][op]) {
		assert(pos[st.T5Square] == Empty && pos.type(op, st.T5Square) == T5);
		if (st.T5Square != ttMove)
			*end++ = ExtMove(st.T5Square);
	}

	else {
		constexpr int len = arrLen(EXPAND_L4);
		for (int i = 0; i < len; i++) {
			if (Square sq{lastMove + EXPAND_L4[i]}; pos.type(us, sq) >= T4 && pos[sq] == Empty && sq != ttMove) {
				*end++ = ExtMove(sq, scorePolicy(pos, us, sq, params));
			}
		}
	}
}

void MovePicker::extraScore() {

	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();

	const int threatDiv = params ? std::max(1, params->historyThreatDiv) : 128;
	const int quietDiv = params ? std::max(1, params->historyQuietDiv) : 256;
	const int cmBonus = params ? params->counterMoveBonus : 20;
	const bool allowCounter = counterMoveHistory && !st.cntT[T5][op] && st.move != Square::NONE;
	std::pair<Square, FType> counterEntry{Square::NONE, TNone};
	if (allowCounter)
		counterEntry = (*counterMoveHistory)[op][st.move.moveIndex()];
	const auto* cont1Row =
		(cont1History && st.move != Square::NONE) ? (*cont1History)[us][st.move.moveIndex()].data() : nullptr;
	const Square prev2Move = pos.cntMove() >= 2 ? pos.prevst().move : Square::NONE;
	const auto* cont2Row =
		(cont2History && prev2Move != Square::NONE) ? (*cont2History)[us][prev2Move.moveIndex()].data() : nullptr;

	const int count = int(end - cur);
	float nnueLogits[MAX_MOVE];
	const bool useNnuePolicy = count > 0 && shouldUseNnuePolicy();
	hasPolicy = false;
	if (useNnuePolicy) {
		Square cands[MAX_MOVE];
		for (int i = 0; i < count; ++i)
			cands[i] = cur[i].sq;
		hasPolicy = Nnue::evaluatePolicy(pos, cands, count, nnueLogits);
	}

	for (int i = 0; i < count; ++i) {
		ExtMove* m = cur + i;
		const int rawPolicy = hasPolicy ? static_cast<int>(nnueLogits[i] * static_cast<float>(params->nnuePolicyWeight))
										: (useNnuePolicy ? scorePolicy(pos, us, m->sq, params) : int(m->val));
		m->policyVal = static_cast<int16_t>(std::clamp(rawPolicy, -30000, 30000));
		int score = rawPolicy;

		const bool isThreat = pos.type(us, m->sq) >= TH3;
		const int hDiv = isThreat ? threatDiv : quietDiv;
		if (mainHistory)
			score += (*mainHistory)[us][m->sq][isThreat ? HIST_THREAT : HIST_QUIET] / hDiv;
		if (cont1Row)
			score += cont1Row[m->sq.moveIndex()] / hDiv;
		if (cont2Row)
			score += cont2Row[m->sq.moveIndex()] / hDiv;

		if (allowCounter && counterEntry.first == m->sq && counterEntry.second <= pos.type(us, m->sq))
			score += cmBonus;

		m->val = static_cast<int16_t>(std::clamp(score, -30000, 30000));
	}
}

std::vector<Square> genRootMove(const Position& pos) { //?????

	std::vector<Square> moves;
	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();

	if (pos.cntMove() == 0) { // first move
		moves.push_back(Square(pos.gameSize() / 2, pos.gameSize() / 2));
	}

	else if (st.cntT[T5][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == T5 && pos[sq] == Empty)
					moves.push_back(sq);
			}
		}
	}

	else if (st.cntT[T5][op]) {
		if (pos[st.T5Square] == Empty && pos.type(op, st.T5Square) == T5)
			moves.push_back(st.T5Square);
		else {
			for (int i = st.range.x1; i <= st.range.x2; i++) {
				for (int j = st.range.y1; j <= st.range.y2; j++) {
					if (Square sq(i, j); pos.type(op, sq) == T5 && pos[sq] == Empty)
						moves.push_back(sq);
				}
			}
		}
	}

	else if (st.cntT[TH4][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == TH4 && pos[sq] == Empty)
					moves.push_back(sq);
			}
		}
	}

	else if (st.cntT[TH4][op]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); (pos.type(us, sq) >= T4 || pos.type(op, sq) >= T4) && pos[sq] == Empty)
					moves.push_back(sq);
			}
		}
	}

	else {
		bool restrictedT4H3 = false;
		if (st.cntT[T4H3][op])
			restrictedT4H3 = collectT4H3Defence(pos, [&](Square square) { moves.push_back(square); });
		if (!restrictedT4H3) {
			for (int i = st.range.x1; i <= st.range.x2; i++) {
				for (int j = st.range.y1; j <= st.range.y2; j++) {
					if (Square sq(i, j); pos.cand(sq) && pos[sq] == Empty)
						moves.push_back(sq);
				}
			}
		}
	}

	return moves;
}

std::vector<Square> genT4H3Defence(const Position& pos) {
	std::vector<Square> moves;
	if (hasT4H3DefenceObligation(pos)) {
		if (!collectT4H3Defence(pos, [&](Square square) { moves.push_back(square); }))
			moves.clear();
	}
	return moves;
}
