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
	return !state.cntT[T5][us] && !state.cntT[T5][opponent] && !pos.effectiveTH4Count(us) &&
		   !pos.effectiveTH4Count(opponent) && pos.hasAnyT4H3Candidate(opponent);
}

bool remainsCombinedWin(FType type) {
	return type == TDH3 || type >= T4H3;
}

// True iff an 11-bit occupancy mask (with `attack` at bit 5) contains an exact
// five-in-a-row passing through bit 5 (start index in [1..5]) without forming
// a 6+ overline.
constexpr bool hasExactFiveThroughCenter11(uint32_t m) {
	const uint32_t run5 = m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4);
	const uint32_t exact5 = run5 & ~(run5 << 1) & ~(run5 >> 1);
	return (exact5 & 0x3Eu) != 0;
}

static_assert(
	[]() constexpr {
		for (uint32_t m = 0; m < (1u << 11); ++m) {
			bool naive = false;
			for (int s = 1; s <= 5; ++s) {
				if (((m >> s) & 0x1Fu) == 0x1Fu && ((m >> (s - 1)) & 1u) == 0 && ((m >> (s + 5)) & 1u) == 0) {
					naive = true;
					break;
				}
			}
			if (hasExactFiveThroughCenter11(m) != naive)
				return false;
		}
		return true;
	}(),
	"hasExactFiveThroughCenter11 must match exact-5 run check across all 11-bit masks");

// Find all five-completing empty squares on an opponent L_BLOCK_FOUR line through `attack`.
// Returns 1 for every standard block four (and >= 2 only for degenerate double-four
// patterns such as X_XXX_X classified as L_BLOCK_FOUR).
int findB4CompletionSquares(const Position& pos, Piece opponent, Square attack, int direction, Square out[8]) {
	const uint64_t oppCode = static_cast<uint64_t>(opponent) + 1ULL; // C_P1 = 1, C_P2 = 2
	int count = 0;

	// Freestyle (both sides) and Renju White win on 5-or-more in a row;
	// Standard (both sides) and Renju Black require exact 5 in a row.
	const bool exactFive = pos.rule() == Rule::Standard || (pos.rule() == Rule::Renju && opponent == P1);
	if (!exactFive) {
		const uint64_t code = pos.lineCode(attack, direction);
		uint32_t occ = 1U << 4; // `attack` itself sits at the 9-cell window centre (slot 4)
		for (int bit = 0; bit < 8; ++bit) {
			const int idx = bit < 4 ? bit : bit + 1;
			if (((code >> (2 * idx)) & 0b11ULL) == oppCode)
				occ |= 1U << idx;
		}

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

	// Exact-5 rules (Standard, Renju Black): inspect the 11-cell window (-5..+5, `attack` at slot 5)
	// so overline-completing squares are excluded from five-completing squares.
	const uint64_t code = pos.lineCode11(attack, direction);
	uint32_t occ = 1U << 5;
	for (int idx = 0; idx < 11; ++idx) {
		if (idx == 5)
			continue;
		if (((code >> (2 * idx)) & 0b11ULL) == oppCode)
			occ |= 1U << idx;
	}

	for (int bit = 0; bit < 8; ++bit) {
		const int idx = bit < 4 ? (bit + 1) : (bit + 2); // offsets -4..-1, +1..+4 inside 11-cell window
		if (((code >> (2 * idx)) & 0b11ULL) != C_Empty)
			continue;
		if (hasExactFiveThroughCenter11(occ | (1U << idx)))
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
	int emittedCount = 0;

	auto append = [&](Square square) {
		assert(!pos.notin(square) && pos[square] == Empty);
		if (!pos.isLegalMove(square))
			return;
		if (!emitted.test(square._sq)) {
			emitted.set(square._sq);
			++emittedCount;
			emit(square);
		}
	};

	for (int x = state.range.x1; x <= state.range.x2; ++x) {
		for (int y = state.range.y1; y <= state.range.y2; ++y) {
			const Square attack(x, y);
			if (pos[attack] != Empty)
				continue;
			const FType atkType = pos.type(opponent, attack);
			const bool isMaskedRenjuBlack = pos.rule() == Rule::Renju && opponent == P1 && atkType == Forbid;
			if (atkType != T4H3 && !isMaskedRenjuBlack)
				continue;

			std::array<Eval::LinePattern, 4> patterns{};
			int b4Dir = -1;
			int f3Dirs[4]{};
			int f3Count = 0;
			int b4DirsCount = 0;
			bool hardForbid = false;
			Square b4Squares[8]{};
			int b4Count = 0;
			for (int direction = 0; direction < 4; ++direction) {
				patterns[direction] = pos.linePattern(opponent, attack, direction);
				if (isMaskedRenjuBlack &&
					(patterns[direction] == Eval::L_OVERLINE || patterns[direction] == Eval::L_DOUBLE_FOUR ||
					 patterns[direction] == Eval::L_OPEN_FOUR)) {
					hardForbid = true;
					break;
				}
				const FType lt = Eval::lineThreat(patterns[direction]);
				if (lt == T4) {
					++b4DirsCount;
					b4Dir = direction;
					b4Count = findB4CompletionSquares(pos, opponent, attack, direction, b4Squares);
				} else if (lt == TH3) {
					f3Dirs[f3Count++] = direction;
				}
			}
			if (isMaskedRenjuBlack && (hardForbid || b4DirsCount != 1 || f3Count < 2 || pos.isForbidden(attack)))
				continue;

			// In Renju, evaluate both counter-four neutralization and Black T4H3 validity
			// on the post-attack board (the attack stone can destroy a pre-existing
			// counter-four, alter Black's forbidden status at `b4Square`, or refute a
			// counter-four whose sole F5 square simultaneously forms T5/TH4 for the attacker).
			Square renjuExtraDefences[12]{};
			int renjuExtraCount = 0;
			int validF3Dirs[4]{};
			int validF3Count = 0;
			bool anyUsedMaskedFlex4 = false;
			if (pos.rule() == Rule::Renju) {
				const Square b4Square = b4Count == 1 ? b4Squares[0] : Square::NONE;
				if (opponent == P1) {
					if (f3Count == 0)
						continue;
					bool attackNeutralized = false;
					for (int fi = 0; fi < f3Count; ++fi) {
						const int f3Dir = f3Dirs[fi];
						const uint8_t f3Mask = Eval::lineDefenceMaskRenju(pos.lineCode11(attack, f3Dir), opponent);
						Square extraTmp[3]{};
						int extraTmpCount = 0;
						bool neutralizedByCounterFour = false;
						bool usedMaskedFlex4 = false;
						const bool valid =
							pos.validateRenjuBlackT4H3(attack, b4Square, f3Dir, f3Mask, extraTmp, extraTmpCount,
													   neutralizedByCounterFour, &usedMaskedFlex4);
						if (neutralizedByCounterFour) {
							attackNeutralized = true;
							break;
						}
						if (valid) {
							validF3Dirs[validF3Count++] = f3Dir;
							anyUsedMaskedFlex4 = anyUsedMaskedFlex4 || usedMaskedFlex4;
							for (int ei = 0; ei < extraTmpCount && renjuExtraCount < 12; ++ei)
								renjuExtraDefences[renjuExtraCount++] = extraTmp[ei];
						} else {
							// Strip false open-three directions so `remainsCombinedWin` and defence
							// mask generation only consider genuinely threatening lines.
							patterns[f3Dir] = Eval::L_NONE;
						}
					}
					if (attackNeutralized || validF3Count == 0)
						continue;
				} else if (b4Square != Square::NONE && pos.renjuCounterFourNeutralizesT4H3(P2, attack, b4Square)) {
					continue;
				}
			} else if (b4Count == 1 && pos.hasFourOrHigherThreat(us, b4Squares[0]) && pos.isLegalMove(b4Squares[0])) {
				// If we already hold >= T4 at the opponent's unique five-completing
				// square, our forced reply counters with a T5 on tempo, neutralizing
				// this T4H3 without requiring direct defence.
				continue;
			}

			hasUnneutralizedT4H3 = true;

			// Occupying the attack square always prevents the combined threat.
			append(attack);
			for (int i = 0; i < renjuExtraCount; ++i)
				append(renjuExtraDefences[i]);
			if (pos.rule() == Rule::Renju && opponent == P1 && (isMaskedRenjuBlack || anyUsedMaskedFlex4)) {
				Square recDefs[MAX_MOVE]{};
				const Square b4Square = b4Count == 1 ? b4Squares[0] : Square::NONE;
				const int recCnt = pos.collectRenjuWhiteRecursiveT4H3Defences(
					attack, b4Square, validF3Dirs, validF3Count, isMaskedRenjuBlack, anyUsedMaskedFlex4, recDefs);
				for (int i = 0; i < recCnt; ++i)
					append(recDefs[i]);
			}
			if (pos.rule() == Rule::Renju && b4Count == 1) {
				const Square b4Square = b4Squares[0];
				if (pos.hasFourOrHigherThreat(us, b4Square) || (us == P1 && pos.type(P1, b4Square) == Forbid)) {
					Square recDefs[MAX_MOVE]{};
					const int recCnt = pos.collectRenjuCounterActivationDefences(opponent, attack, b4Square, recDefs);
					for (int i = 0; i < recCnt; ++i)
						append(recDefs[i]);
				}
			}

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
				const FType reducedType =
					(pos.rule() == Rule::Renju && opponent == P1)
						? Eval::combineRenjuBlack(reduced[0], reduced[1], reduced[2], reduced[3]).type()
						: Eval::combine(reduced[0], reduced[1], reduced[2], reduced[3]).type();
				if (remainsCombinedWin(reducedType))
					continue;

				const uint8_t mask = pos.rule() == Rule::Freestyle
										 ? Eval::lineDefenceMask(pos.lineCode(attack, direction), opponent)
									 : pos.rule() == Rule::Standard
										 ? Eval::lineDefenceMaskStandard(pos.lineCode11(attack, direction), opponent)
										 : Eval::lineDefenceMaskRenju(pos.lineCode11(attack, direction), opponent);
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
	const bool hasOwnForcing = state.cntT[T4][us] || state.cntT[T4H3][us] || state.cntT[TH4][us] ||
							   state.cntT[T5][us] || (pos.rule() == Rule::Renju && us == P1 && state.cntT[Forbid][P1]);
	if (hasOwnForcing) {
		for (int x = state.range.x1; x <= state.range.x2; ++x) {
			for (int y = state.range.y1; y <= state.range.y2; ++y) {
				const Square square(x, y);
				if (pos[square] == Empty && pos.hasLegalFourOrHigherThreat(us, square))
					append(square);
			}
		}
	}
	return emittedCount > 0;
}

bool isT4H3Defence(const Position& pos, Square move) {
	bool found = false;
	if (!collectT4H3Defence(pos, [&](Square square) { found = found || square == move; }))
		return true;
	return found;
}

bool isValidMainTTMove(const Position& pos, Square move) {
	if (!move.is_ok() || !pos.isLegalMove(move))
		return false;
	if (pos.cntMove() == 0)
		return move == Square(pos.gameSize() / 2, pos.gameSize() / 2);

	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	if (st.cntT[T5][us])
		return pos.type(us, move) == T5;
	if (st.cntT[T5][op])
		return pos.type(op, move) == T5;
	if (pos.effectiveTH4Count(us) > 0)
		return pos.hasEffectiveTH4(us, move);
	if (pos.effectiveTH4Count(op) > 0)
		return pos.hasLegalFourOrHigherThreat(us, move) || pos.hasFourOrHigherThreat(op, move) ||
			   pos.isRenjuWhiteMaskedTH4Defence(move);
	if (pos.hasAnyT4H3Candidate(op))
		return isT4H3Defence(pos, move);
	return true;
}

bool isValidVCFTTMove(const Position& pos, Square move) {
	if (!move.is_ok() || !pos.isLegalMove(move))
		return false;
	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	if (st.move == Square::NONE)
		return false;
	if (st.cntT[T5][us])
		return pos.type(us, move) == T5;
	if (st.cntT[T5][op])
		return pos.type(op, move) == T5;
	return pos.hasLegalFourOrHigherThreat(us, move);
}

inline int scorePolicy(const Position& pos, Piece us, Square sq, const SearchParams* params) {
	if (!params || (params->policySelfWeight == 100 && params->policyOppWeight == 100))
		return pos.policyScore(us, sq);
	return pos.policyScore(us, sq, params->policySelfWeight, params->policyOppWeight);
}

} // namespace

MovePicker::MovePicker(PickerMod mod, const Position& pos, const MainHistory* mh, const CounterMoveHistory* ch,
					   Square ttMove, const SearchParams* params, Depth depth, const ContinuationHistory* c1,
					   const ContinuationHistory* c2, bool wideRange)
	: pos(pos), mainHistory(mh), counterMoveHistory(ch), cont1History(c1), cont2History(c2), params(params),
	  searchDepth(depth), ttMove(ttMove), hasPolicy(false), wideRange(wideRange), wideExpanded(wideRange),
	  usedCompactCandidates(false), curScore(0), curIdx(0), endIdx(0) {

	stage = mod == P_main ? M_main_tt : M_VCF_tt;
	const bool ttValid = mod == P_main ? isValidMainTTMove(pos, ttMove) : isValidVCFTTMove(pos, ttMove);
	if (!ttValid) {
		this->ttMove = Square::NONE;
		stage++;
	}
}

bool MovePicker::shouldUseNnuePolicy() const {
	if (!params || params->nnuePolicyWeight <= 0 || searchDepth < params->nnuePolicyMinDepth || !Nnue::enabled() ||
		pos.cntMove() == 0)
		return false;
	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	return !st.cntT[T5][us] && !st.cntT[T5][op] && !pos.effectiveTH4Count(us);
}

namespace {

// Signed truncation-toward-zero division by 2^shift without `idiv` or an
// unpredictable threat-vs-quiet branch. Arithmetic right shift floors negative
// values; adding (2^shift - 1) when negative restores C++ truncation-toward-zero.
constexpr int divideTowardZeroPow2(int value, int shift) {
	const int bias = value < 0 ? ((1 << shift) - 1) : 0;
	return (value + bias) >> shift;
}

static_assert(divideTowardZeroPow2(127, 7) == 0 && divideTowardZeroPow2(-127, 7) == 0);
static_assert(divideTowardZeroPow2(128, 7) == 1 && divideTowardZeroPow2(-128, 7) == -1);
static_assert(divideTowardZeroPow2(-255, 8) == 0 && divideTowardZeroPow2(-256, 8) == -1);

// Find the first index in [start, end) holding the maximum int16_t score.
// Splitting the scan into a pure max-value reduction followed by a first-match
// lookup preserves exact std::max_element first-tie semantics while allowing
// the compiler to vectorize the max scan (SSE2 pmaxsw) over contiguous scores.
inline int findBestMoveIndex(const int16_t* vals, int start, int end) {
	int16_t bestVal = vals[start];
	for (int i = start + 1; i < end; ++i) {
		if (vals[i] > bestVal)
			bestVal = vals[i];
	}
	for (int i = start; i < end; ++i) {
		if (vals[i] == bestVal)
			return i;
	}
	return start;
}

// Visit every empty candidate square in the current bounding box, excluding `ttMove`
// by clearing its bit once on its column rather than branching on every set bit.
template <typename Callback>
inline void forEachMaskSquare(const uint16_t* cols, int x1, int x2, int y1, int y2, Square ttMove,
							  Callback&& callback) {
	if (x1 > x2 || y1 > y2)
		return;
	const uint32_t yMask = ((1U << (y2 - y1 + 1)) - 1U) << y1;
	const int ttX = ttMove != Square::NONE ? ttMove.x() : -1;
	const uint32_t ttBit = ttMove != Square::NONE ? (1U << ttMove.y()) : 0U;
	for (int x = x1; x <= x2; ++x) {
		uint32_t bits = static_cast<uint32_t>(cols[x]) & yMask;
		if (x == ttX)
			bits &= ~ttBit;
		while (bits) {
			const int y = std::countr_zero(bits);
			bits &= bits - 1;
			callback(Square(x, y));
		}
	}
}

template <typename Callback>
inline void forEachWideCandidateSquare(const Position& pos, Square ttMove, bool subtractCompact, Callback&& callback) {
	const StateInfo& st = pos.st();
	alignas(32) uint16_t wideCols[16];
	pos.computeWideCandCols(wideCols);
	if (subtractCompact) {
		const uint16_t* baseCols = pos.candCols();
		for (int col = 0; col < 16; ++col)
			wideCols[col] &= static_cast<uint16_t>(~baseCols[col]);
	}
	const int maxCoord = pos.gameSize() - 1;
	const int rx1 = std::max(0, st.range.x1 - 1);
	const int rx2 = std::min(maxCoord, st.range.x2 + 1);
	const int ry1 = std::max(0, st.range.y1 - 1);
	const int ry2 = std::min(maxCoord, st.range.y2 + 1);
	forEachMaskSquare(wideCols, rx1, rx2, ry1, ry2, ttMove, std::forward<Callback>(callback));
}

template <typename Callback>
inline void forEachCandidateSquare(const Position& pos, Square ttMove, Callback&& callback) {
	const StateInfo& st = pos.st();
	if (st.range.x1 > st.range.x2 || st.range.y1 > st.range.y2)
		return;

	const uint16_t* const cols = pos.candCols();
	const uint32_t yMask = ((1U << (st.range.y2 - st.range.y1 + 1)) - 1U) << st.range.y1;
	const int ttX = ttMove != Square::NONE ? ttMove.x() : -1;
	const uint32_t ttBit = ttMove != Square::NONE ? (1U << ttMove.y()) : 0U;

	for (int x = st.range.x1; x <= st.range.x2; ++x) {
		uint32_t bits = static_cast<uint32_t>(cols[x]) & yMask;
		if (x == ttX)
			bits &= ~ttBit;
		while (bits) {
			const int y = std::countr_zero(bits);
			bits &= bits - 1;
			callback(Square(x, y));
		}
	}
}

} // namespace

Square MovePicker::popBestMove(int16_t* outScore) {
	if (curIdx >= endIdx)
		return Square::NONE;

	if (curIdx + 1 < endIdx) {
		const int best = findBestMoveIndex(moveVals, curIdx, endIdx);
		std::swap(moveVals[best], moveVals[curIdx]);
		std::swap(moveSqs[best], moveSqs[curIdx]);
	}
	if (outScore)
		*outScore = moveVals[curIdx];
	return moveSqs[curIdx++];
}

Square MovePicker::nextMove() {
	switch (stage) {

	case M_main_tt:
	case M_VCF_tt:

		stage++;

		return ttMove;

	case M_main_init:

		genMove();
		extraScore();

		stage++;
		[[fallthrough]];

	case M_main:

		return popBestMove(&curScore);

	case M_VCF_init:

		genVCFMove();

		stage++;
		[[fallthrough]];

	case M_VCF:

		return popBestMove();
	}

	assert(0);
	return Square::NONE;
}

bool MovePicker::tryExpandWide() {
	if (wideExpanded || !usedCompactCandidates || stage != M_main)
		return false;
	wideExpanded = true;
	curIdx = 0;
	endIdx = 0;
	const Piece us = pos.side_to_move();
	const bool useNnue = shouldUseNnuePolicy();
	if (useNnue)
		forEachWideCandidateSquare(pos, ttMove, true, [&](Square sq) {
			if (pos.isLegalMove(sq))
				pushUnscoredMove(sq);
		});
	else
		forEachWideCandidateSquare(pos, ttMove, true, [&](Square sq) {
			if (pos.isLegalMove(sq))
				pushMove(sq, clampMoveScore(scorePolicy(pos, us, sq, params)));
		});
	if (endIdx == 0 && pos.rule() == Rule::Renju && us == P1 && !pos.full()) {
		const int sz = pos.gameSize();
		for (int x = 0; x < sz; ++x) {
			for (int y = 0; y < sz; ++y) {
				const Square sq(x, y);
				if (pos[sq] == Empty && sq != ttMove && !pos.cand(sq) && !pos.isForbidden(sq)) {
					if (useNnue)
						pushUnscoredMove(sq);
					else
						pushMove(sq, clampMoveScore(scorePolicy(pos, us, sq, params)));
				}
			}
		}
	}
	if (endIdx == 0)
		return false;
	extraScore();
	return true;
}

void MovePicker::genMove() {

	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	const bool checkRenjuBlack = pos.rule() == Rule::Renju && us == P1;

	auto generateFallbackCandidates = [&](bool useNnue) {
		if (wideRange) {
			if (useNnue)
				forEachWideCandidateSquare(pos, ttMove, false, [&](Square sq) {
					if (!checkRenjuBlack || !pos.isForbidden(sq))
						pushUnscoredMove(sq);
				});
			else
				forEachWideCandidateSquare(pos, ttMove, false, [&](Square sq) {
					if (!checkRenjuBlack || !pos.isForbidden(sq))
						pushMove(sq, clampMoveScore(scorePolicy(pos, us, sq, params)));
				});
			// On a crowded Renju board where every neighborhood candidate is forbidden
			// for Black, fall back to a full-board scan for any legal non-forbidden move.
			if (checkRenjuBlack && endIdx == curIdx && ttMove == Square::NONE && !pos.full()) {
				const int sz = pos.gameSize();
				for (int x = 0; x < sz; ++x) {
					for (int y = 0; y < sz; ++y) {
						const Square sq(x, y);
						if (pos[sq] == Empty && !pos.isForbidden(sq)) {
							if (useNnue)
								pushUnscoredMove(sq);
							else
								pushMove(sq, clampMoveScore(scorePolicy(pos, us, sq, params)));
						}
					}
				}
			}
		} else {
			usedCompactCandidates = true;
			if (useNnue) {
				// Hoist `useNnue` outside the candidate loop; `extraScore()` assigns
				// `moveVals` for every generated square before `popBestMove()` reads it.
				forEachCandidateSquare(pos, ttMove, [&](Square sq) {
					if (!checkRenjuBlack || !pos.isForbidden(sq))
						pushUnscoredMove(sq);
				});
			} else {
				forEachCandidateSquare(pos, ttMove, [&](Square sq) {
					if (!checkRenjuBlack || !pos.isForbidden(sq))
						pushMove(sq, clampMoveScore(scorePolicy(pos, us, sq, params)));
				});
			}
		}
	};

	[[unlikely]] if (pos.cntMove() == 0) { // first move
		if (Square sq(pos.gameSize() / 2, pos.gameSize() / 2); sq != ttMove)
			pushMove(sq);
	}

	else if (st.cntT[T5][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == T5 && pos[sq] == Empty && sq != ttMove)
					pushMove(sq);
			}
		}
	}

	else if (const int opponentT5Count = st.cntT[T5][op]; opponentT5Count) {
		const bool cachedT5 = !pos.notin(st.T5Square) && pos[st.T5Square] == Empty && pos.type(op, st.T5Square) == T5;
		bool scanForT5 = !cachedT5;

		if (cachedT5) {
			if (st.T5Square != ttMove) {
				if (!checkRenjuBlack || !pos.isForbidden(st.T5Square))
					pushMove(st.T5Square);
				else if (opponentT5Count > 1)
					scanForT5 = true;
			} else
				// ttMove was already returned in M_main_tt. For the normal one-T5
				// contract there is nothing else to generate.
				scanForT5 = opponentT5Count > 1;
		}

		if (scanForT5) {
			for (int i = st.range.x1; i <= st.range.x2; i++) {
				for (int j = st.range.y1; j <= st.range.y2; j++) {
					if (Square sq(i, j); pos.type(op, sq) == T5 && pos[sq] == Empty && sq != ttMove &&
										 (!checkRenjuBlack || !pos.isForbidden(sq)))
						pushMove(sq);
				}
			}
		}

		// At root (wideRange == true), if every White T5 square is forbidden for Renju
		// Black, fall back to legal moves so the engine still plays a legal losing reply.
		if (checkRenjuBlack && wideRange && endIdx == curIdx && ttMove == Square::NONE)
			generateFallbackCandidates(shouldUseNnuePolicy());
	}

	else if (pos.effectiveTH4Count(us) > 0) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos[sq] == Empty && sq != ttMove && pos.hasEffectiveTH4(us, sq))
					pushMove(sq);
			}
		}
	}

	else if (pos.effectiveTH4Count(op) > 0) {
		const bool useNnue = shouldUseNnuePolicy();
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos[sq] == Empty && sq != ttMove &&
									 (pos.hasLegalFourOrHigherThreat(us, sq) || pos.hasFourOrHigherThreat(op, sq)) &&
									 (!checkRenjuBlack || !pos.isForbidden(sq))) {
					pushMove(sq, useNnue ? int16_t(0) : clampMoveScore(scorePolicy(pos, us, sq, params)));
				}
			}
		}
		if (pos.rule() == Rule::Renju && us == P2 && st.cntT[TH4][P1] == 0) {
			Square recDefs[MAX_MOVE]{};
			const int recCnt = pos.collectRenjuWhiteMaskedTH4Defences(recDefs);
			for (int k = 0; k < recCnt; ++k) {
				if (recDefs[k] != ttMove)
					pushMove(recDefs[k],
							 useNnue ? int16_t(0) : clampMoveScore(scorePolicy(pos, us, recDefs[k], params)));
			}
		}
		if (checkRenjuBlack && endIdx == curIdx && ttMove == Square::NONE)
			generateFallbackCandidates(useNnue);
	}

	else {
		const bool useNnue = shouldUseNnuePolicy();
		bool restrictedT4H3 = false;
		if (pos.hasAnyT4H3Candidate(op)) {
			restrictedT4H3 = collectT4H3Defence(pos, [&](Square square) {
				if (square != ttMove)
					pushMove(square, useNnue ? int16_t(0) : clampMoveScore(scorePolicy(pos, us, square, params)));
			});
		}
		if (!restrictedT4H3)
			generateFallbackCandidates(useNnue);
	}
}

void MovePicker::genVCFMove() {

	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	const bool checkRenjuBlack = pos.rule() == Rule::Renju && us == P1;

	Square lastMove = st.move;

	[[unlikely]] if (lastMove == Square::NONE)
		return;

	else if (st.cntT[T5][us]) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos.type(us, sq) == T5 && pos[sq] == Empty && sq != ttMove)
					pushMove(sq);
			}
		}
	}

	else if (const int opponentT5Count = st.cntT[T5][op]; opponentT5Count) {
		const bool cachedT5 = !pos.notin(st.T5Square) && pos[st.T5Square] == Empty && pos.type(op, st.T5Square) == T5;
		bool scanForT5 = !cachedT5;

		if (cachedT5) {
			if (st.T5Square != ttMove) {
				if (!checkRenjuBlack || !pos.isForbidden(st.T5Square))
					pushMove(st.T5Square);
				else if (opponentT5Count > 1)
					scanForT5 = true;
			} else
				scanForT5 = opponentT5Count > 1;
		}

		if (scanForT5) {
			for (int i = st.range.x1; i <= st.range.x2; i++) {
				for (int j = st.range.y1; j <= st.range.y2; j++) {
					if (Square sq(i, j); pos.type(op, sq) == T5 && pos[sq] == Empty && sq != ttMove &&
										 (!checkRenjuBlack || !pos.isForbidden(sq)))
						pushMove(sq);
				}
			}
		}
	}

	else {
		constexpr int len = arrLen(EXPAND_L4);
		for (int i = 0; i < len; i++) {
			if (Square sq{lastMove + EXPAND_L4[i]}; pos[sq] == Empty && pos.hasFourOrHigherThreat(us, sq) &&
													sq != ttMove && (!checkRenjuBlack || !pos.isForbidden(sq)))
				pushMove(sq, clampMoveScore(scorePolicy(pos, us, sq, params)));
		}
	}
}

void MovePicker::extraScore() {
	const int count = endIdx - curIdx;
	hasPolicy = false;
	if (count <= 0)
		return;

	const bool useNnuePolicy = shouldUseNnuePolicy();
	// Single-move early exit (common on forced T5 / TH4 replies):
	// Ordering a 1-element list is a no-op, and `curMoveScore()` is only read by
	// Policy-LMR when `hasPolicy && searchDepth >= 4 && moveCount > 1 + rootNode`
	// (which requires either a prior TT move or prior compact-batch moves before
	// lazy wide fallback). Zero `moveVals[curIdx]` so `popBestMove()` never reads
	// an uninitialized slot from `pushUnscoredMove()`.
	const bool hadPriorMoves = ttMove != Square::NONE || (usedCompactCandidates && wideExpanded);
	if (count == 1 && (!useNnuePolicy || searchDepth < 4 || !hadPriorMoves)) {
		moveVals[curIdx] = 0;
		return;
	}

	const Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();

	float nnueLogits[MAX_MOVE];
	if (useNnuePolicy)
		hasPolicy = Nnue::evaluatePolicy(pos, moveSqs + curIdx, count, nnueLogits);

	const int threatDiv = params ? std::max(1, params->historyThreatDiv) : 128;
	const int quietDiv = params ? std::max(1, params->historyQuietDiv) : 256;
	const int cmBonus = params ? params->counterMoveBonus : 20;
	const bool allowCounter = counterMoveHistory && !st.cntT[T5][op] && st.move != Square::NONE;
	const std::pair<Square, FType> counterEntry =
		allowCounter ? (*counterMoveHistory)[op][st.move.moveIndex()] : std::pair<Square, FType>{Square::NONE, TNone};
	const auto* cont1Row =
		(cont1History && st.move != Square::NONE) ? (*cont1History)[us][st.move.moveIndex()].data() : nullptr;
	const Square prev2Move = pos.cntMove() >= 2 ? pos.prevst().move : Square::NONE;
	const auto* cont2Row =
		(cont2History && prev2Move != Square::NONE) ? (*cont2History)[us][prev2Move.moveIndex()].data() : nullptr;
	const auto* mainHistSide = mainHistory ? (*mainHistory)[us].data() : nullptr;
	const float policyWeight = hasPolicy ? static_cast<float>(params->nnuePolicyWeight) : 0.0f;

	// Fast path for power-of-two history divisors (including defaults 128 / 256)
	// replaces hardware `idiv` with branchless shift-with-bias division.
	const bool pow2Divisors =
		std::has_single_bit(static_cast<unsigned>(threatDiv)) && std::has_single_bit(static_cast<unsigned>(quietDiv));
	const int threatShift = pow2Divisors ? std::countr_zero(static_cast<unsigned>(threatDiv)) : 0;
	const int quietShift = pow2Divisors ? std::countr_zero(static_cast<unsigned>(quietDiv)) : 0;

	Square* const sqs = moveSqs + curIdx;
	int16_t* const vals = moveVals + curIdx;

	for (int i = 0; i < count; ++i) {
		Square sq = sqs[i];
		int score = hasPolicy ? static_cast<int>(nnueLogits[i] * policyWeight)
							  : (useNnuePolicy ? scorePolicy(pos, us, sq, params) : int(vals[i]));

		const FType usType = pos.type(us, sq);
		const bool isThreat = usType >= TH3 || (pos.rule() == Rule::Renju && us == P1 && usType == Forbid);
		const int moveIdx = sq.moveIndex();
		if (pow2Divisors) {
			const int shift = isThreat ? threatShift : quietShift;
			if (mainHistSide)
				score += divideTowardZeroPow2(mainHistSide[sq][isThreat ? HIST_THREAT : HIST_QUIET], shift);
			if (cont1Row)
				score += divideTowardZeroPow2(cont1Row[moveIdx], shift);
			if (cont2Row)
				score += divideTowardZeroPow2(cont2Row[moveIdx], shift);
		} else {
			const int hDiv = isThreat ? threatDiv : quietDiv;
			if (mainHistSide)
				score += mainHistSide[sq][isThreat ? HIST_THREAT : HIST_QUIET] / hDiv;
			if (cont1Row)
				score += cont1Row[moveIdx] / hDiv;
			if (cont2Row)
				score += cont2Row[moveIdx] / hDiv;
		}

		if (allowCounter && counterEntry.first == sq && counterEntry.second <= usType)
			score += cmBonus;

		vals[i] = clampMoveScore(score);
	}
}

std::vector<Square> genRootMove(const Position& pos) { //?????

	std::vector<Square> moves;
	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();
	const bool checkRenjuBlack = pos.rule() == Rule::Renju && us == P1;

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

	else if (const int opponentT5Count = st.cntT[T5][op]; opponentT5Count) {
		const bool cachedT5 = !pos.notin(st.T5Square) && pos[st.T5Square] == Empty && pos.type(op, st.T5Square) == T5;
		bool scanForT5 = !cachedT5;
		if (cachedT5) {
			if (!checkRenjuBlack || !pos.isForbidden(st.T5Square))
				moves.push_back(st.T5Square);
			else if (opponentT5Count > 1)
				scanForT5 = true;
		}
		if (scanForT5) {
			for (int i = st.range.x1; i <= st.range.x2; i++) {
				for (int j = st.range.y1; j <= st.range.y2; j++) {
					if (Square sq(i, j);
						pos.type(op, sq) == T5 && pos[sq] == Empty && (!checkRenjuBlack || !pos.isForbidden(sq)))
						moves.push_back(sq);
				}
			}
		}
	}

	else if (pos.effectiveTH4Count(us) > 0) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos[sq] == Empty && pos.hasEffectiveTH4(us, sq))
					moves.push_back(sq);
			}
		}
	}

	else if (pos.effectiveTH4Count(op) > 0) {
		for (int i = st.range.x1; i <= st.range.x2; i++) {
			for (int j = st.range.y1; j <= st.range.y2; j++) {
				if (Square sq(i, j); pos[sq] == Empty &&
									 (pos.hasLegalFourOrHigherThreat(us, sq) || pos.hasFourOrHigherThreat(op, sq)) &&
									 (!checkRenjuBlack || !pos.isForbidden(sq)))
					moves.push_back(sq);
			}
		}
		if (pos.rule() == Rule::Renju && us == P2 && st.cntT[TH4][P1] == 0) {
			Square recDefs[MAX_MOVE]{};
			const int recCnt = pos.collectRenjuWhiteMaskedTH4Defences(recDefs);
			for (int k = 0; k < recCnt; ++k)
				moves.push_back(recDefs[k]);
		}
	}

	else {
		bool restrictedT4H3 = false;
		if (pos.hasAnyT4H3Candidate(op))
			restrictedT4H3 = collectT4H3Defence(pos, [&](Square square) { moves.push_back(square); });
		if (!restrictedT4H3) {
			forEachWideCandidateSquare(pos, Square::NONE, false, [&](Square sq) {
				if (!checkRenjuBlack || !pos.isForbidden(sq))
					moves.push_back(sq);
			});
		}
	}

	// In Renju, if Black's tactical defence squares or local candidates are all
	// forbidden, fall back to wide candidates and finally a full-board scan so the
	// engine never emits `bestmove none` while legal non-forbidden moves exist.
	if (checkRenjuBlack && moves.empty() && !pos.full()) {
		forEachWideCandidateSquare(pos, Square::NONE, false, [&](Square sq) {
			if (!pos.isForbidden(sq))
				moves.push_back(sq);
		});
		if (moves.empty()) {
			const int sz = pos.gameSize();
			for (int x = 0; x < sz; ++x) {
				for (int y = 0; y < sz; ++y) {
					const Square sq(x, y);
					if (pos[sq] == Empty && !pos.isForbidden(sq))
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
