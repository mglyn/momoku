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

#ifndef POSITION
#define POSITION

#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cstring>
#include <iostream>
#include <queue>

#include "eval.h"
#include "rule.h"

class PositionTestAccess;

struct Range {
	int x1 = 32, y1 = 32, x2 = -1, y2 = -1;
	constexpr int area() const {
		return (x2 - x1 + 1) * (y2 - y1 + 1);
	}
};

// Four shared single-line bytes plus the deterministic two-side FType cache.
// Eight-byte alignment makes the complete undo record one load/store; the
// square index lets undo restore the journal without rescanning the board.
struct alignas(uint64_t) Unit {
	Eval::LinePatternPair line[4] = {};
	uint8_t typePair = 0;
	uint16_t square = 0;

	inline Eval::CombEntry comb(Piece side) const {
		return Eval::combine(line[0][side], line[1][side], line[2][side], line[3][side]);
	}
	inline Eval::CombEntry combRenjuBlack() const {
		return Eval::combineRenjuBlack(line[0].p1, line[1].p1, line[2].p1, line[3].p1);
	}
	inline std::array<Eval::CombEntry, SIDE_NUM> combPair() const {
		// Load the four direction bytes once, then reuse them for both sides.
		std::array<uint8_t, 4> raw;
		std::memcpy(raw.data(), line, raw.size());
		return {
			Eval::combine(static_cast<Eval::LinePattern>(raw[0] & 0xF), static_cast<Eval::LinePattern>(raw[1] & 0xF),
						  static_cast<Eval::LinePattern>(raw[2] & 0xF), static_cast<Eval::LinePattern>(raw[3] & 0xF)),
			Eval::combine(static_cast<Eval::LinePattern>(raw[0] >> 4), static_cast<Eval::LinePattern>(raw[1] >> 4),
						  static_cast<Eval::LinePattern>(raw[2] >> 4), static_cast<Eval::LinePattern>(raw[3] >> 4))};
	}
	inline std::array<Eval::CombEntry, SIDE_NUM> combPairRenju() const {
		std::array<uint8_t, 4> raw;
		std::memcpy(raw.data(), line, raw.size());
		return {Eval::combineRenjuBlack(
					static_cast<Eval::LinePattern>(raw[0] & 0xF), static_cast<Eval::LinePattern>(raw[1] & 0xF),
					static_cast<Eval::LinePattern>(raw[2] & 0xF), static_cast<Eval::LinePattern>(raw[3] & 0xF)),
				Eval::combine(static_cast<Eval::LinePattern>(raw[0] >> 4), static_cast<Eval::LinePattern>(raw[1] >> 4),
							  static_cast<Eval::LinePattern>(raw[2] >> 4),
							  static_cast<Eval::LinePattern>(raw[3] >> 4))};
	}
};
static_assert(sizeof(Unit) == sizeof(uint64_t));

// A move visits at most 2 * HALF_LINE_LEN empty cells in each direction.
// Freestyle keeps its compact 32-unit (256 B) per-ply journal stride; 11-cell
// rules (Standard and Renju) use a 40-unit (320 B) stride.
constexpr int RESTORE_STRIDE_FREESTYLE = 4 * 2 * Eval::HALF_LINE_LEN;
constexpr int RESTORE_STRIDE_11 = 4 * 2 * Eval::HALF_LINE_LEN_11;
using MoveRestore = std::array<Unit, RESTORE_STRIDE_FREESTYLE>;
static_assert(RESTORE_STRIDE_FREESTYLE == 32);
static_assert(RESTORE_STRIDE_11 == 40);
static_assert(sizeof(MoveRestore) == 256, "freestyle move journal must stay compact");

struct StateInfo {
	static constexpr Key INITIAL_KEY = 5211314;

	// Copied when making a move //////////////////
	uint8_t cntT[FTYPE_NUM][SIDE_NUM] = {};
	// Valid only for positions that maintain classical evaluation.
	int32_t valueP1 = 0;
	Square T5Square;

	// Not copied when making a move (will be recomputed anyhow)
	uint8_t restoredNeighbors = 0;
	Square move = Square::NONE;
	Key key = INITIAL_KEY;
	Range range;
	alignas(32) uint16_t candCol[16] = {};
	alignas(32) uint16_t occCol[16] = {};
};

class Position {
	friend class PositionTestAccess;

	int _gameSize;
	int _cntMove;
	Piece _side_to_move;
	bool maintainClassicalEval_;
	Rule rule_;
	int restoreStride_;

	// Board bitlines, occupancy, and per-cell patterns are marked mutable strictly
	// for Position::isForbidden() / validateRenjuBlackT4H3() recursive Renju probes,
	// which place a temporary Black stone and restore every mutated cell via a
	// stack-local RAII guard before returning (Position is single-thread owned).
	mutable uint64_t codeLR[BOARD_LENGTH] = {};			  // L->R 低位->高位
	mutable uint64_t codeUD[BOARD_LENGTH] = {};			  // U->D
	mutable uint64_t codeMain[2 * BOARD_LENGTH - 1] = {}; // x = y
	mutable uint64_t codeVice[2 * BOARD_LENGTH - 1] = {}; // x = -y
	void or2Bits(PieceCode p, Square sq) const;
	void xor2Bits(PieceCode p, Square sq) const;
	void and2Bits(PieceCode p, Square sq);

	mutable Piece content[BOARD_SIZE] = {};

	mutable Unit units[BOARD_SIZE] = {};
	Unit* moveRestore;

	StateInfo* _st;

	struct RenjuStoneProbe;
	bool renjuCounterFourActiveAfterAttack(Piece attacker, Square b4Square, Square& attackerWinSq) const;
	int countRenjuMaskedTH4() const;
	bool hasRenjuMaskedT4H3() const;
	template <Rule R> void initUnits();
	template <Rule R, bool MaintainClassicalEval> void make_move_impl(Square sq);

  public:
	Position(int gameSize = RULE_BOARD_SIZE, bool maintainClassicalEval = true, Rule rule = Rule::Freestyle);
	Position(const Position&);
	Position& operator=(const Position&);
	~Position() {
		delete[] moveRestore;
		delete[] _st;
	};
	constexpr Rule rule() const {
		return rule_;
	}
	constexpr const StateInfo& st() const {
		return _st[_cntMove];
	}
	const StateInfo& prevst() const {
		return _st[(std::max)(_cntMove - 1, 0)];
	}
	constexpr int gameSize() const {
		return _gameSize;
	}
	constexpr int cntMove() const {
		return _cntMove;
	}
	Square moveAt(int index) const {
		assert(index >= 0 && index < _cntMove);
		return _st[index + 1].move;
	}
	constexpr Piece side_to_move() const {
		return _side_to_move;
	}
	constexpr uint64_t key() const {
		return _st[_cntMove].key;
	}
	constexpr bool full() const {
		return _gameSize * _gameSize == _cntMove;
	}
	Piece operator[](Square sq) const {
		return content[sq];
	}
	Eval::CombEntry comb(Piece p, Square sq) const {
		return (rule_ == Rule::Renju && p == P1) ? units[sq].combRenjuBlack() : units[sq].comb(p);
	}
	FType type(Piece p, Square sq) const {
		const uint8_t pair = units[sq].typePair;
		return static_cast<FType>(p == P1 ? pair & 0xF : pair >> 4);
	}
	Eval::LinePattern linePattern(Piece p, Square sq, int direction) const {
		assert(direction >= 0 && direction < 4);
		return units[sq].line[direction][p];
	}
	uint64_t lineCode(Square sq, int direction) const;
	uint64_t lineCode11(Square sq, int direction) const;
	int value(Piece p, Square sq) const {
		return Eval::emptyPointWeight(comb(p, sq).index());
	}
	Eval::PolicyWeightPair policy(Piece p, Square sq) const {
		return Eval::policyWeight(comb(p, sq).index());
	}
	int policyScore(Piece self, Square sq) const {
		const auto pair = units[sq].combPair();
		return Eval::policyWeight(pair[self].index()).self + Eval::policyWeight(pair[~self].index()).opponent;
	}
	int policyScore(Piece self, Square sq, int selfWeightPct, int oppWeightPct) const {
		const auto pair = units[sq].combPair();
		return (Eval::policyWeight(pair[self].index()).self * selfWeightPct +
				Eval::policyWeight(pair[~self].index()).opponent * oppWeightPct) /
			   100;
	}
	bool cand(Square sq) const {
		assert(!notin(sq));
		return ((_st[_cntMove].candCol[sq.x()] >> sq.y()) & 1U) != 0;
	}
	const uint16_t* candCols() const {
		return _st[_cntMove].candCol;
	}
	// Compute the wider SQUARE3_LINE4 (Box(+-3) U LINE4) empty-square bitmask on demand,
	// unioned with `candCol` so any border-opening expansion remains preserved.
	void computeWideCandCols(uint16_t outCols[16]) const;
	constexpr bool notin(Square sq) const {
		int x = sq.x(), y = sq.y();
		return x < 0 || y < 0 || x >= _gameSize || y >= _gameSize;
	}
	// True iff `sq` is an empty square that is a Renju forbidden move for Black
	// (overline, double-four, or verified recursive double-three; exact five overrides).
	// Always false for non-Renju rules and non-empty / out-of-bounds squares.
	bool isForbidden(Square sq) const;
	// True iff `sq` is an empty legal move for the current side to move under `rule_`.
	bool isLegalMove(Square sq) const {
		if (notin(sq) || content[sq] != Empty)
			return false;
		return rule_ != Rule::Renju || _side_to_move != P1 || !isForbidden(sq);
	}
	// True iff `sq` holds a four-or-higher threat for `side`, including Renju Black
	// squares flagged as Forbid that still carry a B4 / F4 / in-line double-four line.
	bool hasFourOrHigherThreat(Piece side, Square sq) const {
		const FType t = type(side, sq);
		if (t >= T4)
			return true;
		if (rule_ == Rule::Renju && side == P1 && t == Forbid) {
			for (int d = 0; d < 4; ++d) {
				const Eval::LinePattern lp = units[sq].line[d].p1;
				if (lp == Eval::L_BLOCK_FOUR || lp == Eval::L_OPEN_FOUR || lp == Eval::L_DOUBLE_FOUR)
					return true;
			}
		}
		return false;
	}
	// True iff `sq` holds a legal four-or-higher threat for `side`. Under Rule::Renju,
	// static Forbid squares for Black are included iff they carry B4/F4 and pass `!isForbidden`.
	bool hasLegalFourOrHigherThreat(Piece side, Square sq) const {
		const FType t = type(side, sq);
		if (t >= T4)
			return true;
		if (rule_ == Rule::Renju && side == P1 && t == Forbid) {
			for (int d = 0; d < 4; ++d) {
				const Eval::LinePattern lp = units[sq].line[d].p1;
				if (lp == Eval::L_BLOCK_FOUR || lp == Eval::L_OPEN_FOUR)
					return !isForbidden(sq);
			}
		}
		return false;
	}
	// True iff `sq` is an effective winning TH4 for `side`, including Renju Black squares
	// whose static type is Forbid due to a false double-three alongside a genuine L_OPEN_FOUR.
	bool hasEffectiveTH4(Piece side, Square sq) const {
		const FType t = type(side, sq);
		if (t == TH4)
			return true;
		if (rule_ == Rule::Renju && side == P1 && t == Forbid) {
			for (int d = 0; d < 4; ++d) {
				if (units[sq].line[d].p1 == Eval::L_OPEN_FOUR)
					return !isForbidden(sq);
			}
		}
		return false;
	}
	// Number of effective TH4 squares for `side` (fast O(1) unless Renju Black has Forbid squares).
	int effectiveTH4Count(Piece side) const {
		const int cnt = _st[_cntMove].cntT[TH4][side];
		if (rule_ != Rule::Renju || side != P1 || !_st[_cntMove].cntT[Forbid][P1])
			return cnt;
		return cnt + countRenjuMaskedTH4();
	}
	// True iff `side` may hold a legal T4H3 attack (including Renju Black static Forbid
	// squares with B4 + >=2 candidate F3 lines where recursive checks unmask a legal T4H3).
	bool hasAnyT4H3Candidate(Piece side) const {
		if (_st[_cntMove].cntT[T4H3][side])
			return true;
		return rule_ == Rule::Renju && side == P1 && _st[_cntMove].cntT[Forbid][P1] > 0 && hasRenjuMaskedT4H3();
	}
	// Validate that a Renju Black T4H3 square `attack` produces a genuine (non-forbidden)
	// open-four follow-up along `f3Dir` after simulating White's forced reply at `b4Square`
	// (when non-NONE), report via `neutralizedByCounterFour` whether White's forced reply
	// genuinely steals sente with a counter-four AFTER Black places `attack`, and collect
	// extra defence squares (opposite-side forbidden-end defences or a counter-four refutation square).
	// When `usedMaskedFlex4` is non-null, sets `*usedMaskedFlex4 = true` iff `f3Dir`'s only
	// legal open-four extension was a static-Forbid recursively-unmasked square.
	bool validateRenjuBlackT4H3(Square attack, Square b4Square, int f3Dir, uint8_t defenceMask, Square extraOut[3],
								int& extraCount, bool& neutralizedByCounterFour, bool* usedMaskedFlex4 = nullptr) const;
	// True iff under Rule::Renju, White playing `move` eliminates every Forbid-masked Black TH4
	// (only applicable when cntT[TH4][P1] == 0 and cntT[Forbid][P1] > 0), e.g. by flipping a
	// recursive false-three into a true 3x3 forbidden move.
	bool isRenjuWhiteMaskedTH4Defence(Square move) const;
	// Collect all empty squares `sq` not already carrying a four-or-higher threat for either side
	// whose placement by White eliminates every Forbid-masked Black TH4 (when cntT[TH4][P1] == 0).
	int collectRenjuWhiteMaskedTH4Defences(Square out[MAX_MOVE]) const;
	// Collect empty squares `wSq` whose placement by White neutralizes a Renju Black T4H3
	// attack via recursive forbidden-status change (making a masked `attack` truly forbidden,
	// or invalidating every valid F3 direction whose follow-up relied on a masked Flex4).
	int collectRenjuWhiteRecursiveT4H3Defences(Square attack, Square b4Square, const int f3Dirs[4], int f3Count,
											   bool isMaskedAttack, bool checkMaskedFlex4, Square out[MAX_MOVE]) const;
	// Collect legal preparatory moves `prepSq` by defender (~opponent) that neutralize an
	// opponent T4H3 (`attack`, `b4Square`) by activating or un-refuting the defender's
	// counter-four at `b4Square` (e.g. Black clearing a 4x4/3x3 forbidden move at `b4Square`,
	// Black breaking a forbidden-point kill refutation, or White weakening Black's refutation
	// TH4 at `soleF5` into a non-winning single four).
	int collectRenjuCounterActivationDefences(Piece opponent, Square attack, Square b4Square,
											  Square out[MAX_MOVE]) const;
	// True iff under Rule::Renju, after `attacker` plays `attack`, the defender (~attacker)
	// can legally reply at `b4Square` with a counter-four that actually steals sente (i.e.
	// is not immediately refuted by `attacker` forming a legal T5/TH4 on the sole F5 square).
	bool renjuCounterFourNeutralizesT4H3(Piece attacker, Square attack, Square b4Square) const;
	// If under Rule::Renju it is White's turn and some single move leaves Black with zero
	// legal moves on a non-full board (immediate mate_in(ply + 1)), return that winning
	// square; otherwise return Square::NONE.
	Square findRenjuWhiteZugzwangWin() const;
	// True iff under Rule::Renju placing White at `sq` (carrying >= T4, not already T5)
	// immediately creates >= 2 White F5 squares or a sole White F5 square that is a genuine
	// Renju forbidden move for Black (unblockable single-four forbidden-point kill).
	bool isRenjuWhiteForbiddenPointKill(Square sq) const;
	// If under Rule::Renju neither side has an immediate T5 and White holds a single-four
	// forbidden-point kill square (mate_in(ply + 2) when White moves), return that square;
	// otherwise return Square::NONE.
	Square findRenjuWhiteForbiddenPointWin() const;
	void make_move(Square sq);
	void undo();
	void apply_candidate_expansion(const std::bitset<BOARD_SIZE>& mask);

	void DBG();
};

inline void Position::DBG() {

	Piece board[15][15] = {};
	for (int i = 0; i < 15; i++) {
		for (int j = 0; j < 15; j++) {
			board[i][j] = Empty;
		}
	}
	Piece player = P1;
	for (int u = 0; u <= _cntMove; u++) {
		int x = _st[u].move.x(), y = _st[u].move.y();
		board[x][y] = player;
		player = ~player;

		std::cout << "move" << u << "\n";
		for (int i = 0; i < 15; i++) {
			for (int j = 0; j < 15; j++) {

				if (board[i][j] == P1)
					std::cout << "# ";
				else if (board[i][j] == P2)
					std::cout << "@ ";
				else
					std::cout << "- ";
			}
			std::cout << "\n";
		}
	}
}

#endif
