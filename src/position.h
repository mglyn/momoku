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
#include <cassert>
#include <cstring>
#include <iostream>
#include <queue>

#include "eval.h"

class PositionTestAccess;
#ifdef MOMOKU_RAPFI_NNUE
namespace Nnue {
class Evaluator;
} // namespace Nnue
#endif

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
};
static_assert(sizeof(Unit) == sizeof(uint64_t));

// A move visits at most 2 * HALF_LINE_LEN empty cells in each direction. The
// complete eight-byte unit is journaled for one-load/store restoration; no
// four-line combination is cached.
using MoveRestore = std::array<Unit, 4 * 2 * Eval::HALF_LINE_LEN>;
static_assert(4 * 2 * Eval::HALF_LINE_LEN == 32);
static_assert(sizeof(MoveRestore) == 256, "move journal must stay compact");

struct StateInfo {

	// Copied when making a move //////////////////
	uint8_t cntT[FTYPE_NUM][SIDE_NUM] = {};
	int32_t valueP1 = 0;
	Square T5Square;

	// Not copied when making a move (will be recomputed anyhow)
	uint8_t restoredNeighbors = 0;
	Square move = Square::NONE;
	Key key = 5211314;
	Range range;
};

class Position {
#ifdef MOMOKU_RAPFI_NNUE
	Nnue::Evaluator* evaluator = nullptr;
#endif
	friend class PositionTestAccess;

	int _gameSize;
	int _cntMove;
	Piece _side_to_move;

	uint64_t codeLR[BOARD_LENGTH] = {};			  // L->R 低位->高位
	uint64_t codeUD[BOARD_LENGTH] = {};			  // U->D
	uint64_t codeMain[2 * BOARD_LENGTH - 1] = {}; // x = y
	uint64_t codeVice[2 * BOARD_LENGTH - 1] = {}; // x = -y
	void or2Bits(PieceCode p, Square sq);
	void xor2Bits(PieceCode p, Square sq);
	void and2Bits(PieceCode p, Square sq);

	Piece content[BOARD_SIZE] = {};
	uint8_t _cand[BOARD_SIZE] = {};

	Unit units[BOARD_SIZE] = {};
	MoveRestore* moveRestore;

	StateInfo* _st;

  public:
#ifdef MOMOKU_RAPFI_NNUE
	// Copies are unbound. Assignment preserves and resynchronizes this board's evaluator.
	void bindEvaluator(Nnue::Evaluator* next);
	Nnue::Evaluator* nnueEvaluator() const {
		return evaluator;
	}
#endif
	Position(int gameSize = RULE_BOARD_SIZE);
	Position(const Position&);
	Position& operator=(const Position&);
	~Position() {
		delete[] moveRestore;
		delete[] _st;
	};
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
		return units[sq].comb(p);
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
		return _cand[sq];
	}
	constexpr bool notin(Square sq) const {
		int x = sq.x(), y = sq.y();
		return x < 0 || y < 0 || x >= _gameSize || y >= _gameSize;
	}
	void make_move(Square sq);
	void undo();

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
