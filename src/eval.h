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

#ifndef EVAL
#define EVAL

#include "common.h"

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace Eval {

constexpr int HALF_LINE_LEN = 4;
constexpr int LINE_CODE_NB = 1 << (4 * HALF_LINE_LEN);

// Stable single-line feature indices. The names describe the current
// freestyle matcher; changing their numeric order changes every CombIndex and
// therefore requires a new weight-table format version.
enum LinePattern : uint8_t {
	L_NONE,
	L_TWO_SPLIT,
	L_TWO_ADJACENT,
	L_OPEN_TWO_WIDE,
	L_OPEN_TWO_SPLIT,
	L_OPEN_TWO_ADJACENT,
	L_THREE_GAPPED,
	L_THREE_SPLIT,
	L_THREE_STRAIGHT,
	L_OPEN_THREE_SPLIT,
	L_OPEN_THREE_STRAIGHT,
	L_BLOCK_FOUR,
	L_OPEN_FOUR,
	L_FIVE,
	L_DOUBLE_FOUR,
	L_OVERLINE,
	LINE_PATTERN_NB
};

constexpr FType lineThreat(LinePattern pattern) {
	switch (pattern) {
	case L_OPEN_THREE_SPLIT:
	case L_OPEN_THREE_STRAIGHT:
		return TH3;
	case L_BLOCK_FOUR:
		return T4;
	case L_OPEN_FOUR:
	case L_DOUBLE_FOUR:
		return TH4;
	case L_FIVE:
	case L_OVERLINE:
		return T5;
	default:
		return TNone;
	}
}

// Both players' single-line classifications fit in one byte. Unit stores one
// of these for each of the four directions and nothing derived from all four.
struct LinePatternPair {
	LinePattern p1 : 4;
	LinePattern p2 : 4;

	constexpr LinePattern operator[](Piece side) const {
		return side == P1 ? p1 : p2;
	}
	friend constexpr bool operator==(LinePatternPair lhs, LinePatternPair rhs) {
		return lhs.p1 == rhs.p1 && lhs.p2 == rhs.p2;
	}
};
static_assert(sizeof(LinePatternPair) == sizeof(uint8_t));
#if !defined(__clang__)
static_assert(std::bit_cast<uint8_t>(LinePatternPair{L_TWO_SPLIT, L_TWO_ADJACENT}) ==
				  (L_TWO_SPLIT | (L_TWO_ADJACENT << 4)),
			  "LinePatternPair must store P1 in the low nibble and P2 in the high nibble");
#endif

using CombIndex = uint16_t;
using Weight = int16_t;

// Classical policy distinguishes the value of playing one's own pattern from
// the value of taking the same cell away from the opponent. The pair lives in
// the model table, never in Position's per-cell state.
struct PolicyWeightPair {
	Weight self = 0;
	Weight opponent = 0;

	friend constexpr bool operator==(const PolicyWeightPair&, const PolicyWeightPair&) = default;
};
static_assert(sizeof(PolicyWeightPair) == sizeof(uint32_t));

// Number of unordered multisets of four values selected from LINE_PATTERN_NB
// values: C(n + 3, 4). Direction order deliberately does not affect the key.
constexpr int COMB_NB = LINE_PATTERN_NB * (LINE_PATTERN_NB + 1) * (LINE_PATTERN_NB + 2) * (LINE_PATTERN_NB + 3) / 24;
constexpr int COMB_INDEX_BITS = 12;
constexpr uint16_t COMB_INDEX_MASK = (1U << COMB_INDEX_BITS) - 1;
static_assert(COMB_NB == 3876);
static_assert(COMB_NB <= (1U << COMB_INDEX_BITS));
static_assert(FTYPE_NUM <= (1U << (16 - COMB_INDEX_BITS)));

// One lookup returns the dense four-line index and its rule-level tactical
// class. The index selects learned tables; FType remains deterministic rule
// logic and is never loaded from a model file.
struct CombEntry {
	uint16_t raw = 0;

	constexpr CombIndex index() const {
		return raw & COMB_INDEX_MASK;
	}
	constexpr FType type() const {
		return static_cast<FType>(raw >> COMB_INDEX_BITS);
	}
};
static_assert(sizeof(CombEntry) == sizeof(uint16_t));

alignas(64) extern LinePatternPair LINE_TABLE[LINE_CODE_NB];
alignas(64) extern CombEntry COMB_TABLE[LINE_PATTERN_NB][LINE_PATTERN_NB][LINE_PATTERN_NB][LINE_PATTERN_NB];
alignas(64) extern std::array<Weight, COMB_NB> EMPTY_POINT_WEIGHTS;
alignas(64) extern std::array<PolicyWeightPair, COMB_NB> POLICY_WEIGHTS;

LinePatternPair decodeLine(uint64_t code);

// Return an eight-neighbour mask (-4..-1,+1..+4) of defender stones that
// reduce the attacker's hypothetical centre move below an open-three threat.
// The table is indexed by the same raw nine-cell window as decodeLine().
uint8_t lineDefenceMask(uint64_t code, Piece attacker);

inline CombEntry combine(LinePattern a, LinePattern b, LinePattern c, LinePattern d) {
	return COMB_TABLE[a][b][c][d];
}

inline const CombEntry* combineRow(LinePattern a, LinePattern b, LinePattern c) {
	return COMB_TABLE[a][b][c];
}

inline Weight emptyPointWeight(CombIndex index) {
	return EMPTY_POINT_WEIGHTS[index];
}

inline PolicyWeightPair policyWeight(CombIndex index) {
	return POLICY_WEIGHTS[index];
}

enum class WeightTableKind { EmptyPoint, Policy };

std::string_view weightTableKindName(WeightTableKind kind);
bool loadWeightTable(WeightTableKind kind, const std::filesystem::path& path, std::string& error);
void resetWeightTable(WeightTableKind kind);

} // namespace Eval

#endif
