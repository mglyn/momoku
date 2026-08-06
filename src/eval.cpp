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

#include "eval.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

namespace Eval {

alignas(64) LinePatternPair LINE_TABLE[LINE_CODE_NB];
alignas(64) CombEntry COMB_TABLE[LINE_PATTERN_NB][LINE_PATTERN_NB][LINE_PATTERN_NB][LINE_PATTERN_NB];
alignas(64) std::array<Weight, COMB_NB> EMPTY_POINT_WEIGHTS;
alignas(64) std::array<PolicyWeightPair, COMB_NB> POLICY_WEIGHTS;

namespace {

constexpr std::string_view WEIGHT_FILE_MAGIC = "momoku-weight-table-v1";

struct PatternDefinition {
	LinePattern pattern;
	std::string_view shape;
};

// X is the player whose hypothetical stone occupies the centre; '_' is an
// empty cell. Opponent stones and the board wall match neither symbol. A
// direct scan is initialization-only and keeps the complete pattern language
// visible here, instead of hiding priority in an automaton.
constexpr PatternDefinition PATTERN_DEFINITIONS[] = {
	{L_TWO_SPLIT, "X___X"},
	{L_TWO_SPLIT, "_X__X"},
	{L_TWO_SPLIT, "X__X_"},
	{L_TWO_SPLIT, "X_X__"},
	{L_TWO_SPLIT, "_X_X_"},
	{L_TWO_SPLIT, "__X_X"},

	{L_TWO_ADJACENT, "___XX"},
	{L_TWO_ADJACENT, "__XX_"},
	{L_TWO_ADJACENT, "_XX__"},
	{L_TWO_ADJACENT, "XX___"},

	{L_OPEN_TWO_WIDE, "_X__X_"},

	{L_OPEN_TWO_SPLIT, "__X_X_"},
	{L_OPEN_TWO_SPLIT, "_X_X__"},

	{L_OPEN_TWO_ADJACENT, "_XX___"},
	{L_OPEN_TWO_ADJACENT, "__XX__"},
	{L_OPEN_TWO_ADJACENT, "___XX_"},

	{L_THREE_GAPPED, "X_X_X"},
	{L_THREE_GAPPED, "X__XX"},
	{L_THREE_GAPPED, "XX__X"},

	{L_THREE_SPLIT, "_X_XX"},
	{L_THREE_SPLIT, "XX_X_"},
	{L_THREE_SPLIT, "_XX_X"},
	{L_THREE_SPLIT, "X_XX_"},

	{L_THREE_STRAIGHT, "__XXX"},
	{L_THREE_STRAIGHT, "_XXX_"},
	{L_THREE_STRAIGHT, "XXX__"},

	{L_OPEN_THREE_SPLIT, "_X_XX_"},
	{L_OPEN_THREE_SPLIT, "_XX_X_"},

	{L_OPEN_THREE_STRAIGHT, "__XXX_"},
	{L_OPEN_THREE_STRAIGHT, "_XXX__"},

	{L_BLOCK_FOUR, "XXXX_"},
	{L_BLOCK_FOUR, "XXX_X"},
	{L_BLOCK_FOUR, "XX_XX"},
	{L_BLOCK_FOUR, "X_XXX"},
	{L_BLOCK_FOUR, "_XXXX"},

	{L_OPEN_FOUR, "_XXXX_"},
	{L_FIVE, "XXXXX"},

	{L_DOUBLE_FOUR, "XXX_X_XXX"},
	{L_DOUBLE_FOUR, "XX_XXX_XX"},
	{L_OVERLINE, "XXXXXX"},
};

constexpr std::array<int, LINE_PATTERN_NB> DEFAULT_LINE_WEIGHTS{
	0, 3, 4, 5, 6, 7, 14, 16, 19, 32, 38, 60, 100, 100, 100, 100,
};

std::array<Weight, COMB_NB> DEFAULT_EMPTY_POINT_WEIGHTS{};
std::array<PolicyWeightPair, COMB_NB> DEFAULT_POLICY_WEIGHTS{};
alignas(64) std::array<std::array<uint8_t, SIDE_NUM>, LINE_CODE_NB> LINE_DEFENCE_TABLE{};

constexpr uint16_t compactLineCode(uint64_t code) {
	return static_cast<uint16_t>(((code >> 2) & 0xFF00ULL) | (code & 0x00FFULL));
}

constexpr bool matches(const std::array<PieceCode, 9>& line, PieceCode self, std::string_view shape, int offset) {
	for (size_t i = 0; i < shape.size(); ++i) {
		const PieceCode expected = shape[i] == 'X' ? self : C_Empty;
		if (line[offset + i] != expected)
			return false;
	}
	return true;
}

LinePattern classifyLine(const std::array<PieceCode, 9>& line, PieceCode self) {
	LinePattern result = L_NONE;
	for (const PatternDefinition& definition : PATTERN_DEFINITIONS) {
		for (int offset = 0; offset + static_cast<int>(definition.shape.size()) <= static_cast<int>(line.size());
			 ++offset) {
			if (matches(line, self, definition.shape, offset) && definition.pattern > result)
				result = definition.pattern;
		}
	}
	return result;
}

FType classifyComb(LinePattern a, LinePattern b, LinePattern c, LinePattern d) {
	int count[FTYPE_NUM]{};
	++count[lineThreat(a)];
	++count[lineThreat(b)];
	++count[lineThreat(c)];
	++count[lineThreat(d)];

	if (count[T5])
		return T5;
	if (count[TH4] || count[T4] >= 2)
		return TH4;
	if (count[T4] && count[TH3])
		return T4H3;
	if (count[T4])
		return T4;
	if (count[TH3] >= 2)
		return TDH3;
	if (count[TH3])
		return TH3;
	return TNone;
}

void sortFour(int& a, int& b, int& c, int& d) {
	if (a > b)
		std::swap(a, b);
	if (c > d)
		std::swap(c, d);
	if (a > c)
		std::swap(a, c);
	if (b > d)
		std::swap(b, d);
	if (b > c)
		std::swap(b, c);
}

void initializeLineTable() {
	for (int code = 0; code < LINE_CODE_NB; ++code) {
		std::array<PieceCode, 9> line{};
		for (int i = 0; i < 4; ++i)
			line[i] = static_cast<PieceCode>((code >> (2 * i)) & 0b11);
		for (int i = 4; i < 8; ++i)
			line[i + 1] = static_cast<PieceCode>((code >> (2 * i)) & 0b11);

		line[4] = C_P1;
		LINE_TABLE[code].p1 = classifyLine(line, C_P1);
		line[4] = C_P2;
		LINE_TABLE[code].p2 = classifyLine(line, C_P2);
	}
}

void initializeLineDefenceTable() {
	// LINE_TABLE must be complete first: every probe is just the original
	// eight-neighbour code with one empty cell replaced by a defender stone.
	for (uint32_t code = 0; code < LINE_CODE_NB; ++code) {
		for (Piece attacker : {P1, P2}) {
			if (lineThreat(LINE_TABLE[code][attacker]) < TH3)
				continue;

			const uint32_t defender = static_cast<uint32_t>((~attacker) + 1);
			uint8_t mask = 0;
			for (int bit = 0; bit < 8; ++bit) {
				const int shift = 2 * bit;
				if (((code >> shift) & 0b11U) != C_Empty)
					continue;

				const uint32_t defendedCode = code | (defender << shift);
				if (lineThreat(LINE_TABLE[defendedCode][attacker]) < TH3)
					mask |= static_cast<uint8_t>(1U << bit);
			}
			LINE_DEFENCE_TABLE[code][attacker] = mask;
		}
	}
}

void initializeCombTable() {
	CombIndex index = 0;
	for (int a = 0; a < LINE_PATTERN_NB; ++a) {
		for (int b = a; b < LINE_PATTERN_NB; ++b) {
			for (int c = b; c < LINE_PATTERN_NB; ++c) {
				for (int d = c; d < LINE_PATTERN_NB; ++d) {
					const FType type = classifyComb(static_cast<LinePattern>(a), static_cast<LinePattern>(b),
													static_cast<LinePattern>(c), static_cast<LinePattern>(d));
					const int value = std::clamp(DEFAULT_LINE_WEIGHTS[a] + DEFAULT_LINE_WEIGHTS[b] +
													 DEFAULT_LINE_WEIGHTS[c] + DEFAULT_LINE_WEIGHTS[d],
												 0, 255);
					CombEntry& entry = COMB_TABLE[a][b][c][d];
					entry.raw = static_cast<uint16_t>(index | (static_cast<uint16_t>(type) << COMB_INDEX_BITS));
					DEFAULT_EMPTY_POINT_WEIGHTS[index] = static_cast<Weight>(value);
					DEFAULT_POLICY_WEIGHTS[index] = {static_cast<Weight>(value), static_cast<Weight>(value)};
					++index;
				}
			}
		}
	}
	assert(index == COMB_NB);

	for (int i = 0; i < LINE_PATTERN_NB; ++i) {
		for (int j = 0; j < LINE_PATTERN_NB; ++j) {
			for (int k = 0; k < LINE_PATTERN_NB; ++k) {
				for (int l = 0; l < LINE_PATTERN_NB; ++l) {
					int a = i, b = j, c = k, d = l;
					sortFour(a, b, c, d);
					COMB_TABLE[i][j][k][l] = COMB_TABLE[a][b][c][d];
				}
			}
		}
	}
}

[[maybe_unused]] const bool INITIALIZED = [] {
	initializeLineTable();
	initializeLineDefenceTable();
	initializeCombTable();
	EMPTY_POINT_WEIGHTS = DEFAULT_EMPTY_POINT_WEIGHTS;
	POLICY_WEIGHTS = DEFAULT_POLICY_WEIGHTS;
	return true;
}();

} // namespace

LinePatternPair decodeLine(uint64_t code) {
	// Runtime callers provide a nine-cell 2-bit window. Remove the unused
	// centre slot to address the dense eight-neighbour table.
	return LINE_TABLE[compactLineCode(code)];
}

uint8_t lineDefenceMask(uint64_t code, Piece attacker) {
	assert(attacker == P1 || attacker == P2);
	return LINE_DEFENCE_TABLE[compactLineCode(code)][attacker];
}

std::string_view weightTableKindName(WeightTableKind kind) {
	return kind == WeightTableKind::EmptyPoint ? "eval" : "policy";
}

bool loadWeightTable(WeightTableKind kind, const std::filesystem::path& path, std::string& error) {
	std::ifstream input(path);
	if (!input) {
		error = "cannot open weight table '" + path.string() + "'";
		return false;
	}

	std::string magic;
	std::string fileKind;
	size_t count = 0;
	if (!(input >> magic >> fileKind >> count) || magic != WEIGHT_FILE_MAGIC) {
		error = "invalid weight table header in '" + path.string() + "'";
		return false;
	}
	if (fileKind != weightTableKindName(kind)) {
		error = "weight table kind is '" + fileKind + "', expected '" + std::string(weightTableKindName(kind)) + "'";
		return false;
	}
	if (count != COMB_NB) {
		error = "weight table has " + std::to_string(count) + " entries, expected " + std::to_string(COMB_NB);
		return false;
	}

	auto readWeight = [&](Weight& destination, size_t index, std::string_view channel) {
		int64_t value = 0;
		if (!(input >> value)) {
			error = "weight table ended at entry " + std::to_string(index) + std::string(channel);
			return false;
		}
		if (value < std::numeric_limits<Weight>::min() || value > std::numeric_limits<Weight>::max()) {
			error = "weight table entry " + std::to_string(index) + std::string(channel) + " is outside int16 range";
			return false;
		}
		destination = static_cast<Weight>(value);
		return true;
	};

	std::array<Weight, COMB_NB> loadedEval{};
	std::array<PolicyWeightPair, COMB_NB> loadedPolicy{};
	for (size_t index = 0; index < COMB_NB; ++index) {
		if (kind == WeightTableKind::EmptyPoint) {
			if (!readWeight(loadedEval[index], index, ""))
				return false;
		} else if (!readWeight(loadedPolicy[index].self, index, " self") ||
				   !readWeight(loadedPolicy[index].opponent, index, " opponent")) {
			return false;
		}
	}

	std::string trailing;
	if (input >> trailing) {
		error = "weight table contains trailing data after entry " + std::to_string(COMB_NB - 1);
		return false;
	}

	if (kind == WeightTableKind::EmptyPoint)
		EMPTY_POINT_WEIGHTS = loadedEval;
	else
		POLICY_WEIGHTS = loadedPolicy;
	error.clear();
	return true;
}

void resetWeightTable(WeightTableKind kind) {
	if (kind == WeightTableKind::EmptyPoint)
		EMPTY_POINT_WEIGHTS = DEFAULT_EMPTY_POINT_WEIGHTS;
	else
		POLICY_WEIGHTS = DEFAULT_POLICY_WEIGHTS;
}

} // namespace Eval
