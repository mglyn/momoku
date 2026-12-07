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

#ifndef HISTORY
#define HISTORY

#include "common.h"

#include <array>

// StatsEntry is the container of various numerical statistics. We use a class
// instead of a naked value to directly call history update operator<<() on
// the entry. The first template parameter T is the base type of the array,
// and the second template parameter D limits the range of updates in [-D, D]
// when we update values with the << operator
template <typename T, int D> class StatsEntry {

	static_assert(std::is_arithmetic<T>::value, "Not an arithmetic type");
	static_assert(D <= (std::numeric_limits<T>::max)(), "D overflows T");

	T entry;

  public:
	StatsEntry& operator=(const T& v) {
		entry = v;
		return *this;
	}
	operator const T&() const {
		return entry;
	}

	void operator<<(int bonus) {
		// Make sure that bonus is in range [-D, D]
		int clampedBonus = std::clamp(bonus, -D, D);
		entry += clampedBonus - entry * std::abs(clampedBonus) / D;

		assert(std::abs(entry) <= D);
	}
};

/// The type of a main history record.
enum MoveHistoryType { HIST_THREAT, HIST_QUIET, HIST_TYPE_NUM };

/// MainHistory records how often a certain type of move has been successful or unsuccessful
/// (causing a beta cutoff) during the current search. It is indexed by color of the move,
/// move's position, and the move's history type.
using MainHistory = std::array<std::array<std::array<StatsEntry<int16_t, 10000>, HIST_TYPE_NUM>, BOARD_SIZE>, SIDE_NUM>;

/// CounterMoveHistory records a natural response of moves irrespective of the actual position.
/// It is indexed by color of the previous move, previous move's position and current move's type.
using CounterMoveHistory = std::array<std::array<std::pair<Square, FType>, MAX_MOVE>, SIDE_NUM>;

/// CorrectionHistory tracks per-side static evaluation residuals (search value minus raw static eval)
/// indexed by coarse structural/continuation hashes, using fixed-point grain 64 (1 cp = 64 units,
/// clamped to +/-8192 = +/-128 cp per table).
constexpr int CORR_HIST_SIZE = 16384;
constexpr int CORR_HIST_GRAIN = 64;
constexpr int CORR_HIST_LIMIT = 8192;
using CorrectionHistory = std::array<std::array<int16_t, CORR_HIST_SIZE>, SIDE_NUM>;

inline void update_correction_entry(int16_t& entry, int diff, Depth depth) {
	const int weight = std::min<int>(depth * depth + 2 * depth + 1, 128);
	const int scaledDiff = std::clamp(diff * CORR_HIST_GRAIN, -CORR_HIST_LIMIT, CORR_HIST_LIMIT);
	const int updated = (int(entry) * (256 - weight) + scaledDiff * weight) / 256;
	entry = static_cast<int16_t>(std::clamp(updated, -CORR_HIST_LIMIT, CORR_HIST_LIMIT));
}

#endif
