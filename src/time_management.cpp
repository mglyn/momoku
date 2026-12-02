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

#include "time_management.h"
#include "search.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <string>

TimePoint TimeManagement::optimum() const {
	return optimumTime;
}
TimePoint TimeManagement::maximum() const {
	return maximumTime;
}

void TimeManagement::init(const LimitsType& limits, Piece us, const SearchParams& params) {
	startTime = limits.startTime;
	optimumTime = maximumTime = TimePoint(0);
	if (!limits.use_time_management())
		return;

	// Stockfish-style split of a sudden-death clock with increment: pretend the
	// remaining time plus future increments must cover `mtg` more own moves, keep
	// a per-move latency reserve, and allow a hard cap a few times the target.
	const TimePoint time = std::max(TimePoint(0), limits.time[us]);
	const TimePoint inc = std::max(TimePoint(0), limits.inc[us]);
	const TimePoint overhead = std::max(0, params.moveOverhead);
	const TimePoint mtg = std::max(1, params.timeMovesToGo);

	const TimePoint timeLeft = std::max(TimePoint(1), time + inc * (mtg - 1) - overhead * (2 + mtg));
	const TimePoint target = timeLeft * std::max(1, params.timeOptimumPct) / (100 * mtg);
	const TimePoint hardCap = std::max(TimePoint(1), time * 8 / 10 - overhead);

	maximumTime = std::clamp(target * std::max(100, params.timeMaximumPct) / 100, TimePoint(1), hardCap);
	optimumTime = std::clamp(target, TimePoint(1), maximumTime);
}
