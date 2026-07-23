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

TimePoint TimeManagement::optimum() const { return optimumTime; }
TimePoint TimeManagement::maximum() const { return maximumTime; }

void TimeManagement::init(LimitsType& limits,
    Piece               us,
    [[maybe_unused]] int movestogo) {

    // startTime is used by movetime and useNodesTime is used in elapsed calls.
    startTime = limits.startTime;

    // Limit the maximum possible time for this move.
    maximumTime = limits.time[us] - 1000;
}
