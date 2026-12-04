// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2022 Rapfi developers
// Copyright (C) 2024-2026 Momoku contributors
//
// Adapted from Rapfi eval/mixcommon.h.
#pragma once

#include "../common.h"
#include <vector>

namespace Nnue {

struct MoveChange {
	Piece oldColor, newColor;
	int8_t x, y;

	bool contrary(const MoveChange& other) const {
		return x == other.x && y == other.y && oldColor == other.newColor && newColor == other.oldColor;
	}
};

struct MoveCache {
	std::vector<MoveChange> pending[SIDE_NUM];

	MoveCache() {
		for (auto& queue : pending)
			queue.reserve(MAX_MOVE);
	}

	void record(Square square, Piece color, bool undo) {
		const MoveChange change{undo ? color : Empty, undo ? Empty : color, static_cast<int8_t>(square.x()),
								static_cast<int8_t>(square.y())};
		for (auto& queue : pending) {
			if (!queue.empty() && change.contrary(queue.back()))
				queue.pop_back();
			else
				queue.push_back(change);
		}
	}
};

} // namespace Nnue
