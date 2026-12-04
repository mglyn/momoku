// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2022 Rapfi developers
// Copyright (C) 2024-2026 Momoku contributors
//
// Move/undo cancellation follows Rapfi's per-perspective move cache.
#pragma once

#include "../common.h"
#include <array>
#include <cassert>
#include <cstdint>

class Position;

namespace Nnue {

struct MoveChange {
	uint16_t square;
	uint8_t color;
	bool undo;
};

struct MoveCache {
	// The path from a previous leaf to a new leaf can contain up to
	// MAX_MOVE undos followed by MAX_MOVE moves.
	std::array<MoveChange, 2 * MAX_MOVE> pending[SIDE_NUM];
	int count[SIDE_NUM]{};
	bool valid = false;

	void enqueue(Piece perspective, MoveChange change) {
		auto& length = count[perspective];
		auto& queue = pending[perspective];
		if (length && queue[length - 1].square == change.square && queue[length - 1].color == change.color &&
			queue[length - 1].undo != change.undo)
			--length;
		else {
			assert(length < int(queue.size()));
			queue[length++] = change;
		}
	}

	void record(Square square, Piece color, bool undo) {
		if (!valid)
			return;
		const MoveChange change{static_cast<uint16_t>(square._sq), static_cast<uint8_t>(color), undo};
		enqueue(P1, change);
		enqueue(P2, change);
	}
};

// The evaluator stays thread-local. A search only borrows a move journal.
class SearchSession {
  public:
	explicit SearchSession(Position& position);
	~SearchSession();
	SearchSession(const SearchSession&) = delete;
	SearchSession& operator=(const SearchSession&) = delete;

  private:
	Position& position;
	MoveCache cache;
};

} // namespace Nnue
