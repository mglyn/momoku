// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2022 Rapfi developers
// Copyright (C) 2024-2026 Momoku contributors
//
// Worker ownership and board hooks follow Rapfi's Mix9SVQ evaluator.
#pragma once

#include "../common.h"
#include <memory>

class Position;

#ifdef MOMOKU_RAPFI_NNUE
#include "move_cache.h"
namespace Momoku::NNUE {
struct Weight;
class Accumulator;
} // namespace Momoku::NNUE

namespace Nnue {

// One evaluator per search worker. Like the board, it is only mutated by that
// worker; callers evaluating concurrently must use independent board copies.
class Evaluator {
  public:
	explicit Evaluator(std::shared_ptr<const Momoku::NNUE::Weight> weight);
	~Evaluator();
	void syncWithBoard(const Position& position);
	void beforeMove(Piece side, Square square) {
		moveCache.record(square, side, false);
	}
	void afterUndo(Piece side, Square square) {
		moveCache.record(square, side, true);
	}
	int evaluate(Piece side, float* wdl);
	void evaluatePolicy(Piece side, const Square* candidates, int count, float* scores);

	bool uses(const std::shared_ptr<const Momoku::NNUE::Weight>& other) const {
		return weight == other;
	}

  private:
	std::shared_ptr<const Momoku::NNUE::Weight> weight;
	std::unique_ptr<Momoku::NNUE::Accumulator> accumulators[SIDE_NUM];
	MoveCache moveCache;
	Momoku::NNUE::Accumulator& flushMoveCache(Piece side);
};

// Called when preparing a worker's root board, never in the node evaluation path.
void refreshEvaluator(std::unique_ptr<Evaluator>& evaluator);

} // namespace Nnue

#else

namespace Nnue {

// The classical build keeps the same board/worker interface. These empty
// hooks are visible to the compiler, so no NNUE work or dispatch is emitted.
class Evaluator {
  public:
	void syncWithBoard(const Position&) {}
	void beforeMove(Piece, Square) {}
	void afterUndo(Piece, Square) {}
};

inline void refreshEvaluator(std::unique_ptr<Evaluator>& evaluator) {
	evaluator.reset();
}

} // namespace Nnue

#endif
