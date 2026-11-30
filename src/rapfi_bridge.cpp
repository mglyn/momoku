// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Rapfi types stay inside this shared library: both engines define Board/StateInfo/Value.
#include "rapfi_bridge.h"

#include "config.h"
#include "eval/mix9svqnnue.h"
#include "game/board.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <mutex>

namespace {

// Evaluation::mix9svq::Evaluator only queries board.sideToMove() inside
// beforeMove(), afterUndo(), evaluateValue(), and evaluatePolicy(). Keeping two
// immutable proxy boards (one for BLACK to move, one for WHITE to move) avoids
// running Rapfi's full 15x15 pattern/bitboard/threat engine on every NNUE leaf
// evaluation while producing bit-identical value and policy outputs.
struct Context {
	Board sideProxy[2]{Board{15}, Board{15}};
	Evaluation::mix9svq::Evaluator evaluator;
	Evaluation::PolicyBuffer policyBuffer{15};
	int moves[225]{};
	int moveCount = 0;

	explicit Context(const char* path) : evaluator(15, FREESTYLE, 0, path, path) {
		sideProxy[0].newGame<FREESTYLE>();
		sideProxy[1].newGame<FREESTYLE>();
		sideProxy[1].move<FREESTYLE, Board::MoveType::NO_EVAL>(Pos(0, 0));
		assert(sideProxy[0].sideToMove() == BLACK);
		assert(sideProxy[1].sideToMove() == WHITE);
		evaluator.initEmptyBoard();
	}

	void syncMoves(const int* targetMoves, int count) {
		int common = 0;
		while (common < moveCount && common < count && moves[common] == targetMoves[common])
			++common;

		while (moveCount > common) {
			--moveCount;
			const int m = moves[moveCount];
			evaluator.afterUndo(sideProxy[moveCount & 1], Pos(m % 15, m / 15));
		}

		for (int i = common; i < count; ++i) {
			const int m = targetMoves[i];
			evaluator.beforeMove(sideProxy[moveCount & 1], Pos(m % 15, m / 15));
			moves[moveCount++] = m;
		}
	}
};

} // namespace

void* momoku_nnue_create(const char* path, char* error, int capacity) {
	try {
		static std::once_flag configured;
		std::call_once(configured, [] { Config::GeneralCfg.messageMode = MsgMode::NONE; });
		return new Context(path);
	} catch (const std::exception& e) {
		std::snprintf(error, capacity, "%s", e.what());
		return nullptr;
	}
}

void momoku_nnue_destroy(void* handle) {
	delete static_cast<Context*>(handle);
}

int momoku_nnue_probe(void* handle, const int* moves, int count, float* wdl) {
	auto& c = *static_cast<Context*>(handle);
	c.syncMoves(moves, count);
	auto result = c.evaluator.evaluateValue(c.sideProxy[c.moveCount & 1], Evaluation::ACC_LEVEL_BEST);
	if (wdl) {
		wdl[0] = result.win();
		wdl[1] = result.draw();
		wdl[2] = result.loss();
	}
	return result.value();
}

int momoku_nnue_value(void* handle, const int* moves, int count) {
	return momoku_nnue_probe(handle, moves, count, nullptr);
}

void momoku_nnue_policy(void* handle, const int* moves, int count, const int* candidates, int candidateCount,
						float* outScores) {
	if (candidateCount <= 0)
		return;
	auto& c = *static_cast<Context*>(handle);
	c.syncMoves(moves, count);
	c.policyBuffer.setComputeFlagForAllCell(c.sideProxy[0], false);
	for (int i = 0; i < candidateCount; ++i) {
		const int idx = candidates[i];
		c.policyBuffer.setComputeFlag(Pos(idx % 15, idx / 15), true);
	}
	c.evaluator.evaluatePolicy(c.sideProxy[c.moveCount & 1], c.policyBuffer, Evaluation::ACC_LEVEL_BEST);
	for (int i = 0; i < candidateCount; ++i) {
		outScores[i] = c.policyBuffer(candidates[i]);
	}
}
