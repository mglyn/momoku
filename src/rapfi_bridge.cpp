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
#include <cstdio>
#include <mutex>
#include <vector>

namespace {

struct Context {
	Board board{15};
	Evaluation::mix9svq::Evaluator evaluator;
	Evaluation::PolicyBuffer policyBuffer{15};
	std::vector<int> moves;

	explicit Context(const char* path) : evaluator(15, FREESTYLE, 0, path, path) {
		board.newGame<FREESTYLE>();
		evaluator.initEmptyBoard();
	}

	void syncMoves(const int* targetMoves, int count) {
		size_t common = 0;
		while (common < moves.size() && common < size_t(count) && moves[common] == targetMoves[common])
			++common;

		while (moves.size() > common) {
			const int m = moves.back();
			board.undo<FREESTYLE, Board::MoveType::NO_EVAL>();
			evaluator.afterUndo(board, Pos(m % 15, m / 15));
			moves.pop_back();
		}

		for (int i = int(common); i < count; ++i) {
			const Pos pos(targetMoves[i] % 15, targetMoves[i] / 15);
			evaluator.beforeMove(board, pos);
			board.move<FREESTYLE, Board::MoveType::NO_EVAL>(pos);
			moves.push_back(targetMoves[i]);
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
	auto result = c.evaluator.evaluateValue(c.board, Evaluation::ACC_LEVEL_BEST);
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
	c.policyBuffer.setComputeFlagForAllCell(c.board, false);
	for (int i = 0; i < candidateCount; ++i) {
		const int idx = candidates[i];
		c.policyBuffer.setComputeFlag(Pos(idx % 15, idx / 15), true);
	}
	c.evaluator.evaluatePolicy(c.board, c.policyBuffer, Evaluation::ACC_LEVEL_BEST);
	for (int i = 0; i < candidateCount; ++i) {
		outScores[i] = c.policyBuffer(candidates[i]);
	}
}
