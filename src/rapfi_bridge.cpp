// SPDX-License-Identifier: GPL-3.0-only
// Rapfi types stay inside this DLL: both engines define Board/StateInfo/Value.
#include "rapfi_bridge.h"
#include "config.h"
#include "eval/mix9svqnnue.h"
#include "game/board.h"
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <vector>
struct Context {
	Board board{15};
	Evaluation::mix9svq::Evaluator evaluator;
	std::vector<int> moves;
	Context(const char* path) : evaluator(15, FREESTYLE, 0, path, path) {
		board.newGame<FREESTYLE>();
		evaluator.initEmptyBoard();
	}
};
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
	size_t common = 0;
	while (common < c.moves.size() && common < size_t(count) && c.moves[common] == moves[common])
		++common;
	while (c.moves.size() > common) {
		int m = c.moves.back();
		c.board.undo<FREESTYLE, Board::MoveType::NO_EVAL>();
		c.evaluator.afterUndo(c.board, Pos(m % 15, m / 15));
		c.moves.pop_back();
	}
	for (int i = int(common); i < count; ++i) {
		Pos pos(moves[i] % 15, moves[i] / 15);
		c.evaluator.beforeMove(c.board, pos);
		c.board.move<FREESTYLE, Board::MoveType::NO_EVAL>(pos);
		c.moves.push_back(moves[i]);
	}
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
