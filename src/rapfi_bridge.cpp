// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "rapfi_bridge.h"
#include "nnue/nnue_accumulator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
using namespace Momoku::NNUE;

// Each perspective remembers the position it last evaluated. On a search
// branch, rewind to the common prefix and transform just the new stones.
struct Context {
	std::shared_ptr<const Weight> weight;
	Accumulator accumulators[2];
	int moves[2][225];
	int lengths[2]{};

	explicit Context(const char* path)
		: weight(loadNetwork(path)), accumulators{Accumulator(*weight), Accumulator(*weight)} {}

	Accumulator& sync(const int* target, int count) {
		int side = count & 1;
		auto& acc = accumulators[side];
		int common = 0;
		while (common < std::min(count, lengths[side]) && moves[side][common] == target[common])
			++common;
		for (int ply = lengths[side]; ply > common; --ply)
			acc.undo();
		for (int ply = common; ply < count; ++ply) {
			int cell = target[ply];
			acc.move(*weight, (ply & 1) ^ side, cell % 15, cell / 15);
			moves[side][ply] = cell;
		}
		lengths[side] = count;
		return acc;
	}
};
} // namespace

void* momoku_nnue_create(const char* path, char* error, int capacity) {
	try {
		return new Context(path);
	} catch (const std::exception& e) {
		if (error && capacity > 0)
			std::snprintf(error, capacity, "%s", e.what());
		return nullptr;
	}
}

void momoku_nnue_destroy(void* handle) {
	delete static_cast<Context*>(handle);
}

int momoku_nnue_probe(void* handle, const int* moves, int count, float* wdl) {
	auto& ctx = *static_cast<Context*>(handle);
	auto [win, loss, draw] = ctx.sync(moves, count).evaluateValue(*ctx.weight);
	const float peak = std::max({win, loss, draw});
	win = std::exp(win - peak);
	loss = std::exp(loss - peak);
	draw = std::exp(draw - peak);
	const float scale = 1.0f / (win + loss + draw);
	win *= scale;
	loss *= scale;
	draw *= scale;
	if (wdl) {
		wdl[0] = win;
		wdl[1] = draw;
		wdl[2] = loss;
	}
	const float rate = (win - loss + 1.0f) * 0.5f;
	return static_cast<int>(std::clamp(200.0f * std::log(rate / (1.0f - rate)), -6000.0f, 6000.0f));
}

int momoku_nnue_value(void* handle, const int* moves, int count) {
	return momoku_nnue_probe(handle, moves, count, nullptr);
}

void momoku_nnue_policy(void* handle, const int* moves, int count, const int* candidates, int candidateCount,
						float* scores) {
	if (candidateCount <= 0)
		return;
	auto& ctx = *static_cast<Context*>(handle);
	ctx.sync(moves, count).evaluatePolicy(*ctx.weight, candidates, candidateCount, scores);
}
