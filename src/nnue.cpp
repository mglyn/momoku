// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "nnue.h"
#include "position.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>

#ifdef MOMOKU_RAPFI_NNUE
#include "nnue/nnue_accumulator.h"
#include <cmath>

namespace {

using Momoku::NNUE::Accumulator;
using Momoku::NNUE::loadNetwork;
using Momoku::NNUE::Weight;

// Each perspective remembers the position it last evaluated. On a search
// branch, rewind to the common prefix and transform just the new stones.
struct Evaluator {
	std::shared_ptr<const Weight> weight;
	Accumulator accumulators[2];
	int moves[2][225];
	int lengths[2]{};

	explicit Evaluator(const char* path)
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

std::mutex loadMutex;
std::unique_ptr<Evaluator> anchor;
std::string weightPath;
std::atomic<size_t> generation{0};
std::atomic<bool> active{false};

Evaluator& threadEvaluator() {
	thread_local std::unique_ptr<Evaluator> evaluator;
	thread_local size_t loadedGeneration = 0;

	const size_t currentGen = generation.load(std::memory_order_acquire);
	if (loadedGeneration != currentGen || !evaluator) {
		std::string localPath;
		{
			std::lock_guard<std::mutex> lock(loadMutex);
			localPath = weightPath;
		}
		evaluator = std::make_unique<Evaluator>(localPath.c_str());
		loadedGeneration = currentGen;
	}
	return *evaluator;
}

int extractMoves(const Position& pos, int* outMoves) {
	const int count = pos.cntMove();
	for (int i = 0; i < count; ++i) {
		const Square sq = pos.moveAt(i);
		outMoves[i] = sq.y() * RULE_BOARD_SIZE + sq.x();
	}
	return count;
}

} // namespace
#endif

bool Nnue::enabled() {
#ifdef MOMOKU_RAPFI_NNUE
	return active.load(std::memory_order_acquire);
#else
	return false;
#endif
}

#ifndef MOMOKU_RAPFI_NNUE
const char* Nnue::isa() {
	return "disabled";
}
#endif

bool Nnue::load(const std::string& path, std::string& error) {
#ifdef MOMOKU_RAPFI_NNUE
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		if (path == "<internal>" || path == "default") {
			anchor.reset();
			weightPath.clear();
			active.store(false, std::memory_order_release);
		} else {
			auto next = std::make_unique<Evaluator>(path.c_str());
			anchor = std::move(next);
			weightPath = path;
			active.store(true, std::memory_order_release);
		}
		generation.fetch_add(1, std::memory_order_release);
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
#else
	(void)path;
	error = "Rebuild with MOMOKU_RAPFI_NNUE=ON to load Rapfi weights";
	return false;
#endif
}

int Nnue::evaluate(const Position& pos, float* wdl) {
#ifdef MOMOKU_RAPFI_NNUE
	int moves[MAX_MOVE];
	const int count = extractMoves(pos, moves);
	auto& evaluator = threadEvaluator();
	auto [win, loss, draw] = evaluator.sync(moves, count).evaluateValue(*evaluator.weight);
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
	const int raw = static_cast<int>(std::clamp(200.0f * std::log(rate / (1.0f - rate)), -6000.0f, 6000.0f));
	return std::clamp(raw, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1);
#else
	(void)pos;
	(void)wdl;
	throw std::runtime_error("NNUE is disabled");
#endif
}

bool Nnue::evaluatePolicy(const Position& pos, const Square* candidates, int count, float* outScores) {
#ifdef MOMOKU_RAPFI_NNUE
	if (!enabled() || count <= 0)
		return false;
	int moves[MAX_MOVE];
	const int moveCount = extractMoves(pos, moves);
	int candIndices[MAX_MOVE];
	for (int i = 0; i < count; ++i)
		candIndices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	auto& evaluator = threadEvaluator();
	evaluator.sync(moves, moveCount).evaluatePolicy(*evaluator.weight, candIndices, count, outScores);
	return true;
#else
	(void)pos;
	(void)candidates;
	(void)count;
	(void)outScores;
	return false;
#endif
}
