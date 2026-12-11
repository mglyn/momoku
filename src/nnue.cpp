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

#include "nnue/nnue_accumulator.h"
#include <cmath>

namespace {

using Momoku::NNUE::Accumulator;
using Momoku::NNUE::LargePageDeleter;
using Momoku::NNUE::loadNetwork;
using Momoku::NNUE::makeLargeSharedIf;
using Momoku::NNUE::makeLargeUniqueIf;
using Momoku::NNUE::Weight;

// Each perspective remembers the position it last evaluated. On a search
// branch, rewind to the common prefix and transform just the new stones.
struct Evaluator {
	std::shared_ptr<const Weight> weight;
	Accumulator accumulators[2];
	Square moves[2][MAX_MOVE];
	int lengths[2]{};

	explicit Evaluator(std::shared_ptr<const Weight> w)
		: weight(std::move(w)), accumulators{Accumulator(*weight), Accumulator(*weight)} {}

	Accumulator& sync(const Position& pos) {
		const int count = pos.cntMove();
		const int side = count & 1;
		auto& acc = accumulators[side];
		const int limit = std::min(count, lengths[side]);
		int common = 0;
		while (common < limit && moves[side][common] == pos.moveAt(common))
			++common;
		for (int ply = lengths[side]; ply > common; --ply)
			acc.undo();
		for (int ply = common; ply < count; ++ply) {
			const Square sq = pos.moveAt(ply);
			acc.move(*weight, (ply & 1) ^ side, sq.x(), sq.y());
			moves[side][ply] = sq;
		}
		lengths[side] = count;
		return acc;
	}
};

std::mutex loadMutex;
std::shared_ptr<const Weight> activeWeight;
Nnue::HugePageMode hugePageMode = Nnue::HugePageMode::Auto;
size_t configuredThreads = 1;
std::atomic<size_t> generation{0};
std::atomic<bool> active{false};

bool useWeightHugePagesFor(Nnue::HugePageMode mode) {
	return mode != Nnue::HugePageMode::Off;
}

bool useEvaluatorHugePagesFor(Nnue::HugePageMode mode, size_t threads) {
	return mode == Nnue::HugePageMode::On || (mode == Nnue::HugePageMode::Auto && threads <= 1);
}

Evaluator& threadEvaluator() {
	thread_local std::unique_ptr<Evaluator, LargePageDeleter<Evaluator>> evaluator;
	thread_local size_t loadedGeneration = 0;

	const size_t currentGen = generation.load(std::memory_order_acquire);
	if (loadedGeneration != currentGen || !evaluator) {
		std::shared_ptr<const Weight> localWeight;
		bool useEvalHp = false;
		{
			std::lock_guard<std::mutex> lock(loadMutex);
			if (!activeWeight)
				throw std::runtime_error("NNUE weights are not loaded");
			localWeight = activeWeight;
			useEvalHp = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
		}
		evaluator.reset();
		evaluator = makeLargeUniqueIf<Evaluator>(useEvalHp, std::move(localWeight));
		loadedGeneration = currentGen;
	}
	return *evaluator;
}

} // namespace

bool Nnue::enabled() {
	return active.load(std::memory_order_acquire);
}

const char* Nnue::isa() {
	return Momoku::NNUE::backend::isaName();
}

void Nnue::setHugePages(HugePageMode mode) {
	std::lock_guard<std::mutex> lock(loadMutex);
	const bool prevWeight = useWeightHugePagesFor(hugePageMode);
	const bool prevEval = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
	const bool nextWeight = useWeightHugePagesFor(mode);
	const bool nextEval = useEvaluatorHugePagesFor(mode, configuredThreads);
	if (activeWeight && prevWeight != nextWeight) {
		// Clone from the in-memory weight so moving/removing the file on disk
		// cannot fail or abort a running engine when changing allocation mode.
		activeWeight = makeLargeSharedIf<Weight>(nextWeight, *activeWeight);
	}
	hugePageMode = mode;
	if (activeWeight && (prevWeight != nextWeight || prevEval != nextEval))
		generation.fetch_add(1, std::memory_order_release);
}

Nnue::HugePageMode Nnue::hugePages() {
	std::lock_guard<std::mutex> lock(loadMutex);
	return hugePageMode;
}

void Nnue::setThreadCount(size_t threads) {
	std::lock_guard<std::mutex> lock(loadMutex);
	const size_t nextThreads = std::max<size_t>(1, threads);
	const bool prevEval = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
	const bool nextEval = useEvaluatorHugePagesFor(hugePageMode, nextThreads);
	configuredThreads = nextThreads;
	if (activeWeight && prevEval != nextEval)
		generation.fetch_add(1, std::memory_order_release);
}

size_t Nnue::threadCount() {
	std::lock_guard<std::mutex> lock(loadMutex);
	return configuredThreads;
}

bool Nnue::load(const std::string& path, std::string& error) {
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		if (path == "<internal>" || path == "default") {
			activeWeight.reset();
			active.store(false, std::memory_order_release);
		} else {
			auto weight = loadNetwork(path.c_str(), useWeightHugePagesFor(hugePageMode));
			activeWeight = std::move(weight);
			active.store(true, std::memory_order_release);
		}
		generation.fetch_add(1, std::memory_order_release);
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
}

int Nnue::evaluate(const Position& pos, float* wdl) {
	auto& evaluator = threadEvaluator();
	auto [win, loss, draw] = evaluator.sync(pos).evaluateValue(*evaluator.weight);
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
}

bool Nnue::evaluatePolicy(const Position& pos, const Square* candidates, int count, float* outScores) {
	if (!enabled() || count <= 0)
		return false;
	int candIndices[MAX_MOVE];
	for (int i = 0; i < count; ++i)
		candIndices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	auto& evaluator = threadEvaluator();
	evaluator.sync(pos).evaluatePolicy(*evaluator.weight, candIndices, count, outScores);
	return true;
}
