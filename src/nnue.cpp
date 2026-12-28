// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "nnue.h"
#include "position.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "nnue/nnue_accumulator.h"

namespace {

using Momoku::NNUE::Accumulator;
using Momoku::NNUE::ArchKind;
using Momoku::NNUE::LargePageDeleter;
using Momoku::NNUE::loadNetwork;
using Momoku::NNUE::makeLargeSharedIf;
using Momoku::NNUE::makeLargeUniqueIf;
using Momoku::NNUE::Mix10Accumulator;
using Momoku::NNUE::Mix10StarWeight;
using Momoku::NNUE::Mix10Weight;
using Momoku::NNUE::Weight;

bool isInternalToken(const std::string& path) {
	return path == "<internal>" || path == "default";
}

struct WeightSlot {
	ArchKind arch = ArchKind::Mix9sVQ;
	std::shared_ptr<const Weight> mix9;
	std::shared_ptr<const Mix10Weight> mix10;
	std::shared_ptr<const Mix10StarWeight> mix10Star;

	explicit operator bool() const noexcept {
		return mix9 != nullptr || mix10 != nullptr || mix10Star != nullptr;
	}
	void reset() noexcept {
		arch = ArchKind::Mix9sVQ;
		mix9.reset();
		mix10.reset();
		mix10Star.reset();
	}
	bool sameAllocation(const WeightSlot& other) const noexcept {
		return arch == other.arch && mix9.get() == other.mix9.get() && mix10.get() == other.mix10.get() &&
			   mix10Star.get() == other.mix10Star.get();
	}
	bool operator==(const WeightSlot& other) const noexcept = default;
};

// Each perspective remembers the position it last evaluated and owns a pointer to
// its side-to-move weight (shared for symmetric rules, distinct for Renju).
struct Mix9Evaluator {
	std::array<std::shared_ptr<const Weight>, SIDE_NUM> weights;
	Accumulator accumulators[SIDE_NUM];
	Square moves[SIDE_NUM][MAX_MOVE];
	int lengths[SIDE_NUM]{};

	Mix9Evaluator(std::shared_ptr<const Weight> blackWeight, std::shared_ptr<const Weight> whiteWeight)
		: weights{std::move(blackWeight), std::move(whiteWeight)} {
		if (weights[P1])
			accumulators[P1].init(*weights[P1]);
		if (weights[P2])
			accumulators[P2].init(*weights[P2]);
	}

	Accumulator& sync(const Position& pos) {
		const int count = pos.cntMove();
		const int side = count & 1;
		auto& acc = accumulators[side];
		const Weight& weight = *weights[side];
		const int limit = std::min(count, lengths[side]);
		int common = 0;
		while (common < limit && moves[side][common] == pos.moveAt(common))
			++common;
		for (int ply = lengths[side]; ply > common; --ply)
			acc.undo();
		for (int ply = common; ply < count; ++ply) {
			const Square sq = pos.moveAt(ply);
			acc.move(weight, (ply & 1) ^ side, sq.x(), sq.y());
			moves[side][ply] = sq;
		}
		lengths[side] = count;
		return acc;
	}
};

struct Mix10Evaluator {
	std::array<std::shared_ptr<const Mix10Weight>, SIDE_NUM> weights;
	Mix10Accumulator accumulators[SIDE_NUM];
	Square moves[SIDE_NUM][MAX_MOVE];
	int lengths[SIDE_NUM]{};

	Mix10Evaluator(std::shared_ptr<const Mix10Weight> blackWeight, std::shared_ptr<const Mix10Weight> whiteWeight)
		: weights{std::move(blackWeight), std::move(whiteWeight)} {
		if (weights[P1])
			accumulators[P1].init(*weights[P1]);
		if (weights[P2])
			accumulators[P2].init(*weights[P2]);
	}

	Mix10Accumulator& sync(const Position& pos) {
		const int count = pos.cntMove();
		const int side = count & 1;
		auto& acc = accumulators[side];
		const Mix10Weight& weight = *weights[side];
		const int limit = std::min(count, lengths[side]);
		int common = 0;
		while (common < limit && moves[side][common] == pos.moveAt(common))
			++common;
		for (int ply = lengths[side]; ply > common; --ply)
			acc.undo();
		for (int ply = common; ply < count; ++ply) {
			const Square sq = pos.moveAt(ply);
			acc.move(weight, (ply & 1) ^ side, sq.x(), sq.y());
			moves[side][ply] = sq;
		}
		lengths[side] = count;
		return acc;
	}
};

struct Mix10StarEvaluator {
	std::array<std::shared_ptr<const Mix10StarWeight>, SIDE_NUM> weights;
	Mix10Accumulator accumulators[SIDE_NUM];
	Square moves[SIDE_NUM][MAX_MOVE];
	int lengths[SIDE_NUM]{};

	Mix10StarEvaluator(std::shared_ptr<const Mix10StarWeight> blackWeight,
					   std::shared_ptr<const Mix10StarWeight> whiteWeight)
		: weights{std::move(blackWeight), std::move(whiteWeight)} {
		if (weights[P1])
			accumulators[P1].init(*weights[P1]);
		if (weights[P2])
			accumulators[P2].init(*weights[P2]);
	}

	Mix10Accumulator& sync(const Position& pos) {
		const int count = pos.cntMove();
		const int side = count & 1;
		auto& acc = accumulators[side];
		const Mix10StarWeight& weight = *weights[side];
		const int limit = std::min(count, lengths[side]);
		int common = 0;
		while (common < limit && moves[side][common] == pos.moveAt(common))
			++common;
		for (int ply = lengths[side]; ply > common; --ply)
			acc.undo();
		for (int ply = common; ply < count; ++ply) {
			const Square sq = pos.moveAt(ply);
			acc.move(weight, (ply & 1) ^ side, sq.x(), sq.y());
			moves[side][ply] = sq;
		}
		lengths[side] = count;
		return acc;
	}
};

struct ThreadEvaluatorState {
	size_t loadedGeneration = 0;
	std::array<ArchKind, SIDE_NUM> sideArch{ArchKind::Mix9sVQ, ArchKind::Mix9sVQ};
	std::unique_ptr<Mix9Evaluator, LargePageDeleter<Mix9Evaluator>> mix9;
	std::unique_ptr<Mix10Evaluator, LargePageDeleter<Mix10Evaluator>> mix10;
	std::unique_ptr<Mix10StarEvaluator, LargePageDeleter<Mix10StarEvaluator>> mix10Star;
};

std::mutex loadMutex;
std::array<WeightSlot, SIDE_NUM> activeWeights{};
std::array<uint32_t, SIDE_NUM> activeWeightRuleMasks{};
Nnue::HugePageMode hugePageMode = Nnue::HugePageMode::Auto;
size_t configuredThreads = 1;
std::atomic<size_t> generation{0};
std::atomic<uint32_t> activeRuleMask{0};
std::atomic<bool> active{false};

bool useWeightHugePagesFor(Nnue::HugePageMode mode) {
	return mode != Nnue::HugePageMode::Off;
}

bool useEvaluatorHugePagesFor(Nnue::HugePageMode mode, size_t threads) {
	return mode == Nnue::HugePageMode::On || (mode == Nnue::HugePageMode::Auto && threads <= 1);
}

void refreshActiveStateLocked() {
	const bool ready = static_cast<bool>(activeWeights[P1]) && static_cast<bool>(activeWeights[P2]);
	const uint32_t mask = ready ? (activeWeightRuleMasks[P1] & activeWeightRuleMasks[P2]) : 0u;
	activeRuleMask.store(mask, std::memory_order_release);
	active.store(ready, std::memory_order_release);
	generation.fetch_add(1, std::memory_order_release);
}

WeightSlot cloneSlot(const WeightSlot& slot, bool useHugePages) {
	WeightSlot out;
	out.arch = slot.arch;
	if (slot.arch == ArchKind::Mix10 && slot.mix10)
		out.mix10 = makeLargeSharedIf<Mix10Weight>(useHugePages, *slot.mix10);
	else if (slot.arch == ArchKind::Mix10Star && slot.mix10Star)
		out.mix10Star = makeLargeSharedIf<Mix10StarWeight>(useHugePages, *slot.mix10Star);
	else if (slot.mix9)
		out.mix9 = makeLargeSharedIf<Weight>(useHugePages, *slot.mix9);
	return out;
}

WeightSlot slotFromLoaded(const Momoku::NNUE::LoadedNetwork& loaded) {
	WeightSlot slot;
	slot.arch = loaded.arch;
	slot.mix9 = loaded.weight;
	slot.mix10 = loaded.mix10Weight;
	slot.mix10Star = loaded.mix10StarWeight;
	return slot;
}

ThreadEvaluatorState& threadEvaluatorState() {
	thread_local ThreadEvaluatorState state;

	const size_t currentGen = generation.load(std::memory_order_acquire);
	if (state.loadedGeneration != currentGen || (!state.mix9 && !state.mix10 && !state.mix10Star)) {
		std::array<WeightSlot, SIDE_NUM> localWeights{};
		bool useEvalHp = false;
		{
			std::lock_guard<std::mutex> lock(loadMutex);
			if (!activeWeights[P1] || !activeWeights[P2])
				throw std::runtime_error("NNUE weights are not loaded");
			localWeights = activeWeights;
			useEvalHp = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
		}
		state.mix9.reset();
		state.mix10.reset();
		state.mix10Star.reset();
		state.sideArch = {localWeights[P1].arch, localWeights[P2].arch};
		if (localWeights[P1].mix9 || localWeights[P2].mix9)
			state.mix9 = makeLargeUniqueIf<Mix9Evaluator>(useEvalHp, std::move(localWeights[P1].mix9),
														  std::move(localWeights[P2].mix9));
		if (localWeights[P1].mix10 || localWeights[P2].mix10)
			state.mix10 = makeLargeUniqueIf<Mix10Evaluator>(useEvalHp, std::move(localWeights[P1].mix10),
															std::move(localWeights[P2].mix10));
		if (localWeights[P1].mix10Star || localWeights[P2].mix10Star)
			state.mix10Star = makeLargeUniqueIf<Mix10StarEvaluator>(useEvalHp, std::move(localWeights[P1].mix10Star),
																	std::move(localWeights[P2].mix10Star));
		state.loadedGeneration = currentGen;
	}
	return state;
}

int logitsToCp(float win, float loss, float draw, float* wdl) {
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

} // namespace

bool Nnue::enabled() {
	return active.load(std::memory_order_acquire);
}

uint32_t Nnue::loadedRuleMask() {
	return activeRuleMask.load(std::memory_order_acquire);
}

bool Nnue::supportsRule(Rule rule) {
	return enabled() && (loadedRuleMask() & ruleMaskBit(rule)) != 0;
}

bool Nnue::isDualWeight() {
	std::lock_guard<std::mutex> lock(loadMutex);
	return static_cast<bool>(activeWeights[P1]) && static_cast<bool>(activeWeights[P2]) &&
		   !activeWeights[P1].sameAllocation(activeWeights[P2]);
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
	const bool hasAnyWeight = static_cast<bool>(activeWeights[P1]) || static_cast<bool>(activeWeights[P2]);
	if (hasAnyWeight && prevWeight != nextWeight) {
		// Clone from the in-memory weight(s) so moving/removing the file on disk
		// cannot fail or abort a running engine when changing allocation mode.
		// Preserve pointer sharing when both sides use the same Weight instance.
		if (activeWeights[P1] && activeWeights[P1].sameAllocation(activeWeights[P2])) {
			WeightSlot cloned = cloneSlot(activeWeights[P1], nextWeight);
			activeWeights[P1] = cloned;
			activeWeights[P2] = std::move(cloned);
		} else {
			if (activeWeights[P1])
				activeWeights[P1] = cloneSlot(activeWeights[P1], nextWeight);
			if (activeWeights[P2])
				activeWeights[P2] = cloneSlot(activeWeights[P2], nextWeight);
		}
	}
	hugePageMode = mode;
	if (activeWeights[P1] && activeWeights[P2] && (prevWeight != nextWeight || prevEval != nextEval))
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
	if (activeWeights[P1] && activeWeights[P2] && prevEval != nextEval)
		generation.fetch_add(1, std::memory_order_release);
}

size_t Nnue::threadCount() {
	std::lock_guard<std::mutex> lock(loadMutex);
	return configuredThreads;
}

bool Nnue::load(const std::string& path, std::string& error, Rule rule) {
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		if (isInternalToken(path)) {
			activeWeights = {};
			activeWeightRuleMasks = {};
		} else {
			auto loaded = loadNetwork(path.c_str(), ruleMaskBit(rule), useWeightHugePagesFor(hugePageMode));
			WeightSlot slot = slotFromLoaded(loaded);
			activeWeights[P1] = slot;
			activeWeights[P2] = std::move(slot);
			activeWeightRuleMasks[P1] = loaded.ruleMask;
			activeWeightRuleMasks[P2] = loaded.ruleMask;
		}
		refreshActiveStateLocked();
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
}

bool Nnue::loadSide(Piece side, const std::string& path, std::string& error, Rule rule) {
	if (side != P1 && side != P2) {
		error = "Invalid NNUE weight side";
		return false;
	}
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		if (isInternalToken(path)) {
			activeWeights[side].reset();
			activeWeightRuleMasks[side] = 0;
		} else {
			const uint32_t requiredBit = ruleMaskBit(rule);
			auto loaded = loadNetwork(path.c_str(), requiredBit, useWeightHugePagesFor(hugePageMode));
			const Piece other = ~side;
			if (activeWeights[other] && (activeWeightRuleMasks[other] & requiredBit) == 0) {
				activeWeights[other].reset();
				activeWeightRuleMasks[other] = 0;
			}
			activeWeights[side] = slotFromLoaded(loaded);
			activeWeightRuleMasks[side] = loaded.ruleMask;
		}
		refreshActiveStateLocked();
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
}

bool Nnue::loadPair(const std::string& blackPath, const std::string& whitePath, std::string& error, Rule rule) {
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		const bool blackInternal = isInternalToken(blackPath);
		const bool whiteInternal = isInternalToken(whitePath);
		if (blackInternal && whiteInternal) {
			activeWeights = {};
			activeWeightRuleMasks = {};
			refreshActiveStateLocked();
			error.clear();
			return true;
		}
		if (blackInternal != whiteInternal) {
			error = "Both black and white NNUE weight paths must be specified";
			return false;
		}
		const uint32_t requiredBit = ruleMaskBit(rule);
		const bool useHp = useWeightHugePagesFor(hugePageMode);
		auto loadedBlack = loadNetwork(blackPath.c_str(), requiredBit, useHp);
		auto loadedWhite = (whitePath == blackPath) ? loadedBlack : loadNetwork(whitePath.c_str(), requiredBit, useHp);
		activeWeights[P1] = slotFromLoaded(loadedBlack);
		activeWeights[P2] = slotFromLoaded(loadedWhite);
		activeWeightRuleMasks[P1] = loadedBlack.ruleMask;
		activeWeightRuleMasks[P2] = loadedWhite.ruleMask;
		refreshActiveStateLocked();
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
}

void Nnue::unload() {
	std::lock_guard<std::mutex> lock(loadMutex);
	if (!activeWeights[P1] && !activeWeights[P2])
		return;
	activeWeights = {};
	activeWeightRuleMasks = {};
	refreshActiveStateLocked();
}

bool Nnue::unloadIfIncompatible(Rule rule) {
	std::lock_guard<std::mutex> lock(loadMutex);
	const uint32_t requiredBit = ruleMaskBit(rule);
	bool unloaded = false;
	for (int s = 0; s < SIDE_NUM; ++s) {
		if (activeWeights[s] && (activeWeightRuleMasks[s] & requiredBit) == 0) {
			activeWeights[s].reset();
			activeWeightRuleMasks[s] = 0;
			unloaded = true;
		}
	}
	if (unloaded)
		refreshActiveStateLocked();
	return unloaded;
}

struct Nnue::ScopedState::Impl {
	std::array<WeightSlot, SIDE_NUM> weights{};
	std::array<uint32_t, SIDE_NUM> ruleMasks{};
	Nnue::HugePageMode hugePages = Nnue::HugePageMode::Auto;
	size_t threads = 1;
};

Nnue::ScopedState::ScopedState() : impl_(std::make_unique<Impl>()) {
	std::lock_guard<std::mutex> lock(loadMutex);
	impl_->weights = activeWeights;
	impl_->ruleMasks = activeWeightRuleMasks;
	impl_->hugePages = hugePageMode;
	impl_->threads = configuredThreads;
}

Nnue::ScopedState::~ScopedState() noexcept {
	if (!impl_)
		return;
	std::lock_guard<std::mutex> lock(loadMutex);
	const bool changed = activeWeights != impl_->weights || activeWeightRuleMasks != impl_->ruleMasks ||
						 hugePageMode != impl_->hugePages || configuredThreads != impl_->threads;
	if (!changed)
		return;
	activeWeights = std::move(impl_->weights);
	activeWeightRuleMasks = impl_->ruleMasks;
	hugePageMode = impl_->hugePages;
	configuredThreads = impl_->threads;
	refreshActiveStateLocked();
}

int Nnue::evaluate(const Position& pos, float* wdl) {
	auto& state = threadEvaluatorState();
	const int side = pos.cntMove() & 1;
	float win = 0.0f, loss = 0.0f, draw = 0.0f;
	if (state.sideArch[side] == ArchKind::Mix9sVQ) {
		auto& eval = *state.mix9;
		std::tie(win, loss, draw) = eval.sync(pos).evaluateValue(*eval.weights[side]);
	} else if (state.sideArch[side] == ArchKind::Mix10) {
		auto& eval = *state.mix10;
		std::tie(win, loss, draw) = eval.sync(pos).evaluateValue(*eval.weights[side]);
	} else {
		auto& eval = *state.mix10Star;
		std::tie(win, loss, draw) = eval.sync(pos).evaluateValue(*eval.weights[side]);
	}
	return logitsToCp(win, loss, draw, wdl);
}

int Nnue::evaluateRaw(const Position& pos, float rawLogits[4], float* wdl) {
	auto& state = threadEvaluatorState();
	const int side = pos.cntMove() & 1;
	float win = 0.0f, loss = 0.0f, draw = 0.0f, gauge = 0.0f;
	if (state.sideArch[side] == ArchKind::Mix9sVQ) {
		auto& eval = *state.mix9;
		std::tie(win, loss, draw) = eval.sync(pos).evaluateValue(*eval.weights[side]);
	} else if (state.sideArch[side] == ArchKind::Mix10) {
		auto& eval = *state.mix10;
		const auto vals = eval.sync(pos).evaluateValueWithGauge(*eval.weights[side]);
		win = vals[0];
		loss = vals[1];
		draw = vals[2];
		gauge = vals[3];
	} else {
		auto& eval = *state.mix10Star;
		const auto vals = eval.sync(pos).evaluateValueWithGauge(*eval.weights[side]);
		win = vals[0];
		loss = vals[1];
		draw = vals[2];
		gauge = vals[3];
	}
	if (rawLogits) {
		rawLogits[0] = win;
		rawLogits[1] = loss;
		rawLogits[2] = draw;
		rawLogits[3] = gauge;
	}
	return logitsToCp(win, loss, draw, wdl);
}

bool Nnue::evaluatePolicy(const Position& pos, const Square* candidates, int count, float* outScores, Square ttMove) {
	if (!enabled() || count <= 0)
		return false;
	int stackIndices[MAX_MOVE];
	std::vector<int> heapIndices;
	int* candIndices = stackIndices;
	if (count > MAX_MOVE) {
		heapIndices.resize(static_cast<size_t>(count));
		candIndices = heapIndices.data();
	}
	for (int i = 0; i < count; ++i)
		candIndices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	auto& state = threadEvaluatorState();
	const int side = pos.cntMove() & 1;
	if (state.sideArch[side] == ArchKind::Mix9sVQ) {
		auto& eval = *state.mix9;
		eval.sync(pos).evaluatePolicy(*eval.weights[side], candIndices, count, outScores);
	} else if (state.sideArch[side] == ArchKind::Mix10) {
		auto& eval = *state.mix10;
		int ttIdx = -1;
		if (ttMove != Square::NONE && ttMove.is_ok()) {
			const int tx = ttMove.x();
			const int ty = ttMove.y();
			if (tx >= 0 && tx < RULE_BOARD_SIZE && ty >= 0 && ty < RULE_BOARD_SIZE)
				ttIdx = ty * RULE_BOARD_SIZE + tx;
		}
		eval.sync(pos).evaluatePolicy(*eval.weights[side], candIndices, count, outScores, ttIdx);
	} else {
		auto& eval = *state.mix10Star;
		eval.sync(pos).evaluatePolicy(*eval.weights[side], candIndices, count, outScores, -1);
	}
	return true;
}
