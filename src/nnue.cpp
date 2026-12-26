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

#include "nnue/nnue_accumulator.h"

namespace {

using Momoku::NNUE::Accumulator;
using Momoku::NNUE::LargePageDeleter;
using Momoku::NNUE::loadNetwork;
using Momoku::NNUE::loadPolicyGaugeCalibration;
using Momoku::NNUE::makeLargeSharedIf;
using Momoku::NNUE::makeLargeUniqueIf;
using Momoku::NNUE::PolicyGaugeCalibration;
using Momoku::NNUE::Weight;

bool isInternalToken(const std::string& path) {
	return path == "<internal>" || path == "default";
}

bool isClearGaugeToken(const std::string& path) {
	return path.empty() || path == "<none>" || path == "none" || path == "<internal>" || path == "default";
}

// Each perspective remembers the position it last evaluated and owns a pointer to
// its side-to-move weight (shared for symmetric rules, distinct for Renju).
struct Evaluator {
	std::array<std::shared_ptr<const Weight>, SIDE_NUM> weights;
	std::shared_ptr<const PolicyGaugeCalibration> policyGauge;
	Accumulator accumulators[SIDE_NUM];
	Square moves[SIDE_NUM][MAX_MOVE];
	int lengths[SIDE_NUM]{};

	Evaluator(std::shared_ptr<const Weight> blackWeight, std::shared_ptr<const Weight> whiteWeight,
			  std::shared_ptr<const PolicyGaugeCalibration> gauge)
		: weights{std::move(blackWeight), std::move(whiteWeight)}, policyGauge(std::move(gauge)),
		  accumulators{Accumulator(*weights[P1]), Accumulator(*weights[P2])} {}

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

std::mutex loadMutex;
std::array<std::shared_ptr<const Weight>, SIDE_NUM> activeWeights{};
std::array<uint32_t, SIDE_NUM> activeWeightRuleMasks{};
std::array<std::string, SIDE_NUM> activeWeightSha256s{};
std::shared_ptr<const PolicyGaugeCalibration> activePolicyGauge;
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

void reconcilePolicyGaugeLocked() {
	if (!activePolicyGauge)
		return;
	const bool ready = activeWeights[P1] != nullptr && activeWeights[P2] != nullptr;
	if (!ready || activeWeightSha256s[P1] != activePolicyGauge->expectedWeightSha256 ||
		activeWeightSha256s[P2] != activePolicyGauge->expectedWeightSha256) {
		activePolicyGauge.reset();
	}
}

void refreshActiveStateLocked() {
	reconcilePolicyGaugeLocked();
	const bool ready = activeWeights[P1] != nullptr && activeWeights[P2] != nullptr;
	const uint32_t mask = ready ? (activeWeightRuleMasks[P1] & activeWeightRuleMasks[P2]) : 0u;
	activeRuleMask.store(mask, std::memory_order_release);
	active.store(ready, std::memory_order_release);
	generation.fetch_add(1, std::memory_order_release);
}

Evaluator& threadEvaluator() {
	thread_local std::unique_ptr<Evaluator, LargePageDeleter<Evaluator>> evaluator;
	thread_local size_t loadedGeneration = 0;

	const size_t currentGen = generation.load(std::memory_order_acquire);
	if (loadedGeneration != currentGen || !evaluator) {
		std::array<std::shared_ptr<const Weight>, SIDE_NUM> localWeights{};
		std::shared_ptr<const PolicyGaugeCalibration> localGauge;
		bool useEvalHp = false;
		{
			std::lock_guard<std::mutex> lock(loadMutex);
			if (!activeWeights[P1] || !activeWeights[P2])
				throw std::runtime_error("NNUE weights are not loaded");
			localWeights = activeWeights;
			localGauge = activePolicyGauge;
			useEvalHp = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
		}
		evaluator.reset();
		evaluator = makeLargeUniqueIf<Evaluator>(useEvalHp, std::move(localWeights[P1]), std::move(localWeights[P2]),
												 std::move(localGauge));
		loadedGeneration = currentGen;
	}
	return *evaluator;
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
	return activeWeights[P1] != nullptr && activeWeights[P2] != nullptr &&
		   activeWeights[P1].get() != activeWeights[P2].get();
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
	const bool hasAnyWeight = activeWeights[P1] != nullptr || activeWeights[P2] != nullptr;
	if (hasAnyWeight && prevWeight != nextWeight) {
		// Clone from the in-memory weight(s) so moving/removing the file on disk
		// cannot fail or abort a running engine when changing allocation mode.
		// Preserve pointer sharing when both sides use the same Weight instance.
		if (activeWeights[P1] && activeWeights[P1].get() == activeWeights[P2].get()) {
			auto cloned = makeLargeSharedIf<Weight>(nextWeight, *activeWeights[P1]);
			activeWeights[P1] = cloned;
			activeWeights[P2] = std::move(cloned);
		} else {
			if (activeWeights[P1])
				activeWeights[P1] = makeLargeSharedIf<Weight>(nextWeight, *activeWeights[P1]);
			if (activeWeights[P2])
				activeWeights[P2] = makeLargeSharedIf<Weight>(nextWeight, *activeWeights[P2]);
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
			activeWeightSha256s = {};
		} else {
			auto loaded = loadNetwork(path.c_str(), ruleMaskBit(rule), useWeightHugePagesFor(hugePageMode));
			activeWeights[P1] = loaded.weight;
			activeWeights[P2] = std::move(loaded.weight);
			activeWeightRuleMasks[P1] = loaded.ruleMask;
			activeWeightRuleMasks[P2] = loaded.ruleMask;
			activeWeightSha256s[P1] = loaded.sha256;
			activeWeightSha256s[P2] = std::move(loaded.sha256);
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
			activeWeightSha256s[side].clear();
		} else {
			const uint32_t requiredBit = ruleMaskBit(rule);
			auto loaded = loadNetwork(path.c_str(), requiredBit, useWeightHugePagesFor(hugePageMode));
			const Piece other = ~side;
			if (activeWeights[other] && (activeWeightRuleMasks[other] & requiredBit) == 0) {
				activeWeights[other].reset();
				activeWeightRuleMasks[other] = 0;
				activeWeightSha256s[other].clear();
			}
			activeWeights[side] = std::move(loaded.weight);
			activeWeightRuleMasks[side] = loaded.ruleMask;
			activeWeightSha256s[side] = std::move(loaded.sha256);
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
			activeWeightSha256s = {};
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
		activeWeights[P1] = std::move(loadedBlack.weight);
		activeWeights[P2] = std::move(loadedWhite.weight);
		activeWeightRuleMasks[P1] = loadedBlack.ruleMask;
		activeWeightRuleMasks[P2] = loadedWhite.ruleMask;
		activeWeightSha256s[P1] = std::move(loadedBlack.sha256);
		activeWeightSha256s[P2] = std::move(loadedWhite.sha256);
		refreshActiveStateLocked();
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
}

bool Nnue::loadPolicyGauge(const std::string& path, std::string& error) {
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		if (isClearGaugeToken(path)) {
			if (activePolicyGauge) {
				activePolicyGauge.reset();
				refreshActiveStateLocked();
			}
			error.clear();
			return true;
		}
		if (!activeWeights[P1] || !activeWeights[P2]) {
			error = "NNUEPolicyGaugeFile requires NNUEFile to be loaded first";
			return false;
		}
		auto gauge = loadPolicyGaugeCalibration(path.c_str());
		if (activeWeightSha256s[P1] != gauge->expectedWeightSha256) {
			error = "NNUEPolicyGaugeFile base_weight_sha256 (" + gauge->expectedWeightSha256.substr(0, 12) +
					") does not match loaded Black NNUE weight (" + activeWeightSha256s[P1].substr(0, 12) + ")";
			return false;
		}
		if (activeWeightSha256s[P2] != gauge->expectedWeightSha256) {
			error = "NNUEPolicyGaugeFile base_weight_sha256 (" + gauge->expectedWeightSha256.substr(0, 12) +
					") does not match loaded White NNUE weight (" + activeWeightSha256s[P2].substr(0, 12) + ")";
			return false;
		}
		activePolicyGauge = std::move(gauge);
		refreshActiveStateLocked();
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
}

void Nnue::clearPolicyGauge() {
	std::lock_guard<std::mutex> lock(loadMutex);
	if (!activePolicyGauge)
		return;
	activePolicyGauge.reset();
	refreshActiveStateLocked();
}

bool Nnue::hasPolicyGauge() {
	std::lock_guard<std::mutex> lock(loadMutex);
	return activePolicyGauge != nullptr;
}

void Nnue::unload() {
	std::lock_guard<std::mutex> lock(loadMutex);
	if (!activeWeights[P1] && !activeWeights[P2] && !activePolicyGauge)
		return;
	activeWeights = {};
	activeWeightRuleMasks = {};
	activeWeightSha256s = {};
	activePolicyGauge.reset();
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
			activeWeightSha256s[s].clear();
			unloaded = true;
		}
	}
	if (unloaded)
		refreshActiveStateLocked();
	return unloaded;
}

struct Nnue::ScopedState::Impl {
	std::array<std::shared_ptr<const Weight>, SIDE_NUM> weights{};
	std::array<uint32_t, SIDE_NUM> ruleMasks{};
	std::array<std::string, SIDE_NUM> weightSha256s{};
	std::shared_ptr<const PolicyGaugeCalibration> policyGauge;
	Nnue::HugePageMode hugePages = Nnue::HugePageMode::Auto;
	size_t threads = 1;
};

Nnue::ScopedState::ScopedState() : impl_(std::make_unique<Impl>()) {
	std::lock_guard<std::mutex> lock(loadMutex);
	impl_->weights = activeWeights;
	impl_->ruleMasks = activeWeightRuleMasks;
	impl_->weightSha256s = activeWeightSha256s;
	impl_->policyGauge = activePolicyGauge;
	impl_->hugePages = hugePageMode;
	impl_->threads = configuredThreads;
}

Nnue::ScopedState::~ScopedState() noexcept {
	if (!impl_)
		return;
	std::lock_guard<std::mutex> lock(loadMutex);
	const bool changed = activeWeights != impl_->weights || activeWeightRuleMasks != impl_->ruleMasks ||
						 activeWeightSha256s != impl_->weightSha256s || activePolicyGauge != impl_->policyGauge ||
						 hugePageMode != impl_->hugePages || configuredThreads != impl_->threads;
	if (!changed)
		return;
	activeWeights = std::move(impl_->weights);
	activeWeightRuleMasks = impl_->ruleMasks;
	activeWeightSha256s = std::move(impl_->weightSha256s);
	activePolicyGauge = std::move(impl_->policyGauge);
	hugePageMode = impl_->hugePages;
	configuredThreads = impl_->threads;
	refreshActiveStateLocked();
}

int Nnue::evaluate(const Position& pos, float* wdl) {
	auto& evaluator = threadEvaluator();
	const int side = pos.cntMove() & 1;
	auto [win, loss, draw] = evaluator.sync(pos).evaluateValue(*evaluator.weights[side]);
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

bool Nnue::evaluatePolicy(const Position& pos, const Square* candidates, int count, float* outScores,
						  float* outGaugeOffset) {
	if (outGaugeOffset)
		*outGaugeOffset = 0.0f;
	if (!enabled() || count <= 0)
		return false;
	int candIndices[MAX_MOVE];
	for (int i = 0; i < count; ++i)
		candIndices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	auto& evaluator = threadEvaluator();
	const int side = pos.cntMove() & 1;
	const PolicyGaugeCalibration* gauge = evaluator.policyGauge.get();
	evaluator.sync(pos).evaluatePolicy(*evaluator.weights[side], candIndices, count, outScores, gauge, outGaugeOffset);
	return true;
}
