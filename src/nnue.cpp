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
#include <string>
#include <variant>

#include "nnue/mix10/accumulator.h"
#include "nnue/model.h"
#include "nnue/nnue_accumulator.h"

namespace {

using Momoku::NNUE::Accumulator;
using Momoku::NNUE::ArchKind;
using Momoku::NNUE::archKindName;
using Momoku::NNUE::cloneWeightForHugePages;
using Momoku::NNUE::isWeightLoaded;
using Momoku::NNUE::LargePageDeleter;
using Momoku::NNUE::loadModel;
using Momoku::NNUE::makeLargeUniqueIf;
using Momoku::NNUE::Weight;
using Momoku::NNUE::weightIdentity;
using Momoku::NNUE::WeightVariant;
namespace mix10 = Momoku::NNUE::mix10;

bool isInternalToken(const std::string& path) {
	return path == "<internal>" || path == "default";
}

Momoku::NNUE::EvalTier toInternalTier(Nnue::EvalTier tier) noexcept {
	return tier == Nnue::EvalTier::Small ? Momoku::NNUE::EvalTier::Small : Momoku::NNUE::EvalTier::Large;
}

// Per-perspective incremental evaluator supporting Mix9sVQ, Mix10-64, and Mix10-96.
// Only allocates the active architecture's Accumulator so Mix9sVQ memory footprint
// and hot-path codegen remain completely unchanged.
struct PerspectiveSlot {
	using Mix9AccPtr = std::unique_ptr<Accumulator, LargePageDeleter<Accumulator>>;
	using Mix10Acc64Ptr = std::unique_ptr<mix10::Accumulator<64>, LargePageDeleter<mix10::Accumulator<64>>>;
	using Mix10Acc96Ptr = std::unique_ptr<mix10::Accumulator<96>, LargePageDeleter<mix10::Accumulator<96>>>;

	struct Mix9State {
		std::shared_ptr<const Weight> weight;
		Mix9AccPtr acc;
	};
	struct Mix10State64 {
		std::shared_ptr<const mix10::Weight<64>> weight;
		Mix10Acc64Ptr acc;
	};
	struct Mix10State96 {
		std::shared_ptr<const mix10::Weight<96>> weight;
		Mix10Acc96Ptr acc;
	};

	std::variant<Mix9State, Mix10State64, Mix10State96> state;
	Square moves[MAX_MOVE]{};
	int length = 0;

	PerspectiveSlot(const WeightVariant& weight, bool useEvalHp) : state(makeState(weight, useEvalHp)) {}

	static std::variant<Mix9State, Mix10State64, Mix10State96> makeState(const WeightVariant& weight, bool useEvalHp) {
		return std::visit(
			[&](const auto& sp) -> std::variant<Mix9State, Mix10State64, Mix10State96> {
				using PtrT = std::decay_t<decltype(sp)>;
				if constexpr (std::is_same_v<PtrT, std::shared_ptr<const Weight>>) {
					auto acc = makeLargeUniqueIf<Accumulator>(useEvalHp, *sp);
					return Mix9State{sp, std::move(acc)};
				} else if constexpr (std::is_same_v<PtrT, std::shared_ptr<const mix10::Weight<64>>>) {
					auto acc = makeLargeUniqueIf<mix10::Accumulator<64>>(useEvalHp, *sp);
					return Mix10State64{sp, std::move(acc)};
				} else {
					auto acc = makeLargeUniqueIf<mix10::Accumulator<96>>(useEvalHp, *sp);
					return Mix10State96{sp, std::move(acc)};
				}
			},
			weight);
	}

	void sync(const Position& pos, int side) {
		const int count = pos.cntMove();
		const int limit = std::min(count, length);
		int common = 0;
		while (common < limit && moves[common] == pos.moveAt(common))
			++common;

		std::visit(
			[&](auto& s) {
				for (int ply = length; ply > common; --ply)
					s.acc->undo();
				for (int ply = common; ply < count; ++ply) {
					const Square sq = pos.moveAt(ply);
					s.acc->move(*s.weight, (ply & 1) ^ side, sq.x(), sq.y());
					moves[ply] = sq;
				}
			},
			state);
		length = count;
	}

	std::tuple<float, float, float> evaluateValue(const Position& pos, int side, Nnue::EvalTier tier) {
		sync(pos, side);
		const auto internalTier = toInternalTier(tier);
		return std::visit(
			[&](auto& s) -> std::tuple<float, float, float> {
				using StateT = std::decay_t<decltype(s)>;
				if constexpr (std::is_same_v<StateT, Mix9State>) {
					return s.acc->evaluateValue(*s.weight);
				} else {
					return s.acc->evaluateValue(*s.weight, internalTier);
				}
			},
			state);
	}

	void evaluatePolicy(const Position& pos, int side, const int* candIndices, int count, float* outScores,
						Nnue::EvalTier tier) {
		sync(pos, side);
		const auto internalTier = toInternalTier(tier);
		std::visit(
			[&](auto& s) {
				using StateT = std::decay_t<decltype(s)>;
				if constexpr (std::is_same_v<StateT, Mix9State>) {
					s.acc->evaluatePolicy(*s.weight, candIndices, count, outScores);
				} else {
					s.acc->evaluatePolicy(*s.weight, candIndices, count, outScores, internalTier);
				}
			},
			state);
	}
};

struct Evaluator {
	PerspectiveSlot slots[SIDE_NUM];

	Evaluator(const WeightVariant& blackWeight, const WeightVariant& whiteWeight, bool useEvalHp)
		: slots{PerspectiveSlot(blackWeight, useEvalHp), PerspectiveSlot(whiteWeight, useEvalHp)} {}
};

std::mutex loadMutex;
std::array<WeightVariant, SIDE_NUM> activeWeights{};
std::array<ArchKind, SIDE_NUM> activeArchKinds{ArchKind::Mix9sVQ, ArchKind::Mix9sVQ};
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
	const bool ready = isWeightLoaded(activeWeights[P1]) && isWeightLoaded(activeWeights[P2]);
	const uint32_t mask = ready ? (activeWeightRuleMasks[P1] & activeWeightRuleMasks[P2]) : 0u;
	activeRuleMask.store(mask, std::memory_order_release);
	active.store(ready, std::memory_order_release);
	generation.fetch_add(1, std::memory_order_release);
}

Evaluator& threadEvaluator() {
	thread_local std::unique_ptr<Evaluator> evaluator;
	thread_local size_t loadedGeneration = 0;

	const size_t currentGen = generation.load(std::memory_order_acquire);
	if (loadedGeneration != currentGen || !evaluator) {
		std::array<WeightVariant, SIDE_NUM> localWeights{};
		bool useEvalHp = false;
		{
			std::lock_guard<std::mutex> lock(loadMutex);
			if (!isWeightLoaded(activeWeights[P1]) || !isWeightLoaded(activeWeights[P2]))
				throw std::runtime_error("NNUE weights are not loaded");
			localWeights = activeWeights;
			useEvalHp = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
		}
		evaluator.reset();
		evaluator = std::make_unique<Evaluator>(localWeights[P1], localWeights[P2], useEvalHp);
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
	return isWeightLoaded(activeWeights[P1]) && isWeightLoaded(activeWeights[P2]) &&
		   weightIdentity(activeWeights[P1]) != weightIdentity(activeWeights[P2]);
}

const char* Nnue::isa() {
	return Momoku::NNUE::backend::isaName();
}

std::string Nnue::arch() {
	std::lock_guard<std::mutex> lock(loadMutex);
	if (!isWeightLoaded(activeWeights[P1]) || !isWeightLoaded(activeWeights[P2]))
		return "none";
	if (activeArchKinds[P1] == activeArchKinds[P2])
		return archKindName(activeArchKinds[P1]);
	return std::string(archKindName(activeArchKinds[P1])) + "+" + archKindName(activeArchKinds[P2]);
}

void Nnue::setHugePages(HugePageMode mode) {
	std::lock_guard<std::mutex> lock(loadMutex);
	const bool prevWeight = useWeightHugePagesFor(hugePageMode);
	const bool prevEval = useEvaluatorHugePagesFor(hugePageMode, configuredThreads);
	const bool nextWeight = useWeightHugePagesFor(mode);
	const bool nextEval = useEvaluatorHugePagesFor(mode, configuredThreads);
	const bool hasAnyWeight = isWeightLoaded(activeWeights[P1]) || isWeightLoaded(activeWeights[P2]);
	if (hasAnyWeight && prevWeight != nextWeight) {
		if (isWeightLoaded(activeWeights[P1]) &&
			weightIdentity(activeWeights[P1]) == weightIdentity(activeWeights[P2])) {
			auto cloned = cloneWeightForHugePages(activeWeights[P1], nextWeight);
			activeWeights[P1] = cloned;
			activeWeights[P2] = std::move(cloned);
		} else {
			if (isWeightLoaded(activeWeights[P1]))
				activeWeights[P1] = cloneWeightForHugePages(activeWeights[P1], nextWeight);
			if (isWeightLoaded(activeWeights[P2]))
				activeWeights[P2] = cloneWeightForHugePages(activeWeights[P2], nextWeight);
		}
	}
	hugePageMode = mode;
	if (isWeightLoaded(activeWeights[P1]) && isWeightLoaded(activeWeights[P2]) &&
		(prevWeight != nextWeight || prevEval != nextEval))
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
	if (isWeightLoaded(activeWeights[P1]) && isWeightLoaded(activeWeights[P2]) && prevEval != nextEval)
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
			activeArchKinds = {ArchKind::Mix9sVQ, ArchKind::Mix9sVQ};
			activeWeightRuleMasks = {};
		} else {
			auto loaded = loadModel(path.c_str(), ruleMaskBit(rule), useWeightHugePagesFor(hugePageMode));
			activeWeights[P1] = loaded.weight;
			activeWeights[P2] = std::move(loaded.weight);
			activeArchKinds[P1] = loaded.archKind;
			activeArchKinds[P2] = loaded.archKind;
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
			activeWeights[side] = {};
			activeArchKinds[side] = ArchKind::Mix9sVQ;
			activeWeightRuleMasks[side] = 0;
		} else {
			const uint32_t requiredBit = ruleMaskBit(rule);
			auto loaded = loadModel(path.c_str(), requiredBit, useWeightHugePagesFor(hugePageMode));
			const Piece other = ~side;
			if (isWeightLoaded(activeWeights[other]) && (activeWeightRuleMasks[other] & requiredBit) == 0) {
				activeWeights[other] = {};
				activeArchKinds[other] = ArchKind::Mix9sVQ;
				activeWeightRuleMasks[other] = 0;
			}
			activeWeights[side] = std::move(loaded.weight);
			activeArchKinds[side] = loaded.archKind;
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
			activeArchKinds = {ArchKind::Mix9sVQ, ArchKind::Mix9sVQ};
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
		auto loadedBlack = loadModel(blackPath.c_str(), requiredBit, useHp);
		auto loadedWhite = (whitePath == blackPath) ? loadedBlack : loadModel(whitePath.c_str(), requiredBit, useHp);
		activeWeights[P1] = std::move(loadedBlack.weight);
		activeWeights[P2] = std::move(loadedWhite.weight);
		activeArchKinds[P1] = loadedBlack.archKind;
		activeArchKinds[P2] = loadedWhite.archKind;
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
	if (!isWeightLoaded(activeWeights[P1]) && !isWeightLoaded(activeWeights[P2]))
		return;
	activeWeights = {};
	activeArchKinds = {ArchKind::Mix9sVQ, ArchKind::Mix9sVQ};
	activeWeightRuleMasks = {};
	refreshActiveStateLocked();
}

bool Nnue::unloadIfIncompatible(Rule rule) {
	std::lock_guard<std::mutex> lock(loadMutex);
	const uint32_t requiredBit = ruleMaskBit(rule);
	bool unloaded = false;
	for (int s = 0; s < SIDE_NUM; ++s) {
		if (isWeightLoaded(activeWeights[s]) && (activeWeightRuleMasks[s] & requiredBit) == 0) {
			activeWeights[s] = {};
			activeArchKinds[s] = ArchKind::Mix9sVQ;
			activeWeightRuleMasks[s] = 0;
			unloaded = true;
		}
	}
	if (unloaded)
		refreshActiveStateLocked();
	return unloaded;
}

struct Nnue::ScopedState::Impl {
	std::array<WeightVariant, SIDE_NUM> weights{};
	std::array<ArchKind, SIDE_NUM> archKinds{ArchKind::Mix9sVQ, ArchKind::Mix9sVQ};
	std::array<uint32_t, SIDE_NUM> ruleMasks{};
	Nnue::HugePageMode hugePages = Nnue::HugePageMode::Auto;
	size_t threads = 1;
};

Nnue::ScopedState::ScopedState() : impl_(std::make_unique<Impl>()) {
	std::lock_guard<std::mutex> lock(loadMutex);
	impl_->weights = activeWeights;
	impl_->archKinds = activeArchKinds;
	impl_->ruleMasks = activeWeightRuleMasks;
	impl_->hugePages = hugePageMode;
	impl_->threads = configuredThreads;
}

Nnue::ScopedState::~ScopedState() noexcept {
	if (!impl_)
		return;
	std::lock_guard<std::mutex> lock(loadMutex);
	const bool changed = activeWeights != impl_->weights || activeArchKinds != impl_->archKinds ||
						 activeWeightRuleMasks != impl_->ruleMasks || hugePageMode != impl_->hugePages ||
						 configuredThreads != impl_->threads;
	if (!changed)
		return;
	activeWeights = std::move(impl_->weights);
	activeArchKinds = impl_->archKinds;
	activeWeightRuleMasks = impl_->ruleMasks;
	hugePageMode = impl_->hugePages;
	configuredThreads = impl_->threads;
	refreshActiveStateLocked();
}

int Nnue::evaluate(const Position& pos, float* wdl, EvalTier tier) {
	auto& evaluator = threadEvaluator();
	const int side = pos.cntMove() & 1;
	auto [win, loss, draw] = evaluator.slots[side].evaluateValue(pos, side, tier);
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

bool Nnue::evaluatePolicy(const Position& pos, const Square* candidates, int count, float* outScores, EvalTier tier) {
	if (!enabled() || count <= 0)
		return false;
	int candIndices[MAX_MOVE];
	for (int i = 0; i < count; ++i)
		candIndices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	auto& evaluator = threadEvaluator();
	const int side = pos.cntMove() & 1;
	evaluator.slots[side].evaluatePolicy(pos, side, candIndices, count, outScores, tier);
	return true;
}
