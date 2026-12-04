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
#include "nnue/evaluator.h"
#include "nnue/nnue_accumulator.h"
#include <cmath>

namespace Nnue {
using Momoku::NNUE::Accumulator;
using Momoku::NNUE::loadNetwork;
using Momoku::NNUE::Weight;

namespace {
std::mutex loadMutex;
std::shared_ptr<const Weight> loadedWeight;
std::atomic<bool> active{false};
} // namespace

Evaluator::Evaluator(std::shared_ptr<const Weight> w)
	: weight(std::move(w)),
	  accumulators{std::make_unique<Accumulator>(*weight), std::make_unique<Accumulator>(*weight)} {}

Evaluator::~Evaluator() = default;

void Evaluator::syncWithBoard(const Position& pos) {
	for (Piece side : {P1, P2}) {
		moveCache.pending[side].clear();
		accumulators[side]->clear(*weight);
	}
	for (int ply = 0; ply < pos.cntMove(); ++ply)
		beforeMove(static_cast<Piece>(ply & 1), pos.moveAt(ply));
}

Accumulator& Evaluator::flushMoveCache(Piece side) {
	auto& acc = *accumulators[side];
	for (const auto& change : moveCache.pending[side]) {
		if (change.oldColor == Empty)
			acc.move(*weight, change.newColor ^ side, change.x, change.y);
		else
			acc.undo();
	}
	moveCache.pending[side].clear();
	return acc;
}

void refreshEvaluator(std::unique_ptr<Evaluator>& evaluator) {
	std::lock_guard lock(loadMutex);
	if (!loadedWeight)
		evaluator.reset();
	else if (!evaluator || !evaluator->uses(loadedWeight))
		evaluator = std::make_unique<Evaluator>(loadedWeight);
}

} // namespace Nnue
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
			loadedWeight.reset();
			active.store(false, std::memory_order_release);
		} else {
			loadedWeight = loadNetwork(path.c_str());
			active.store(true, std::memory_order_release);
		}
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

#ifdef MOMOKU_RAPFI_NNUE
int Nnue::Evaluator::evaluate(Piece side, float* wdl) {
	auto [win, loss, draw] = flushMoveCache(side).evaluateValue(*weight);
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

void Nnue::Evaluator::evaluatePolicy(Piece side, const Square* candidates, int count, float* scores) {
	int indices[MAX_MOVE];
	for (int i = 0; i < count; ++i)
		indices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	flushMoveCache(side).evaluatePolicy(*weight, indices, count, scores);
}

namespace {
// Protocol/debug calls on unbound boards use a standalone evaluator. Search
// boards always have their worker's evaluator, so this is not a node hot path.
std::unique_ptr<Nnue::Evaluator> standaloneEvaluator(const Position& pos) {
	std::unique_ptr<Nnue::Evaluator> evaluator;
	Nnue::refreshEvaluator(evaluator);
	if (!evaluator)
		throw std::runtime_error("NNUE is disabled");
	evaluator->syncWithBoard(pos);
	return evaluator;
}
} // namespace
#endif

int Nnue::evaluate(const Position& pos, float* wdl) {
#ifdef MOMOKU_RAPFI_NNUE
	if (auto* evaluator = pos.nnueEvaluator())
		return evaluator->evaluate(pos.side_to_move(), wdl);
	return standaloneEvaluator(pos)->evaluate(pos.side_to_move(), wdl);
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
	if (auto* evaluator = pos.nnueEvaluator())
		evaluator->evaluatePolicy(pos.side_to_move(), candidates, count, outScores);
	else
		standaloneEvaluator(pos)->evaluatePolicy(pos.side_to_move(), candidates, count, outScores);
	return true;
#else
	(void)pos;
	(void)candidates;
	(void)count;
	(void)outScores;
	return false;
#endif
}
