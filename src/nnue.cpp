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

namespace Nnue {
using Momoku::NNUE::Accumulator;
using Momoku::NNUE::Weight;
namespace {
std::mutex loadMutex;
std::shared_ptr<const Weight> network;
std::atomic<size_t> generation{0};
std::atomic<bool> active{false};
} // namespace

class Evaluator {
  public:
	Evaluator(std::shared_ptr<const Weight> loaded, size_t version)
		: weight(std::move(loaded)), accumulators{Accumulator(*weight), Accumulator(*weight)}, version(version) {}

	static Evaluator& get(const Position& pos) {
		auto& state = pos.nnueEvaluator;
		if (!state || state->version != generation.load(std::memory_order_acquire)) {
			std::lock_guard lock(loadMutex);
			if (!network)
				throw std::runtime_error("NNUE is disabled");
			state.reset(new Evaluator(network, generation.load(std::memory_order_relaxed)));
			pos.nnuePrefix[P1] = pos.nnuePrefix[P2] = 0;
		}
		return *state;
	}

	Accumulator& sync(const Position& pos) {
		const Piece side = pos.side_to_move();
		Accumulator& acc = accumulators[side];
		int& ply = applied[side];
		for (; ply > pos.nnuePrefix[side]; --ply)
			acc.undo();
		for (; ply < pos.cntMove(); ++ply) {
			const Square sq = pos.moveAt(ply);
			acc.move(*weight, (ply & 1) ^ side, sq.x(), sq.y());
		}
		pos.nnuePrefix[side] = ply;
		return acc;
	}

	std::shared_ptr<const Weight> weight;

  private:
	Accumulator accumulators[SIDE_NUM];
	int applied[SIDE_NUM]{};
	size_t version;
};

void EvaluatorDeleter::operator()(Evaluator* state) const {
	delete state;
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
		network = (path == "<internal>" || path == "default") ? nullptr : Momoku::NNUE::loadNetwork(path.c_str());
		active.store(bool(network), std::memory_order_release);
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
	auto& evaluator = Evaluator::get(pos);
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
	auto& evaluator = Evaluator::get(pos);
	evaluator.sync(pos).evaluatePolicy(*evaluator.weight, candidates, count, outScores);
	return true;
#else
	(void)pos;
	(void)candidates;
	(void)count;
	(void)outScores;
	return false;
#endif
}
