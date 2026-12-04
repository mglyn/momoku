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
#include "nnue/move_cache.h"
#include "nnue/nnue_accumulator.h"
#include <cmath>

namespace Nnue {
namespace {
thread_local MoveCache* activeCache = nullptr;
} // namespace

using Momoku::NNUE::Accumulator;
using Momoku::NNUE::loadNetwork;
using Momoku::NNUE::Weight;

// Each perspective remembers the position it last evaluated. On a search
// branch, rewind to the common prefix and transform just the new stones.
class Evaluator {
  public:
	std::shared_ptr<const Weight> weight;
	Accumulator accumulators[2];
	int moves[2][225];
	int lengths[2]{};

	explicit Evaluator(const char* path)
		: weight(loadNetwork(path)), accumulators{Accumulator(*weight), Accumulator(*weight)} {}

	Accumulator& sync(const Position& pos) {
		const Piece side = pos.side_to_move();
		if (auto* cache = pos.nnueMoves; cache && cache == activeCache) {
			if (!cache->valid) {
				// Reconcile once when a search begins, or after a position
				// assignment / an evaluation of another board on this thread.
				for (Piece perspective : {P1, P2}) {
					cache->count[perspective] = 0;
					int common = 0;
					while (common < std::min(pos.cntMove(), lengths[perspective])) {
						const Square sq = pos.moveAt(common);
						if (moves[perspective][common] != sq.y() * RULE_BOARD_SIZE + sq.x())
							break;
						++common;
					}
					for (int ply = lengths[perspective]; ply > common; --ply) {
						const int cell = moves[perspective][ply - 1];
						const Square sq(cell % RULE_BOARD_SIZE, cell / RULE_BOARD_SIZE);
						cache->enqueue(perspective,
									   {static_cast<uint16_t>(sq._sq), static_cast<uint8_t>((ply - 1) & 1), true});
					}
					for (int ply = common; ply < pos.cntMove(); ++ply)
						cache->enqueue(perspective, {static_cast<uint16_t>(pos.moveAt(ply)._sq),
													 static_cast<uint8_t>(ply & 1), false});
				}
				cache->valid = true;
			}
			auto& acc = accumulators[side];
			for (int i = 0; i < cache->count[side]; ++i) {
				const auto change = cache->pending[side][i];
				if (change.undo) {
					acc.undo();
					--lengths[side];
				} else {
					const Square sq(change.square);
					acc.move(*weight, change.color ^ side, sq.x(), sq.y());
					moves[side][lengths[side]++] = sq.y() * RULE_BOARD_SIZE + sq.x();
				}
			}
			cache->count[side] = 0;
			return acc;
		}
		if (activeCache)
			activeCache->valid = false;
		int target[MAX_MOVE];
		const int count = pos.cntMove();
		for (int i = 0; i < count; ++i) {
			const Square sq = pos.moveAt(i);
			target[i] = sq.y() * RULE_BOARD_SIZE + sq.x();
		}
		return sync(target, count);
	}

  private:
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

namespace {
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
		if (activeCache)
			activeCache->valid = false;
		loadedGeneration = currentGen;
	}
	return *evaluator;
}

} // namespace

SearchSession::SearchSession(Position& pos) : position(pos) {
	assert(!activeCache && !position.nnueMoves);
	if (enabled()) {
		activeCache = &cache;
		position.nnueMoves = &cache;
	}
}

SearchSession::~SearchSession() {
	position.nnueMoves = nullptr;
	if (activeCache == &cache)
		activeCache = nullptr;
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
	int candIndices[MAX_MOVE];
	for (int i = 0; i < count; ++i)
		candIndices[i] = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
	auto& evaluator = threadEvaluator();
	evaluator.sync(pos).evaluatePolicy(*evaluator.weight, candIndices, count, outScores);
	return true;
#else
	(void)pos;
	(void)candidates;
	(void)count;
	(void)outScores;
	return false;
#endif
}
