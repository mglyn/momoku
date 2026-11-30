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
#include "rapfi_bridge.h"

namespace {

using Handle = std::unique_ptr<void, decltype(&momoku_nnue_destroy)>;

std::mutex loadMutex;
Handle anchor(nullptr, momoku_nnue_destroy);
std::string weightPath;
std::atomic<size_t> generation{0};
std::atomic<bool> active{false};

Handle createHandle(const std::string& path) {
	char error[1024]{};
	Handle handle(momoku_nnue_create(path.c_str(), error, sizeof(error)), momoku_nnue_destroy);
	if (!handle)
		throw std::runtime_error(error);
	return handle;
}

void* threadEvaluator() {
	thread_local Handle handle(nullptr, momoku_nnue_destroy);
	thread_local size_t loadedGeneration = 0;

	const size_t currentGen = generation.load(std::memory_order_acquire);
	if (loadedGeneration != currentGen || !handle) {
		std::string localPath;
		{
			std::lock_guard<std::mutex> lock(loadMutex);
			localPath = weightPath;
		}
		handle = createHandle(localPath);
		loadedGeneration = currentGen;
	}
	return handle.get();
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

const char* Nnue::isa() {
#ifdef MOMOKU_RAPFI_NNUE
	return momoku_nnue_isa();
#else
	return "disabled";
#endif
}

bool Nnue::load(const std::string& path, std::string& error) {
#ifdef MOMOKU_RAPFI_NNUE
	try {
		std::lock_guard<std::mutex> lock(loadMutex);
		if (path == "<internal>" || path == "default") {
			anchor.reset();
			weightPath.clear();
			active.store(false, std::memory_order_release);
		} else {
			auto next = createHandle(path);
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

int Nnue::evaluate(const Position& pos) {
#ifdef MOMOKU_RAPFI_NNUE
	int moves[MAX_MOVE];
	const int count = extractMoves(pos, moves);
	const int raw = momoku_nnue_value(threadEvaluator(), moves, count);
	return std::clamp(raw, -VALUE_MATE_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1);
#else
	(void)pos;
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
	momoku_nnue_policy(threadEvaluator(), moves, moveCount, candIndices, count, outScores);
	return true;
#else
	(void)pos;
	(void)candidates;
	(void)count;
	(void)outScores;
	return false;
#endif
}
