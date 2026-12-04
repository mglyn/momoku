// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "engine.h"
#include "misc.h"
#include "move.h"
#include "nnue.h"
#ifdef MOMOKU_RAPFI_NNUE
#include "nnue/evaluator.h"
#include <future>
#include <tuple>
#endif
#include "time_management.h"
#include "tt.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

class EngineTestAccess {
  public:
	static TimePoint search_time_budget(TimePoint turnLimit) {
		return Engine::search_time_budget(turnLimit);
	}

	static Value qsearch(Engine& engine, const std::vector<Square>& moves, Value alpha, Value beta) {
		engine.search_clear();

		Value result = VALUE_NONE;
		engine.threads.run_on_thread(0, [&] {
			Position position(RULE_BOARD_SIZE);
			for (Square move : moves)
				position.make_move(move);

#ifdef MOMOKU_RAPFI_NNUE
			std::unique_ptr<Nnue::Evaluator> evaluator;
			Nnue::refreshEvaluator(evaluator);
			position.bindEvaluator(evaluator.get());
#endif
			constexpr int STACK_PREFIX = 7;
			constexpr int STACK_SUFFIX = 2;
			std::array<Stack, MAX_PLY + STACK_PREFIX + STACK_SUFFIX> stack{};
			Stack* ss = stack.data() + STACK_PREFIX;
			for (int ply = 0; ply <= MAX_PLY + 1; ++ply) {
				(ss + ply)->ply = ply;
				(ss + ply)->pv = (ss + ply)->pvStorage.data();
			}

			Worker* worker = engine.threads.main_thread()->worker.get();
			worker->qnodes = 0;
			worker->params = SearchParams{};
			result = worker->qsearch(PV, position, ss, alpha, beta);
			testData[qn] = worker->qnodes;
		});
		engine.threads.wait_on_thread(0);
		return result;
	}
};

namespace {

constexpr std::size_t TEST_HASH_BYTES = 16ULL * 1024ULL * 1024ULL;

void check(bool condition, std::string_view message) {
	if (!condition)
		throw std::runtime_error(std::string(message));
}

#ifdef MOMOKU_RAPFI_NNUE
void test_nnue_branch_and_sparse_policy(const char* path) {
	std::string error;
	check(Nnue::load(path, error), error);
	const std::vector<std::vector<int>> branches{{}, {0}, {0, 224, 112, 1}, {0, 224, 111}, {14, 210}, {}, {14}};
	const std::array<Square, 4> candidates{Square(13, 14), Square(8, 0), Square(0, 1), Square(8, 0)};
	std::array<Square, 225> cells;
	for (int i = 0; i < 225; ++i)
		cells[i] = Square(i % 15, i / 15);
	for (const auto& moves : branches) {
		Position position(RULE_BOARD_SIZE);
		for (int cell : moves)
			position.make_move(cells[cell]);
		std::array<float, 4> sparse;
		std::array<float, 3> actualWdl;
		Nnue::evaluatePolicy(position, candidates.data(), candidates.size(), sparse.data());
		int actual = Nnue::evaluate(position, actualWdl.data());
		// A fresh thread owns a fresh evaluator, providing an independent full replay.
		auto expected = std::async(std::launch::async, [&] {
							std::array<float, 225> dense;
							std::array<float, 3> wdl;
							int value = Nnue::evaluate(position, wdl.data());
							Nnue::evaluatePolicy(position, cells.data(), cells.size(), dense.data());
							return std::make_tuple(value, wdl, dense);
						}).get();
		check(actual == std::get<0>(expected) && actualWdl == std::get<1>(expected),
			  "incremental NNUE differs from fresh replay");
		for (size_t i = 0; i < candidates.size(); ++i) {
			int cell = candidates[i].y() * RULE_BOARD_SIZE + candidates[i].x();
			check(sparse[i] == std::get<2>(expected)[cell], "sparse NNUE policy score or order differs");
		}
	}
}
void test_nnue_move_cache(const char* path) {
	Nnue::MoveCache cache;
	const Square center(7, 7);
	cache.record(center, P1, false);
	cache.record(center, P1, true);
	check(cache.pending[P1].size() == 0 && cache.pending[P2].size() == 0, "move/undo was not cancelled");
	cache.record(center, P1, false);
	cache.pending[P1].clear(); // P1 evaluated, P2 still has a pending move.
	cache.record(center, P1, true);
	check(cache.pending[P1].size() == 1 && cache.pending[P2].size() == 0, "perspective queues were not independent");
	cache.record(center, P1, false);
	check(cache.pending[P1].size() == 0 && cache.pending[P2].size() == 1, "undo/replay was not cancelled");
	cache.pending[P1].clear();
	cache.pending[P2].clear();
	for (int ply = 224; ply >= 0; --ply)
		cache.record(Square(ply % 15, ply / 15), static_cast<Piece>(ply & 1), true);
	for (int ply = 0; ply < 225; ++ply)
		cache.record(Square((ply + 1) % 15, ply / 15), static_cast<Piece>(ply & 1), false);
	check(cache.pending[P1].size() == 450 && cache.pending[P2].size() == 450, "full branch transition overflowed");

	std::string error;
	check(Nnue::load(path, error), error);
	Position tracked;
	auto verify = [&] {
		std::array<float, 3> actualWdl;
		std::array<float, 4> actualPolicy;
		const std::array<Square, 4> candidates{Square(13, 14), Square(8, 0), Square(0, 1), Square(8, 0)};
		check(Nnue::evaluatePolicy(tracked, candidates.data(), candidates.size(), actualPolicy.data()),
			  "queued policy disabled");
		const int actualValue = Nnue::evaluate(tracked, actualWdl.data());
		auto future = std::async(std::launch::async, [&] {
			Position fresh(tracked);
			std::array<float, 3> wdl;
			std::array<float, 4> policy;
			const int value = Nnue::evaluate(fresh, wdl.data());
			Nnue::evaluatePolicy(fresh, candidates.data(), candidates.size(), policy.data());
			check(Nnue::evaluate(tracked) == value, "sequential read from another thread changed the evaluation");
			return std::make_tuple(value, wdl, policy);
		});
		auto [value, wdl, policy] = future.get();
		check(actualValue == value && actualWdl == wdl && actualPolicy == policy,
			  "queued NNUE differs from independent full replay");
	};
	{
		std::unique_ptr<Nnue::Evaluator> evaluator;
		Nnue::refreshEvaluator(evaluator);
		tracked.bindEvaluator(evaluator.get());
		verify();
		for (const auto& moves :
			 std::vector<std::vector<int>>{{0}, {0, 224, 112, 1}, {0, 224, 111}, {14, 210}, {}, {14}}) {
			int common = 0;
			while (common < tracked.cntMove() && common < int(moves.size()) &&
				   tracked.moveAt(common) == Square(moves[common] % 15, moves[common] / 15))
				++common;
			while (tracked.cntMove() > common)
				tracked.undo();
			for (int ply = common; ply < int(moves.size()); ++ply)
				tracked.make_move(Square(moves[ply] % 15, moves[ply] / 15));
			verify();
			if (tracked.cntMove()) {
				Square last = tracked.moveAt(tracked.cntMove() - 1);
				tracked.undo();
				tracked.make_move(last);
				verify();
			}
		}
		Position other;
		other.make_move(center);
		other.make_move(Square(8, 8));
		tracked = other;
		verify();
		Position copy(tracked);
		check(!copy.nnueEvaluator(), "position copy borrowed another board's evaluator");
		std::unique_ptr<Nnue::Evaluator> otherEvaluator;
		Nnue::refreshEvaluator(otherEvaluator);
		other.bindEvaluator(otherEvaluator.get());
		other.make_move(Square(9, 8));
		(void)Nnue::evaluate(other); // Another board must not affect this evaluator.
		verify();
		other.undo();
		other.bindEvaluator(nullptr);
		// Leave many updates pending between evaluations, including at board
		// edges and with different flush schedules for the two perspectives.
		uint32_t random = 0x19A20;
		for (int step = 0; step < 600; ++step) {
			random = random * 1664525U + 1013904223U;
			// Do not continue a game through a winning move: Position's tactical
			// state assumes search stops when a five can be completed.
			if (tracked.cntMove() &&
				(tracked.full() || tracked.st().cntT[T5][P1] || tracked.st().cntT[T5][P2] || (random % 4 == 0)))
				tracked.undo();
			else {
				int cell = (random >> 8) % MAX_MOVE;
				while (tracked[Square(cell % 15, cell / 15)] != Empty)
					cell = (cell + 1) % MAX_MOVE;
				tracked.make_move(Square(cell % 15, cell / 15));
			}
			if (step % 7 == 0)
				(void)Nnue::evaluate(tracked);
			if (step % 19 == 0)
				verify();
		}
		verify();
		check(Nnue::load(path, error), error);
		tracked.bindEvaluator(nullptr);
		Nnue::refreshEvaluator(evaluator);
		tracked.bindEvaluator(evaluator.get());
		verify();
		check(Nnue::load("default", error), error);
		tracked.bindEvaluator(nullptr);
		Nnue::refreshEvaluator(evaluator);
		check(!evaluator, "disabled evaluator was retained");
		check(Nnue::load(path, error), error);
		tracked.bindEvaluator(nullptr);
		Nnue::refreshEvaluator(evaluator);
		tracked.bindEvaluator(evaluator.get());
		verify();
		tracked.bindEvaluator(nullptr);
	}
	verify();
	{
		std::unique_ptr<Nnue::Evaluator> evaluator;
		Nnue::refreshEvaluator(evaluator);
		tracked.bindEvaluator(evaluator.get());
		verify();
		tracked.bindEvaluator(nullptr);
	}
}

#endif

std::string square_name(Square square) {
	return std::to_string(square.x()) + ',' + std::to_string(square.y());
}

std::set<int> move_set(const std::vector<Square>& moves) {
	std::set<int> result;
	for (Square move : moves)
		result.insert(move._sq);
	return result;
}

void play(Position& position, const std::vector<Square>& moves) {
	for (Square move : moves)
		position.make_move(move);
}

void test_search_time_budget_reserves_protocol_margin() {
	check(EngineTestAccess::search_time_budget(0) == 0, "unlimited search acquired a deadline");
	check(EngineTestAccess::search_time_budget(1) == 1, "one-millisecond search lost its only millisecond");
	check(EngineTestAccess::search_time_budget(20) == 19, "short search reserve is not scaled down");
	check(EngineTestAccess::search_time_budget(100) == 95, "100 ms search reserve is not five percent");
	check(EngineTestAccess::search_time_budget(1'000) == 970, "1000 ms search does not reserve 30 ms");
	check(EngineTestAccess::search_time_budget(10'000) == 9'970, "long search reserve exceeds 30 ms");
}

void test_position_key_transposition() {
	// The two sequences reach the same coloured board and side-to-move through
	// different independent move orders. This is the minimum Zobrist/TT
	// transposition contract, not merely a make/undo round trip.
	const std::vector<Square> first{
		Square(7, 7),
		Square(8, 8),
		Square(7, 8),
		Square(8, 7),
	};
	const std::vector<Square> second{
		Square(7, 8),
		Square(8, 7),
		Square(7, 7),
		Square(8, 8),
	};

	Position left(RULE_BOARD_SIZE);
	Position right(RULE_BOARD_SIZE);
	play(left, first);
	play(right, second);

	check(left.side_to_move() == right.side_to_move(), "transposed positions disagree on side to move");
	check(left.key() == right.key(), "Zobrist key depends on move order");
	check(left.st().valueP1 == right.st().valueP1, "incremental evaluation depends on move order");
	for (int type = 0; type < FTYPE_NUM; ++type)
		for (int side = P1; side < SIDE_NUM; ++side)
			check(left.st().cntT[type][side] == right.st().cntT[type][side], "threat count depends on move order");

	check(move_set(genRootMove(left)) == move_set(genRootMove(right)), "root candidate set depends on move order");
}

void test_transposition_table_probe_and_cluster() {
	TranspositionTable table;
	table.resize(TEST_HASH_BYTES);
	table.clear();

	constexpr Key key = 0xA1B2C3D4E5F6BEEFULL;
	auto [initialHit, initialData, initialWriter] = table.probe(key);
	check(!initialHit, "empty TT unexpectedly reports a hit");
	check(initialData.move == Square::NONE && initialData.value == VALUE_NONE, "empty TT returned non-empty data");

	initialWriter.write(key, 137, true, BOUND_EXACT, 9, Square(7, 7), -21, table.generation());
	auto [writtenHit, writtenData, unusedWriter] = table.probe(key);
	check(writtenHit, "TT misses immediately after write");
	check(writtenData.move == Square(7, 7), "TT move differs after write");
	check(writtenData.value == 137 && writtenData.eval == -21 && writtenData.depth == 9,
		  "TT score fields differ after write");
	check(writtenData.bound == BOUND_EXACT && writtenData.is_pv, "TT bound/PV fields differ after write");

	// A shallow non-exact replacement for the same key must keep the deeper
	// entry's score data while still refreshing an available move.
	unusedWriter.write(key, 71, false, BOUND_LOWER, 1, Square(6, 6), 99, table.generation());
	auto [preservedHit, preservedData, preservedWriter] = table.probe(key);
	check(preservedHit && preservedData.move == Square(6, 6), "TT shallow same-key write did not refresh the move");
	check(preservedData.value == 137 && preservedData.eval == -21 && preservedData.depth == 9 &&
			  preservedData.bound == BOUND_EXACT && preservedData.is_pv,
		  "TT shallow same-key write overwrote a deeper exact entry");

	// Exact entries take precedence even when they are shallower.
	preservedWriter.write(key, 42, false, BOUND_EXACT, 2, Square(5, 5), 7, table.generation());
	auto [exactHit, exactData, exactWriter] = table.probe(key);
	check(exactHit && exactData.move == Square(5, 5) && exactData.value == 42 && exactData.eval == 7 &&
			  exactData.depth == 2 && exactData.bound == BOUND_EXACT && !exactData.is_pv,
		  "TT exact same-key write did not replace the entry");

	// A one-bucket table makes the collision/replacement contract fully
	// deterministic, without a probabilistic key search against a 16 MiB TT.
	// The TT bucket deliberately uses a single 64-byte cache line in tt.cpp.
	TranspositionTable collisionTable;
	collisionTable.resize(64);
	const std::array<Key, 6> keys{
		0x1111111111110001ULL, 0x2222222222220002ULL, 0x3333333333330003ULL,
		0x4444444444440004ULL, 0x5555555555550005ULL, 0x6666666666660006ULL,
	};

	// Refill the five slots with strictly increasing depths. The shallowest key
	// must be the deterministic victim of the next collision.
	const std::array<int, 5> depths{5, 10, 15, 20, 25};
	for (std::size_t index = 0; index < depths.size(); ++index) {
		auto [hit, data, writer] = collisionTable.probe(keys[index]);
		check(!hit, "fresh key in TT collision fixture unexpectedly hits");
		writer.write(keys[index], Value(200 + index), false, BOUND_LOWER, depths[index],
					 Square(int(index), int(index + 1)), Value(-30 - int(index)), collisionTable.generation());
	}

	auto [replacementHit, replacementData, replacementWriter] = collisionTable.probe(keys[5]);
	check(!replacementHit, "sixth key in a full TT bucket unexpectedly hits");
	replacementWriter.write(keys[5], 303, false, BOUND_LOWER, 30, Square(5, 6), -33, collisionTable.generation());

	auto [evictedHit, evictedData, evictedWriter] = collisionTable.probe(keys[0]);
	check(!evictedHit, "TT collision did not evict the shallowest same-age entry");
	for (std::size_t index = 1; index < keys.size(); ++index) {
		auto [hit, data, writer] = collisionTable.probe(keys[index]);
		check(hit, "TT cluster lost a freshly written entry");
	}

	collisionTable.new_search();
	auto [agedHit, agedData, agedWriter] = collisionTable.probe(keys[5]);
	check(agedHit && agedData.move == Square(5, 6), "TT generation advance erased a live entry");

	table.clear();
	auto [clearedHit, clearedData, clearedWriter] = table.probe(key);
	check(!clearedHit, "TT clear did not remove entry");
}

struct SearchResult {
	bool gotBestmove = false;
	bool noMoves = false;
	Square bestMove = Square::NONE;
	Value score = VALUE_NONE;
	Value noMoveScore = VALUE_NONE;
	uint64_t nodes = 0;
	std::vector<Square> pv;
};

class SearchHarness {
	std::mutex mutex;
	SearchResult result;
	Engine engine;

	void reset_result() {
		std::lock_guard lock(mutex);
		result = {};
	}

  public:
	SearchHarness() : engine(TEST_HASH_BYTES) {
		engine.set_on_update_no_moves([this](const InfoShort& info) {
			std::lock_guard lock(mutex);
			result.noMoves = true;
			result.noMoveScore = info.score;
			result.score = info.score;
		});
		engine.set_on_update_full([this](const InfoFull& info) {
			if (info.multiPV != 1)
				return;
			std::lock_guard lock(mutex);
			result.score = info.score;
		});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([this](const std::vector<RootMove>& rootMoves) {
			std::lock_guard lock(mutex);
			result.gotBestmove = true;
			if (!rootMoves.empty() && !rootMoves.front().pv.empty()) {
				result.bestMove = rootMoves.front().pv.front();
				result.score = rootMoves.front().uciScore;
				result.pv = rootMoves.front().pv;
			}
		});

		check(engine.set_options("Threads", 1), "failed to set single-thread search");
		check(engine.set_options("timeout_turn", 0), "failed to disable time limit for search tests");
	}

	void configure(const std::string& name, size_t value) {
		check(engine.set_options(name, value), "invalid test option: " + name);
	}

	void clear() {
		engine.search_clear();
	}

	Value qsearch(const std::vector<Square>& moves, Value alpha, Value beta) {
		return EngineTestAccess::qsearch(engine, moves, alpha, beta);
	}

	SearchResult run(const std::vector<Square>& moves, std::size_t nodeLimit, bool clearBeforeSearch) {
		if (clearBeforeSearch)
			clear();
		reset_result();
		check(engine.set_options("nodes_limit", nodeLimit), "failed to set test node limit");
		engine.go(RULE_BOARD_SIZE, moves);
		engine.wait_for_search_finished();

		std::lock_guard lock(mutex);
		SearchResult snapshot = result;
		snapshot.nodes = engine.nodes_searched();
		return snapshot;
	}
};

void check_legal_bestmove(const std::vector<Square>& moves, const SearchResult& result, std::string_view context) {
	check(result.gotBestmove, std::string(context) + ": engine did not report bestmove");
	check(!result.noMoves, std::string(context) + ": engine unexpectedly reported no moves");
	Position position(RULE_BOARD_SIZE);
	play(position, moves);
	check(!position.notin(result.bestMove) && position[result.bestMove] == Empty,
		  std::string(context) + ": illegal bestmove " + square_name(result.bestMove));
	check(result.nodes > 0, std::string(context) + ": search did not visit a node");
	check(!result.pv.empty() && result.pv.front() == result.bestMove,
		  std::string(context) + ": bestmove and PV head differ");

	Position pvPosition(RULE_BOARD_SIZE);
	play(pvPosition, moves);
	for (std::size_t index = 0; index < result.pv.size(); ++index) {
		const Square move = result.pv[index];
		check(move != Square::NONE && !pvPosition.notin(move) && pvPosition[move] == Empty,
			  std::string(context) + ": PV contains an illegal move " + square_name(move) + " at ply " +
				  std::to_string(index));
		pvPosition.make_move(move);
	}
}

bool contains_move(const std::vector<Square>& moves, Square target) {
	return std::find(moves.begin(), moves.end(), target) != moves.end();
}

void test_t5_priority_matrix(SearchHarness& harness) {
	const std::vector<Square> ownWin{
		Square(0, 7), Square(14, 0), Square(1, 7), Square(14, 2),
		Square(2, 7), Square(12, 0), Square(3, 7), Square(12, 2),
	};
	const SearchResult ownWinResult = harness.run(ownWin, 256, true);
	check_legal_bestmove(ownWin, ownWinResult, "own T5");
	check(ownWinResult.bestMove == Square(4, 7), "own T5 was not played immediately");

	const std::vector<Square> singleDefense{
		Square(0, 7), Square(14, 0), Square(1, 7), Square(14, 1), Square(2, 7), Square(14, 2), Square(3, 7),
	};
	const SearchResult singleDefenseResult = harness.run(singleDefense, 256, true);
	check_legal_bestmove(singleDefense, singleDefenseResult, "single opponent T5");
	check(singleDefenseResult.bestMove == Square(4, 7), "single opponent T5 was not blocked");

	const std::vector<Square> doubleThreat{
		Square(3, 7), Square(0, 0), Square(4, 7), Square(0, 1), Square(5, 7), Square(0, 2), Square(6, 7),
	};
	const SearchResult doubleThreatResult = harness.run(doubleThreat, 256, true);
	check_legal_bestmove(doubleThreat, doubleThreatResult, "double opponent T5");
	check(doubleThreatResult.bestMove == Square(2, 7) || doubleThreatResult.bestMove == Square(7, 7),
		  "double opponent T5 returned a non-defense move");

	const std::vector<Square> ownWinOverDoubleThreat{
		Square(3, 7), Square(0, 0), Square(4, 7), Square(1, 0),	  Square(5, 7),
		Square(2, 0), Square(6, 7), Square(3, 0), Square(10, 10),
	};
	const SearchResult priorityResult = harness.run(ownWinOverDoubleThreat, 256, true);
	check_legal_bestmove(ownWinOverDoubleThreat, priorityResult, "own T5 over double opponent T5");
	check(priorityResult.bestMove == Square(4, 0), "own T5 did not take precedence over double opponent T5");
}

void test_forced_threat_classes(SearchHarness& harness) {
	const std::vector<Square> ownTH4{
		Square(3, 7), Square(14, 0), Square(4, 7), Square(14, 2), Square(5, 7), Square(14, 4),
	};
	Position ownTH4Position(RULE_BOARD_SIZE);
	play(ownTH4Position, ownTH4);
	check(ownTH4Position.type(P1, Square(2, 7)) == TH4 && ownTH4Position.type(P1, Square(6, 7)) == TH4,
		  "own TH4 fixture does not contain its two open-four moves");
	check(ownTH4Position.st().cntT[TH4][P1] == 2, "own TH4 fixture has an unexpected open-four count");
	const std::vector<Square> ownTH4Moves = genRootMove(ownTH4Position);
	check(move_set(ownTH4Moves) == move_set({Square(2, 7), Square(6, 7)}),
		  "own TH4 root move generation is not forced to open-four moves");
	const SearchResult ownTH4Result = harness.run(ownTH4, 1'024, true);
	check_legal_bestmove(ownTH4, ownTH4Result, "own TH4");
	check(contains_move(ownTH4Moves, ownTH4Result.bestMove), "own TH4 search did not play an open-four move");

	const std::vector<Square> blockTH4{
		Square(0, 0), Square(3, 7), Square(2, 4), Square(4, 7), Square(4, 1), Square(5, 7),
	};
	Position blockTH4Position(RULE_BOARD_SIZE);
	play(blockTH4Position, blockTH4);
	check(blockTH4Position.type(P2, Square(2, 7)) == TH4 && blockTH4Position.type(P2, Square(6, 7)) == TH4,
		  "opponent TH4 fixture does not contain its two open-four moves");
	const std::vector<Square> blockTH4Moves = genRootMove(blockTH4Position);
	check(contains_move(blockTH4Moves, Square(2, 7)) && contains_move(blockTH4Moves, Square(6, 7)),
		  "opponent TH4 root move generation omitted an open-four block");
	for (Square move : blockTH4Moves)
		check(blockTH4Position.type(P1, move) >= T4 || blockTH4Position.type(P2, move) >= T4,
			  "opponent TH4 root move generation admitted a non-forcing move");
	const SearchResult blockTH4Result = harness.run(blockTH4, 1'024, true);
	check_legal_bestmove(blockTH4, blockTH4Result, "opponent TH4");
	check(blockTH4Position.type(P1, blockTH4Result.bestMove) >= T4 ||
			  blockTH4Position.type(P2, blockTH4Result.bestMove) >= T4,
		  "opponent TH4 search did not choose a forcing response");

	const std::vector<Square> doubleTH3{
		Square(6, 7), Square(0, 0), Square(8, 7), Square(2, 4), Square(7, 6), Square(4, 1), Square(7, 8), Square(6, 5),
	};
	Position doubleTH3Position(RULE_BOARD_SIZE);
	play(doubleTH3Position, doubleTH3);
	const Square centre(7, 7);
	check(doubleTH3Position.type(P1, centre) == TDH3, "double-three fixture centre is not TDH3");
	check(doubleTH3Position.st().cntT[TDH3][P1] >= 1, "double-three fixture has no TDH3 threat");
	check(contains_move(genRootMove(doubleTH3Position), centre),
		  "double-three move is missing from root move generation");
	const SearchResult doubleTH3Result = harness.run(doubleTH3, 2'048, true);
	check_legal_bestmove(doubleTH3, doubleTH3Result, "double TH3");
	check(doubleTH3Result.bestMove == centre,
		  "double-three search did not play the TDH3 move; got " + square_name(doubleTH3Result.bestMove));

	const std::vector<Square> t4h3{
		Square(4, 7), Square(3, 7), Square(5, 7), Square(0, 0), Square(6, 7),
		Square(2, 4), Square(7, 6), Square(4, 1), Square(7, 8), Square(6, 5),
	};
	Position t4h3Position(RULE_BOARD_SIZE);
	play(t4h3Position, t4h3);
	check(t4h3Position.type(P1, centre) == T4H3, "four-three fixture centre is not T4H3");
	check(t4h3Position.st().cntT[T4H3][P1] >= 1, "four-three fixture has no T4H3 threat");
	check(contains_move(genRootMove(t4h3Position), centre), "four-three move is missing from root move generation");
	const SearchResult t4h3Result = harness.run(t4h3, 2'048, true);
	check_legal_bestmove(t4h3, t4h3Result, "T4H3");
	check(t4h3Result.bestMove == centre,
		  "four-three search did not play the T4H3 move; got " + square_name(t4h3Result.bestMove));

	const std::vector<Square> defendT4H3{
		Square(3, 7), Square(4, 7), Square(0, 0), Square(5, 7), Square(2, 4),
		Square(6, 7), Square(4, 1), Square(7, 6), Square(6, 5), Square(7, 8),
	};
	Position defendT4H3Position(RULE_BOARD_SIZE);
	play(defendT4H3Position, defendT4H3);
	const std::vector<Square> defences{centre, Square(8, 7), Square(7, 5), Square(7, 9)};
	check(defendT4H3Position.type(P2, centre) == T4H3, "opponent four-three fixture centre is not T4H3");
	check(move_set(genRootMove(defendT4H3Position)) == move_set(defences),
		  "opponent four-three root generation did not produce exact defences");
	const SearchResult defendT4H3Result = harness.run(defendT4H3, 4'096, true);
	check_legal_bestmove(defendT4H3, defendT4H3Result, "opponent T4H3 defence");
	check(std::find(defences.begin(), defences.end(), defendT4H3Result.bestMove) != defences.end(),
		  "opponent four-three search played a non-defence move " + square_name(defendT4H3Result.bestMove));
}

void test_full_board_terminal_result(SearchHarness& harness) {
	std::vector<Square> fullBoard;
	fullBoard.reserve(RULE_BOARD_SIZE * RULE_BOARD_SIZE);
	for (int x = 0; x < RULE_BOARD_SIZE; ++x)
		for (int y = 0; y < RULE_BOARD_SIZE; ++y)
			fullBoard.emplace_back(x, y);

	Position position(RULE_BOARD_SIZE);
	play(position, fullBoard);
	check(position.full(), "full-board fixture is not full");
	check(genRootMove(position).empty(), "full board generated a root move");

	const SearchResult result = harness.run(fullBoard, 64, true);
	check(result.gotBestmove && result.noMoves, "full board did not report the no-move terminal state");
	check(result.bestMove == Square::NONE && result.pv == std::vector<Square>{Square::NONE},
		  "full board reported a non-empty best move");
	check(result.noMoveScore == VALUE_DRAW && result.score == VALUE_DRAW, "full board was not scored as a draw");
	check(result.nodes == 0, "full-board terminal state unexpectedly searched nodes");
}

void test_qsearch_terminal_and_forcing_paths(SearchHarness& harness) {
	const std::vector<Square> quietMidgame{
		Square(7, 7), Square(8, 8), Square(6, 7), Square(8, 7), Square(7, 6),
		Square(9, 8), Square(6, 6), Square(9, 7), Square(7, 8), Square(8, 6),
	};
	std::fill(std::begin(testData), std::end(testData), size_t(0));
	const Value standPat = harness.qsearch(quietMidgame, -VALUE_INFINITE, -VALUE_MATE);
	check(standPat >= -VALUE_MATE, "qsearch stand-pat failed to clear beta");
	check(testData[qn] == 1, "qsearch stand-pat unexpectedly searched a forcing move");

	const std::vector<Square> ownTH4{
		Square(3, 7), Square(14, 0), Square(4, 7), Square(14, 2), Square(5, 7), Square(14, 4),
	};
	std::fill(std::begin(testData), std::end(testData), size_t(0));
	check(harness.qsearch(ownTH4, -VALUE_INFINITE, VALUE_INFINITE) == mate_in(2),
		  "qsearch did not recognise an own TH4 forced win");
	check(testData[qn] == 1, "qsearch TH4 terminal node recursed unexpectedly");

	const std::vector<Square> doubleTH3{
		Square(6, 7), Square(0, 0), Square(8, 7), Square(2, 4), Square(7, 6), Square(4, 1), Square(7, 8), Square(6, 5),
	};
	std::fill(std::begin(testData), std::end(testData), size_t(0));
	check(harness.qsearch(doubleTH3, -VALUE_INFINITE, VALUE_INFINITE) == mate_in(4),
		  "qsearch did not recognise a TDH3 forced win");
	check(testData[qn] == 1, "qsearch TDH3 terminal node recursed unexpectedly");

	const std::vector<Square> singleDefense{
		Square(0, 7), Square(14, 0), Square(1, 7), Square(14, 1), Square(2, 7), Square(14, 2), Square(3, 7),
	};
	std::fill(std::begin(testData), std::end(testData), size_t(0));
	const Value defenseValue = harness.qsearch(singleDefense, -VALUE_INFINITE, VALUE_INFINITE);
	check(is_valid(defenseValue), "qsearch single-T5 defense returned an invalid score");
	check(testData[qn] >= 2, "qsearch did not search the required single-T5 defense");
}

void test_qsearch_four_counterthreats(SearchHarness& harness) {
	auto checkCounter = [&](const std::vector<Square>& moves, FType counter, std::string_view failure) {
		Position pos(RULE_BOARD_SIZE);
		play(pos, moves);
		const auto& count = pos.st().cntT;
		check(pos.side_to_move() == P2 && count[TDH3][P2] && !count[TH4][P2], "expected White's double three");
		check(!count[T5][P1] && !count[T5][P2] && !count[T4][P1], "unexpected five or plain counter-four");
		check(count[counter][P1] && !count[counter == TH4 ? T4H3 : TH4][P1], "expected an isolated counter type");
		// With this beta, stand pat cuts off as soon as the mate shortcut defers to search.
		const Value score = harness.qsearch(moves, -VALUE_INFINITE, -VALUE_MATE);
		check(is_valid(score) && !is_win(score), failure);
	};

	// Both ends of Black's horizontal three create a four-three.
	checkCounter(
		{{4, 4}, {2, 4}, {5, 4}, {8, 4}, {6, 4}, {9, 10}, {3, 3}, {11, 10}, {3, 5}, {10, 9}, {7, 3}, {10, 11}, {7, 5}},
		T4H3, "opposing four-three ignored by mate shortcut");

	// Each empty corner of Black's square creates two perpendicular fours.
	checkCounter({{4, 3}, {3, 2}, {4, 7}, {3, 8}, {3, 4}, {2, 3},	{7, 4}, {8, 3}, {5, 3}, {7, 2},	  {5, 7}, {7, 8},
				  {3, 5}, {2, 7}, {7, 5}, {8, 7}, {6, 3}, {10, 14}, {6, 7}, {9, 8}, {3, 6}, {13, 13}, {7, 6}},
				 TH4, "opposing double four ignored by mate shortcut");
}

void test_warm_tt_search_repeat(SearchHarness& harness) {
	const std::vector<Square> quietMidgame{
		Square(7, 7), Square(8, 8), Square(6, 7), Square(8, 7), Square(7, 6),
		Square(9, 8), Square(6, 6), Square(9, 7), Square(7, 8), Square(8, 6),
	};

	harness.clear();
	const SearchResult cold = harness.run(quietMidgame, 2'048, false);
	const SearchResult warm = harness.run(quietMidgame, 2'048, false);
	check_legal_bestmove(quietMidgame, cold, "cold TT search");
	check_legal_bestmove(quietMidgame, warm, "warm TT search");
	check(cold.bestMove == warm.bestMove, "cold and warm single-thread searches selected different best moves");
}

void test_strict_node_budget(SearchHarness& harness) {
	const std::vector<Square> moves{Square(7, 7), Square(8, 8), Square(6, 7)};
	for (size_t budget : {size_t(1), size_t(7), size_t(513), size_t(2048)}) {
		const auto first = harness.run(moves, budget, true);
		const auto second = harness.run(moves, budget, true);
		check_legal_bestmove(moves, first, "strict node budget");
		check(first.nodes <= budget, "single-thread search exceeded node budget");
		check(first.nodes == second.nodes && first.bestMove == second.bestMove,
			  "cold fixed-node search is not deterministic");
	}
}

void test_multithread_search_smoke(SearchHarness& harness) {
	const std::vector<Square> moves{Square(7, 7), Square(7, 8), Square(8, 7), Square(6, 7)};
	harness.configure("Threads", 2);
	const auto result = harness.run(moves, 2'048, true);
	check_legal_bestmove(moves, result, "multithread search");
	harness.configure("Threads", 1);
}

void test_tunable_params_roundtrip(SearchHarness& harness) {
	const std::vector<Square> moves{Square(7, 7), Square(8, 8), Square(6, 7)};
	harness.configure("RazorBase", 60);
	harness.configure("FutilityBase", 96);
	harness.configure("PolicySelfWeight", 120);
	harness.configure("PolicyOppWeight", 90);
	harness.configure("CounterMoveBonus", 35);
	const auto tuned = harness.run(moves, 1'024, true);
	check_legal_bestmove(moves, tuned, "tuned params search");
	check(tuned.nodes <= 1'024, "tuned params exceeded node budget");
	forEachTuneParam([&](const TuneParamDesc& desc) {
		const auto value = static_cast<size_t>(desc.defaultValue);
		harness.configure(desc.name, value);
	});
}

void test_clock_time_management_budget() {
	const SearchParams params;
	struct ClockCase {
		TimePoint time;
		TimePoint inc;
	};
	for (const ClockCase c : {ClockCase{10'000, 100}, ClockCase{60'000, 600}, ClockCase{300, 10}, ClockCase{40, 0}}) {
		LimitsType limits;
		limits.time[P1] = limits.time[P2] = c.time;
		limits.inc[P1] = limits.inc[P2] = c.inc;
		limits.startTime = now();
		TimeManagement tm;
		tm.init(limits, P1, params);
		check(tm.optimum() >= 1 && tm.optimum() <= tm.maximum(), "clock target must lie within the hard cap");
		const TimePoint hardCap = std::max<TimePoint>(1, c.time * 8 / 10 - params.moveOverhead);
		check(tm.maximum() <= hardCap, "clock hard cap must keep 20% of the remaining time");
	}

	LimitsType stc;
	stc.time[P1] = stc.time[P2] = 10'000;
	stc.inc[P1] = stc.inc[P2] = 100;
	TimeManagement tm;
	tm.init(stc, P2, params);
	check(tm.optimum() >= 200 && tm.optimum() <= 1'500, "10+0.1 should target a few hundred ms per move");

	LimitsType noClock;
	noClock.movetime = 500;
	tm.init(noClock, P1, params);
	check(tm.optimum() == 0 && tm.maximum() == 0, "movetime searches must not use clock management");
}

void run_test(std::string_view name, const std::function<void()>& test) {
	std::cout << "[ RUN      ] " << name << '\n';
	test();
	std::cout << "[       OK ] " << name << '\n';
}

} // namespace

int main(int argc, char** argv) {
	try {
		run_test("search_time_budget_reserves_protocol_margin", test_search_time_budget_reserves_protocol_margin);
		run_test("position_key_transposition", test_position_key_transposition);
		run_test("transposition_table_probe_and_cluster", test_transposition_table_probe_and_cluster);

		SearchHarness harness;
		run_test("strict_node_budget", [&] { test_strict_node_budget(harness); });
		run_test("search_t5_priority_matrix", [&] { test_t5_priority_matrix(harness); });
		run_test("search_forced_threat_classes", [&] { test_forced_threat_classes(harness); });
		run_test("search_warm_tt_repeat", [&] { test_warm_tt_search_repeat(harness); });
		run_test("search_full_board_terminal_result", [&] { test_full_board_terminal_result(harness); });
		run_test("qsearch_terminal_and_forcing_paths", [&] { test_qsearch_terminal_and_forcing_paths(harness); });
		run_test("qsearch_four_counterthreats", [&] { test_qsearch_four_counterthreats(harness); });
		run_test("multithread_search_smoke", [&] { test_multithread_search_smoke(harness); });
		run_test("tunable_params_roundtrip", [&] { test_tunable_params_roundtrip(harness); });
		run_test("clock_time_management_budget", test_clock_time_management_budget);

		if (argc > 1) {
			std::string error;
			check(Nnue::load(argv[1], error), error);
#ifdef MOMOKU_RAPFI_NNUE
			run_test("nnue_branch_and_sparse_policy", [&] { test_nnue_branch_and_sparse_policy(argv[1]); });
			run_test("nnue_move_cache", [&] { test_nnue_move_cache(argv[1]); });
#endif
			std::cout << "NNUE ISA: " << Nnue::isa() << std::endl;
			if (argc > 2)
				check(std::string_view(Nnue::isa()).starts_with(argv[2]), "NNUE kernel does not match configured ISA");
			for (size_t profile : {size_t(0), size_t(1), size_t(2)}) {
				harness.configure("NNUEPruning", profile);
				for (size_t scale : {size_t(100), size_t(192)}) {
					harness.configure("NNUEValueScale", scale);
					std::cout << "NNUE profile=" << profile << " scale=" << scale << std::endl;
					test_strict_node_budget(harness);
					test_t5_priority_matrix(harness);
					test_forced_threat_classes(harness);
				}
			}
			harness.configure("NNUEPruning", 0);
			harness.configure("NNUEValueScale", 100);
			for (const char* parameter : {"NNUERazorScale", "NNUEFutilityScale", "NNUEMoveCountScale"}) {
				for (size_t value : {size_t(50), size_t(125), size_t(250)}) {
					harness.configure(parameter, value);
					test_strict_node_budget(harness);
					test_t5_priority_matrix(harness);
					test_forced_threat_classes(harness);
				}
				harness.configure(parameter, 100);
			}
			// Verify optional NNUE policy move ordering integration.
			harness.configure("NNUEPolicyWeight", 64);
			harness.configure("NNUEPolicyMinDepth", 2);
			test_strict_node_budget(harness);
			test_forced_threat_classes(harness);
			harness.configure("NNUEPolicyWeight", 0);
			harness.configure("NNUEPolicyMinDepth", 4);
			// Verify multithreaded NNUE evaluator isolation.
			test_multithread_search_smoke(harness);
			check(Nnue::load("default", error), error);
		}
	} catch (const std::exception& error) {
		std::cerr << "[  FAILED  ] " << error.what() << '\n';
		return 1;
	}

	std::cout << "[  PASSED  ] search and TT verification\n";
	return 0;
}
