// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "database.h"
#include "engine.h"
#include "move.h"
#include "nnue.h"
#include "nnue/network.h"
#include "opening.h"
#include "position.h"

#include <lz4frame.h>

#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

class EngineTestAccess {
  public:
	static bool iter_singular_root(const Engine& engine) {
		return engine.threads.main_thread()->worker->iterSingularRoot;
	}

	static bool has_root_move(const Engine& engine, Square sq) {
		const auto& rms = engine.threads.main_thread()->worker->rootMoves;
		return std::find(rms.begin(), rms.end(), sq) != rms.end();
	}

	static bool root_move_is_blocked(const Engine& engine, Square sq) {
		const auto& rms = engine.threads.main_thread()->worker->rootMoves;
		auto it = std::find(rms.begin(), rms.end(), sq);
		return it != rms.end() && it->dbBlocked;
	}

	static size_t root_move_count(const Engine& engine) {
		return engine.threads.main_thread()->worker->rootMoves.size();
	}

	static bool root_has_db_fallback_moves(const Engine& engine) {
		return engine.threads.main_thread()->worker->rootHasDbFallbackMoves;
	}

	static Key seed_root_tt(Engine& engine, int gameSize, const std::vector<Square>& seq, Square move, Value value,
							Depth depth, Bound bound) {
		engine.wait_for_search_finished();
		Position pos(gameSize, !Nnue::enabled(), engine.rule_);
		for (Square sq : seq)
			pos.make_move(sq);
		if (!seq.empty())
			Opening::expandBorderCandidates(pos, seq);
		if (engine.database && !seq.empty() &&
			pos.cntMove() + 1 <= static_cast<int>(engine.database->max_stones(Database::from_rule(engine.rule_))) &&
			!pos.st().cntT[T5][pos.side_to_move()] && !pos.st().cntT[T5][~pos.side_to_move()]) {
			std::bitset<BOARD_SIZE> dbMask;
			const Database::DBKey rawParent = Database::construct_raw_key(pos);
			for (int x = 0; x < gameSize; ++x) {
				for (int y = 0; y < gameSize; ++y) {
					const Square sq(x, y);
					if (!pos.isLegalMove(sq) || pos.cand(sq))
						continue;
					Database::DBRecord rec;
					if (engine.database->get_child(rawParent, sq, rec, Database::RECORD_MASK_LABEL)) {
						const Database::DBLabel lbl = Database::normalize_label(rec.label);
						if (lbl != Database::LABEL_NULL && lbl != Database::LABEL_BLOCKMOVE)
							dbMask.set(sq._sq);
					}
				}
			}
			pos.apply_candidate_expansion(dbMask);
		}
		const Key k = pos.key();
		auto [hit, data, writer] = engine.tt.probe(k);
		(void)hit;
		(void)data;
		writer.write(k, value, false, bound, depth, move, value, engine.tt.generation());
		return k;
	}

	static bool verify_tt_move(const Engine& engine, Key key, Square expectedMove) {
		const auto [hit, data] = engine.tt.probe_readonly(key);
		return hit && data.move == expectedMove;
	}

	static bool probe_tt_entry(const Engine& engine, Key key, Value& outValue, Bound& outBound, Depth& outDepth) {
		const auto [hit, data] = engine.tt.probe_readonly(key);
		if (!hit)
			return false;
		outValue = data.value;
		outBound = data.bound;
		outDepth = data.depth;
		return true;
	}

	static Key last_root_pos_key(const Engine& engine) {
		return engine.threads.main_thread()->worker->rootPos.key();
	}

	static Key last_root_child_key(const Engine& engine, Square childMove) {
		Position pos = engine.threads.main_thread()->worker->rootPos;
		pos.make_move(childMove);
		return pos.key();
	}

	static Value run_node_probe(Engine& engine, NType nt, Position& pos, Depth depth, Value alpha, Value beta,
								bool cutNode, bool& outDbBlockSkipped, uint64_t* outNodes = nullptr) {
		engine.wait_for_search_finished();
		Worker& w = *engine.threads.main_thread()->worker;
		w.params = SearchParams{};
		forEachTuneParam(
			[&](const TuneParamDesc& desc) { w.params.*(desc.field) = static_cast<int>(w.options[desc.name]); });
		w.rootDepth = std::max<Depth>(1, depth);
		w.limits = LimitsType{};
		w.dbSearchActive = w.dbClient.attached();
		w.dbMaxStones =
			(w.dbSearchActive && engine.database) ? engine.database->max_stones(Database::from_rule(pos.rule())) : 0;
		w.threads.stop = false;
		w.threads.abortedSearch = false;
		w.nodes = 0;
		w.selDepth = 0;
		engine.tt.clear();

		constexpr int STACK_PREFIX = 7;
		constexpr int STACK_SUFFIX = 2;
		Stack stack[MAX_PLY + STACK_PREFIX + STACK_SUFFIX] = {};
		std::array<Square, MAX_PLY + 1> pvTable[MAX_PLY + STACK_SUFFIX] = {};
		Stack* ss = stack + STACK_PREFIX;
		for (int i = -STACK_PREFIX; i < 0; ++i)
			(ss + i)->staticEval = VALUE_NONE;
		for (int i = 0; i <= MAX_PLY + 1; ++i) {
			(ss + i)->ply = static_cast<int16_t>(i);
			(ss + i)->pv = pvTable[i].data();
			(ss + i)->excludedMove = Square::NONE;
			(ss + i)->dbValueDepth = INT16_MIN;
			(ss + i)->dbFlags = 0;
		}
		Stack* s1 = ss + 1;
		const Value v = w.search(nt, pos, s1, alpha, beta, depth, cutNode);
		outDbBlockSkipped = s1->db_block_skipped();
		if (outNodes)
			*outNodes = w.nodes.load(std::memory_order_relaxed);
		return v;
	}

	static Value run_nonpv_probe(Engine& engine, Position& pos, Depth depth, Value alpha, Value beta, bool cutNode,
								 bool& outDbBlockSkipped, uint64_t* outNodes = nullptr) {
		return run_node_probe(engine, NonPV, pos, depth, alpha, beta, cutNode, outDbBlockSkipped, outNodes);
	}

	static Value run_singular_probe(Engine& engine, Position& pos, Depth depth, Value alpha, Value beta, Square ttMove,
									Value ttValue, Depth ttDepth, Bound ttBound, bool& outDbBlockSkipped,
									const Position* extraTtPos = nullptr, Value extraTtValue = VALUE_NONE,
									Depth extraTtDepth = 0, Bound extraTtBound = BOUND_NONE) {
		engine.wait_for_search_finished();
		Worker& w = *engine.threads.main_thread()->worker;
		w.params = SearchParams{};
		w.rootDepth = depth;
		w.limits = LimitsType{};
		w.dbSearchActive = w.dbClient.attached();
		w.dbMaxStones =
			(w.dbSearchActive && engine.database) ? engine.database->max_stones(Database::from_rule(pos.rule())) : 0;
		w.threads.stop = false;
		w.threads.abortedSearch = false;
		w.nodes = 0;
		w.selDepth = 0;

		engine.tt.clear();
		{
			auto [hit, data, writer] = engine.tt.probe(pos.key());
			(void)hit;
			(void)data;
			writer.write(pos.key(), ttValue, false, ttBound, ttDepth, ttMove, ttValue, engine.tt.generation());
		}
		if (extraTtPos != nullptr) {
			auto [hit, data, writer] = engine.tt.probe(extraTtPos->key());
			(void)hit;
			(void)data;
			writer.write(extraTtPos->key(), extraTtValue, false, extraTtBound, extraTtDepth, Square::NONE, extraTtValue,
						 engine.tt.generation());
		}

		constexpr int STACK_PREFIX = 7;
		constexpr int STACK_SUFFIX = 2;
		Stack stack[MAX_PLY + STACK_PREFIX + STACK_SUFFIX] = {};
		std::array<Square, MAX_PLY + 1> pvTable[MAX_PLY + STACK_SUFFIX] = {};
		Stack* ss = stack + STACK_PREFIX;
		for (int i = -STACK_PREFIX; i < 0; ++i)
			(ss + i)->staticEval = VALUE_NONE;
		for (int i = 0; i <= MAX_PLY + 1; ++i) {
			(ss + i)->ply = static_cast<int16_t>(i);
			(ss + i)->pv = pvTable[i].data();
			(ss + i)->excludedMove = Square::NONE;
			(ss + i)->dbValueDepth = INT16_MIN;
			(ss + i)->dbFlags = 0;
		}
		Stack* s1 = ss + 1;
		const Value v = w.search(NonPV, pos, s1, alpha, beta, depth, true);
		outDbBlockSkipped = s1->db_block_skipped();
		return v;
	}

	static void test_reconcile_blocked_workers(Engine& engine,
											   const std::function<void(bool, const std::string&)>& chk) {
		engine.wait_for_search_finished();
		std::vector<Worker*> workers;
		for (const auto& th : engine.threads)
			workers.push_back(th->worker.get());
		chk(workers.size() >= 2, "reconcile test requires Threads >= 2");
		Worker* mainW = workers[0];
		Worker* helperW = workers[1];

		// Case 1 [R5-P1-02 & Sec 7.5]: Multi-move all-blocked root where helper holds stale finite win (+31989)
		// on rms[0] and stale positive (+500) on rms[1]. reconcile_blocked_root_moves() must unconditionally
		// normalize EVERY worker's rms[0] to VALUE_DRAW and clear rms[1..] to -VALUE_INFINITE.
		mainW->rootMoves.clear();
		helperW->rootMoves.clear();
		RootMove mainRm0(Square(7, 7)), mainRm1(Square(8, 8));
		mainRm0.score = mainRm0.uciScore = mainRm0.averageScore = mainRm0.previousScore = VALUE_DRAW;
		mainRm0.dbBlocked = true;
		mainRm1.score = mainRm1.uciScore = mainRm1.previousScore = -VALUE_INFINITE;
		mainRm1.dbBlocked = true;
		mainW->rootMoves = {mainRm0, mainRm1};
		mainW->completedDepth.store(4, std::memory_order_relaxed);
		mainW->completedRootScore = VALUE_DRAW;
		mainW->activeMultiPV = 1;
		mainW->rootAllBlockedByDb = true;

		RootMove helperRm0(Square(7, 7)), helperRm1(Square(8, 8));
		helperRm0.pv.push_back(Square(8, 8));
		helperRm0.score = helperRm0.uciScore = helperRm0.averageScore = helperRm0.previousScore = 31989;
		helperRm0.scoreLowerbound = true;
		helperRm0.dbBlocked = false;
		helperRm1.pv.push_back(Square(9, 9));
		helperRm1.score = helperRm1.uciScore = helperRm1.previousScore = 500;
		helperRm1.scoreUpperbound = true;
		helperRm1.dbBlocked = false;
		helperW->rootMoves = {helperRm0, helperRm1};
		helperW->completedDepth.store(2, std::memory_order_relaxed);
		helperW->completedRootScore = 31989;
		helperW->activeMultiPV = 2;
		helperW->rootAllBlockedByDb = false;

		reconcile_blocked_root_moves(workers);

		for (const Worker* w : workers) {
			chk(w->rootMoves.size() == 2 && w->rootMoves[0].dbBlocked && w->rootMoves[1].dbBlocked,
				"all-blocked worker must mark every root move blocked");
			chk(w->rootMoves[0].score == VALUE_DRAW && w->rootMoves[0].uciScore == VALUE_DRAW &&
					w->rootMoves[0].averageScore == VALUE_DRAW && w->rootMoves[0].previousScore == VALUE_DRAW,
				"all-blocked reconciliation must unconditionally normalize every worker rms[0] to VALUE_DRAW");
			chk(!w->rootMoves[0].scoreLowerbound && !w->rootMoves[0].scoreUpperbound && w->rootMoves[0].pv.size() == 1,
				"all-blocked reconciliation must clear stale bounds and truncate rms[0] PV to 1 move");
			chk(w->rootMoves[1].score == -VALUE_INFINITE && w->rootMoves[1].uciScore == -VALUE_INFINITE &&
					w->rootMoves[1].previousScore == -VALUE_INFINITE && !w->rootMoves[1].scoreLowerbound &&
					!w->rootMoves[1].scoreUpperbound && w->rootMoves[1].pv.size() == 1,
				"all-blocked reconciliation must clear stale scores/bounds/PV on non-primary rms[1..]");
			chk(w->completedRootScore == VALUE_DRAW && w->activeMultiPV == 1 && w->rootAllBlockedByDb,
				"all-blocked reconciliation must sync completedRootScore, activeMultiPV, and rootAllBlockedByDb");
		}
		const Worker* bestAllBlocked = engine.threads.get_best_thread()->worker.get();
		chk(bestAllBlocked->rootMoves[0].score == VALUE_DRAW && bestAllBlocked->completedRootScore == VALUE_DRAW,
			"get_best_thread() after all-blocked reconciliation must return VALUE_DRAW, never stale helper win");

		// Case 2: Partial block — helper holds stale win on blocked moveB while moveA is unblocked losing.
		mainW->rootMoves.clear();
		helperW->rootMoves.clear();
		RootMove mA(Square(7, 6)), mB(Square(9, 8));
		mA.score = mA.uciScore = mA.previousScore = -31990;
		mA.dbBlocked = false;
		mB.score = mB.uciScore = mB.previousScore = -VALUE_INFINITE;
		mB.dbBlocked = true;
		mainW->rootMoves = {mA, mB};
		mainW->completedDepth.store(3, std::memory_order_relaxed);
		mainW->completedRootScore = -31990;
		mainW->activeMultiPV = 1;
		mainW->rootAllBlockedByDb = false;

		RootMove hB(Square(9, 8)), hA(Square(7, 6));
		hB.pv.push_back(Square(8, 7));
		hB.score = hB.uciScore = hB.previousScore = 31989;
		hB.dbBlocked = false;
		hA.score = hA.uciScore = hA.previousScore = -31990;
		hA.dbBlocked = false;
		helperW->rootMoves = {hB, hA};
		helperW->completedDepth.store(2, std::memory_order_relaxed);
		helperW->completedRootScore = 31989;
		helperW->activeMultiPV = 2;
		helperW->rootAllBlockedByDb = false;

		reconcile_blocked_root_moves(workers);
		chk(helperW->rootMoves[0].pv[0] == Square(7, 6) && !helperW->rootMoves[0].dbBlocked &&
				helperW->rootMoves[0].score == -31990,
			"partial-blocked reconciliation must promote unblocked moveA ahead of demoted blocked moveB on helper");
		chk(helperW->rootMoves[1].pv[0] == Square(9, 8) && helperW->rootMoves[1].dbBlocked &&
				helperW->rootMoves[1].score == -VALUE_INFINITE &&
				helperW->rootMoves[1].previousScore == -VALUE_INFINITE,
			"partial-blocked reconciliation must clear stale helper scores on blocked moveB");
		chk(helperW->completedRootScore == -31990 && helperW->activeMultiPV == 1 && !helperW->rootAllBlockedByDb,
			"partial-blocked reconciliation must sync helper completedRootScore and cap activeMultiPV");
		const Worker* bestPartial = engine.threads.get_best_thread()->worker.get();
		chk(bestPartial->rootMoves[0].pv[0] == Square(7, 6) && bestPartial->rootMoves[0].score == -31990,
			"get_best_thread() after partial-blocked reconciliation must select unblocked moveA");

		// Case 3 [Sec 7.6]: Main thread keeps the EXACT same best move (7,7) and activeMultiPV=1, while
		// helper reconciliation changes ONLY mainW->rootMoves[0].score (+31989 -> VALUE_DRAW).
		// Verify should_republish_reconciled_root_pv() fires strictly on score change and pv() emits VALUE_DRAW.
		mainW->rootMoves.clear();
		helperW->rootMoves.clear();
		RootMove mainOnly(Square(7, 7)), helperOnly(Square(7, 7));
		mainOnly.score = mainOnly.uciScore = mainOnly.averageScore = mainOnly.previousScore = 31989;
		mainOnly.dbBlocked = false;
		helperOnly.score = helperOnly.uciScore = helperOnly.averageScore = helperOnly.previousScore = VALUE_DRAW;
		helperOnly.dbBlocked = true;
		mainW->rootMoves = {mainOnly};
		mainW->rootPos = Position(RULE_BOARD_SIZE);
		mainW->completedDepth.store(2, std::memory_order_relaxed);
		mainW->completedRootScore = 31989;
		mainW->activeMultiPV = 1;
		mainW->rootAllBlockedByDb = false;
		helperW->rootMoves = {helperOnly};
		helperW->completedDepth.store(4, std::memory_order_relaxed);
		helperW->completedRootScore = VALUE_DRAW;
		helperW->activeMultiPV = 1;
		helperW->rootAllBlockedByDb = true;

		const Square preBest = mainW->rootMoves[0].pv[0];
		const Value preScore = mainW->rootMoves[0].score;
		const size_t preMpv = mainW->activeMultiPV;
		chk(!should_republish_reconciled_root_pv(true, preBest, preScore, preMpv, mainW->rootMoves,
												 mainW->activeMultiPV),
			"unchanged root move, score, and activeMultiPV must not trigger redundant PV republish");
		reconcile_blocked_root_moves(workers);
		chk(mainW->rootMoves[0].pv[0] == preBest && mainW->activeMultiPV == preMpv &&
				mainW->rootMoves[0].score == VALUE_DRAW && mainW->rootMoves[0].score != preScore,
			"score-only reconciliation precondition failed");
		chk(should_republish_reconciled_root_pv(true, preBest, preScore, preMpv, mainW->rootMoves,
												mainW->activeMultiPV),
			"same best move with score changed by reconciliation must trigger final PV republish");
		mainW->main_manager()->pv(*mainW, engine.threads, engine.tt, 2);
	}
};

namespace {

void check(bool condition, const std::string& message) {
	if (!condition)
		throw std::runtime_error(message);
}

std::filesystem::path unique_temp_dir(const std::string& prefix) {
	static std::atomic<uint64_t> dirSeq{0};
#ifdef _WIN32
	const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
	const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
	const auto baseTmp = std::filesystem::temp_directory_path();
	for (int attempt = 0; attempt < 64; ++attempt) {
		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		const uint64_t seq = dirSeq.fetch_add(1, std::memory_order_relaxed);
		const auto dir = baseTmp / ("momoku_db_" + prefix + "_" + std::to_string(pid) + "_" + std::to_string(stamp) +
									"_" + std::to_string(seq));
		std::error_code ec;
		if (std::filesystem::create_directory(dir, ec) && !ec)
			return dir;
	}
	throw std::runtime_error("failed to create exclusive temporary test directory");
}

Position make_pos(const std::vector<Square>& moves, Rule rule = Rule::Freestyle) {
	Position pos(RULE_BOARD_SIZE, false, rule);
	for (Square sq : moves)
		pos.make_move(sq);
	return pos;
}

void test_d4_symmetry_and_move_order_canonicalization() {
	// Transposed move order must map to the exact same canonical DBKey.
	const Position p1 = make_pos({Square(7, 7), Square(8, 7), Square(6, 8), Square(7, 8)});
	const Position p2 = make_pos({Square(6, 8), Square(7, 8), Square(7, 7), Square(8, 7)});
	const Database::DBKey k1 = Database::construct_key(p1);
	const Database::DBKey k2 = Database::construct_key(p2);
	check(k1 == k2, "transposed move orders must yield identical canonical DBKey");

	// All 8 D4 symmetries of an asymmetric position must produce the exact same DBKey.
	const std::vector<std::pair<int, int>> base{{7, 7}, {8, 7}, {6, 9}, {5, 6}, {9, 10}};
	const auto xform = [](int x, int y, int t) -> Square {
		switch (t) {
		default:
		case 0:
			return Square(x, y);
		case 1:
			return Square(14 - x, y);
		case 2:
			return Square(x, 14 - y);
		case 3:
			return Square(14 - x, 14 - y);
		case 4:
			return Square(y, x);
		case 5:
			return Square(14 - y, x);
		case 6:
			return Square(y, 14 - x);
		case 7:
			return Square(14 - y, 14 - x);
		}
	};

	std::vector<Square> baseMoves;
	for (auto [x, y] : base)
		baseMoves.emplace_back(x, y);
	const Database::DBKey refKey = Database::construct_key(make_pos(baseMoves));
	for (int t = 1; t < 8; ++t) {
		std::vector<Square> symMoves;
		for (auto [x, y] : base)
			symMoves.push_back(xform(x, y, t));
		const Database::DBKey symKey = Database::construct_key(make_pos(symMoves));
		check(symKey == refKey, "D4 symmetry transform " + std::to_string(t) + " produced a different DBKey");
	}
}

void test_value_depth_and_overwrite_contracts() {
	check(Database::value_to_db(123, 4) == 123, "standard positive score must round-trip unchanged");
	check(Database::value_from_db(-456, 4) == -456, "standard negative score must round-trip unchanged");

	const Database::DBValue dbMate = Database::value_to_db(mate_in(10), 4);
	check(dbMate == Database::DB_VALUE_MATE - 6, "mate_in(10) at ply 4 must encode as DB mate-in-6");
	check(Database::value_from_db(dbMate, 4) == mate_in(10), "DB mate-in-6 at ply 4 must decode to mate_in(10)");

	const Database::DBValue dbMated = Database::value_to_db(mated_in(12), 5);
	check(dbMated == -Database::DB_VALUE_MATE + 7, "mated_in(12) at ply 5 must encode as DB mated-in-7");
	check(Database::value_from_db(dbMated, 5) == mated_in(12), "DB mated-in-7 at ply 5 must decode to mated_in(12)");

	check(Database::depth_to_db_ply(14) == 7, "14 half-ply must encode as 7 full-ply");
	check(Database::db_ply_to_depth(7) == 14, "7 full-ply must decode as 14 half-ply");

	Database::DBRecord oldRec{Database::LABEL_NONE, 10, 0, ""};
	oldRec.set_depth_bound(8, BOUND_EXACT);
	Database::DBRecord shallower{Database::LABEL_NONE, 20, 0, ""};
	shallower.set_depth_bound(7, BOUND_EXACT);
	Database::DBRecord deeper{Database::LABEL_NONE, 30, 0, ""};
	deeper.set_depth_bound(10, BOUND_EXACT);
	Database::DBRecord winRec{Database::LABEL_WIN, -29990, 0, ""};
	winRec.set_depth_bound(5, BOUND_EXACT);
	Database::DBRecord fasterWin{Database::LABEL_WIN, -29995, 0, ""};
	fasterWin.set_depth_bound(4, BOUND_EXACT);

	check(!Database::check_overwrite(oldRec, shallower, Database::OverwriteRule::BetterValueDepthBound),
		  "shallower non-determined record must not overwrite deeper exact record");
	check(Database::check_overwrite(oldRec, deeper, Database::OverwriteRule::BetterValueDepthBound),
		  "deeper exact record must overwrite shallower record");
	check(Database::check_overwrite(oldRec, winRec, Database::OverwriteRule::BetterValueDepthBound),
		  "determined WIN label must overwrite LABEL_NONE");
	check(Database::check_overwrite(winRec, fasterWin, Database::OverwriteRule::BetterValueDepthBound),
		  "shorter mate WIN must overwrite longer mate WIN");
	check(!Database::check_overwrite(fasterWin, winRec, Database::OverwriteRule::BetterValueDepthBound),
		  "longer mate WIN must not overwrite shorter mate WIN");

	// [R2-P1-03] Automatic Better* overwrite rules must never silently flip one determined outcome into another.
	Database::DBRecord drawRec{Database::LABEL_DRAW, 0, 0, ""};
	drawRec.set_depth_bound(10, BOUND_EXACT);
	Database::DBRecord loseRec{Database::LABEL_LOSE, 29990, 0, ""};
	loseRec.set_depth_bound(5, BOUND_EXACT);
	check(!Database::check_overwrite(drawRec, winRec, Database::OverwriteRule::BetterLabel),
		  "BetterLabel must not overwrite LABEL_DRAW with contradicting LABEL_WIN");
	check(!Database::check_overwrite(drawRec, winRec, Database::OverwriteRule::BetterValue),
		  "BetterValue must not overwrite LABEL_DRAW with contradicting LABEL_WIN");
	check(!Database::check_overwrite(drawRec, winRec, Database::OverwriteRule::BetterValueDepthBound),
		  "BetterValueDepthBound must not overwrite LABEL_DRAW with contradicting LABEL_WIN");
	check(!Database::check_overwrite(winRec, loseRec, Database::OverwriteRule::BetterValueDepthBound),
		  "BetterValueDepthBound must not overwrite LABEL_WIN with contradicting LABEL_LOSE");
	check(Database::check_overwrite(drawRec, winRec, Database::OverwriteRule::Always),
		  "OverwriteRule::Always must still allow explicit override of determined labels");

	// [R3-P2-02] Manual control labels (x / !) must never be overwritten by automatic Better* rules.
	Database::DBRecord blockLabelRec{Database::LABEL_BLOCKMOVE, 0, 0, ""};
	Database::DBRecord forceLabelRec{Database::LABEL_FORCEMOVE, -100, 0, ""};
	forceLabelRec.set_depth_bound(5, BOUND_EXACT);
	for (const Database::DBRecord& manual : {blockLabelRec, forceLabelRec}) {
		check(!Database::check_overwrite(manual, winRec, Database::OverwriteRule::BetterLabel),
			  "BetterLabel must not overwrite manual x/! label");
		check(!Database::check_overwrite(manual, winRec, Database::OverwriteRule::BetterValue),
			  "BetterValue must not overwrite manual x/! label");
		check(!Database::check_overwrite(manual, deeper, Database::OverwriteRule::BetterDepthBound),
			  "BetterDepthBound must not overwrite manual x/! label");
		check(!Database::check_overwrite(manual, winRec, Database::OverwriteRule::BetterValueDepthBound),
			  "BetterValueDepthBound must not overwrite manual x/! label");
		check(Database::check_overwrite(manual, winRec, Database::OverwriteRule::Always),
			  "OverwriteRule::Always must still allow overriding manual x/! label");
	}
}

void test_yxdb_roundtrip_raw_and_lz4_and_backups() {
	const auto dir = unique_temp_dir("roundtrip");
	std::error_code ec;

	for (bool compress : {false, true}) {
		const auto path = dir / (compress ? "lz4.db" : "raw.db");

		Database::YXDBStorage writer;
		std::string err;
		check(writer.open(path, compress, 2, false, err), "open new DB failed: " + err);

		const Position pA = make_pos({Square(7, 7), Square(8, 8), Square(6, 7)});
		Database::DBRecord recA{Database::LABEL_NONE, 42, 0, "opening comment"};
		recA.set_depth_bound(11, BOUND_EXACT);
		writer.set(Database::construct_key(pA), recA);

		const Position pB = make_pos({Square(7, 7), Square(8, 8), Square(6, 7), Square(7, 6)});
		Database::DBRecord recB{Database::LABEL_WIN, -29992, 0, ""};
		recB.set_depth_bound(6, BOUND_UPPER);
		writer.set(Database::construct_key(pB), recB);

		// [P1-04 / T03] Bidirectional pass-move key roundtrips:
		//   (a) White passed: Black=[(3,4)], White=[], STM=P1
		//   (b) Black passed: Black=[], White=[(3,4)], STM=P1  (must NOT flip stone colors!)
		//   (c) Unbalanced multi-pass: Black=[], White=[(2,2),(4,4)], STM=P2
		//   (d) Unbalanced multi-pass: Black=[(1,1),(2,2),(3,3)], White=[], STM=P2
		Database::DBKey whitePassKey;
		whitePassKey.rule = Database::Rule::FREESTYLE;
		whitePassKey.boardWidth = 15;
		whitePassKey.boardHeight = 15;
		whitePassKey.sideToMove = P1;
		whitePassKey.numBlackStones = 1;
		whitePassKey.numWhiteStones = 0;
		whitePassKey.stones = {{3, 4}};
		Database::to_smallest_key(whitePassKey);
		Database::DBRecord recWhitePass{Database::LABEL_DRAW, 0, 0, "white-pass"};
		recWhitePass.set_depth_bound(4, BOUND_EXACT);
		writer.set(whitePassKey, recWhitePass);

		Database::DBKey blackPassKey;
		blackPassKey.rule = Database::Rule::FREESTYLE;
		blackPassKey.boardWidth = 15;
		blackPassKey.boardHeight = 15;
		blackPassKey.sideToMove = P1;
		blackPassKey.numBlackStones = 0;
		blackPassKey.numWhiteStones = 1;
		blackPassKey.stones = {{3, 4}};
		Database::to_smallest_key(blackPassKey);
		Database::DBRecord recBlackPass{Database::LABEL_NONE, -77, 0, "black-pass"};
		recBlackPass.set_depth_bound(5, BOUND_EXACT);
		writer.set(blackPassKey, recBlackPass);

		Database::DBKey multiWhiteKey;
		multiWhiteKey.rule = Database::Rule::FREESTYLE;
		multiWhiteKey.boardWidth = 15;
		multiWhiteKey.boardHeight = 15;
		multiWhiteKey.sideToMove = P2;
		multiWhiteKey.numBlackStones = 0;
		multiWhiteKey.numWhiteStones = 2;
		multiWhiteKey.stones = {{2, 2}, {4, 4}};
		Database::to_smallest_key(multiWhiteKey);
		Database::DBRecord recMultiWhite{Database::LABEL_NONE, 19, 0, "multi-white-pass"};
		recMultiWhite.set_depth_bound(6, BOUND_EXACT);
		writer.set(multiWhiteKey, recMultiWhite);

		Database::DBKey multiBlackKey;
		multiBlackKey.rule = Database::Rule::FREESTYLE;
		multiBlackKey.boardWidth = 15;
		multiBlackKey.boardHeight = 15;
		multiBlackKey.sideToMove = P2;
		multiBlackKey.numBlackStones = 3;
		multiBlackKey.numWhiteStones = 0;
		multiBlackKey.stones = {{1, 1}, {2, 2}, {3, 3}};
		Database::to_smallest_key(multiBlackKey);
		Database::DBRecord recMultiBlack{Database::LABEL_NONE, 23, 0, "multi-black-pass"};
		recMultiBlack.set_depth_bound(7, BOUND_EXACT);
		writer.set(multiBlackKey, recMultiBlack);

		// Null placeholder record.
		const Position pNull = make_pos({Square(7, 7)});
		Database::DBRecord recNull{Database::LABEL_NULL, 0, 0, ""};
		writer.set(Database::construct_key(pNull), recNull);

		check(writer.flush(err), "first flush failed: " + err);
		check(std::filesystem::exists(path), "flushed DB file must exist");

		// Trigger second flush to verify rolling _bak1 backup creation.
		recA.value = 55;
		writer.set(Database::construct_key(pA), recA);
		check(writer.flush(err), "second flush failed: " + err);
		auto bak1 = path;
		bak1.replace_filename(path.stem().string() + "_bak1" + path.extension().string());
		check(std::filesystem::exists(bak1), "rolling _bak1 backup must be created on second flush");

		// Reload with a fresh storage instance (auto-detecting LZ4 vs raw).
		Database::YXDBStorage reader;
		check(reader.open(path, !compress, 0, false, err), "reload failed: " + err);
		check(reader.size() == 7, "reloaded DB must have exactly 7 records");

		Database::DBRecord out;
		// Query via rotated/mirrored D4 equivalent of pA!
		const Position pASym = make_pos({Square(7, 7), Square(6, 6), Square(8, 7)});
		check(reader.get(Database::construct_key(pASym), out), "failed to query D4-symmetric pA");
		check(out.label == Database::LABEL_NONE && out.value == 55 && out.depth() == 11 && out.bound() == BOUND_EXACT &&
				  out.text == "opening comment",
			  "pA record fields mismatch after round-trip");

		out = {};
		check(reader.get(Database::construct_key(pB), out), "failed to query pB");
		check(Database::label_equals(out.label, Database::LABEL_WIN) && out.value == -29992 && out.depth() == 6 &&
				  out.bound() == BOUND_UPPER,
			  "pB record fields mismatch after round-trip");

		out = {};
		check(reader.get(whitePassKey, out), "failed to query white-pass key");
		check(Database::label_equals(out.label, Database::LABEL_DRAW) && out.text == "white-pass",
			  "white-pass key record mismatch");

		out = {};
		check(reader.get(blackPassKey, out), "failed to query black-pass key (color must not flip on save)");
		check(out.label == Database::LABEL_NONE && out.value == -77 && out.text == "black-pass",
			  "black-pass key record mismatch");

		out = {};
		check(reader.get(multiWhiteKey, out) && out.value == 19 && out.text == "multi-white-pass",
			  "multi-white-pass key record mismatch");

		out = {};
		check(reader.get(multiBlackKey, out) && out.value == 23 && out.text == "multi-black-pass",
			  "multi-black-pass key record mismatch");

		out = {};
		check(reader.get(Database::construct_key(pNull), out), "failed to query null placeholder");
		check(out.is_null(), "null placeholder must round-trip as LABEL_NULL");

		// [P2-02] Strict mode must reject trailing garbage bytes after declared records / LZ4 frame.
		const auto trailingPath = dir / (compress ? "trailing_lz4.db" : "trailing_raw.db");
		std::filesystem::copy_file(path, trailingPath, std::filesystem::copy_options::overwrite_existing, ec);
		{
			std::ofstream app(trailingPath, std::ios::binary | std::ios::app);
			const char extra[4] = {0x01, 0x02, 0x03, 0x04};
			app.write(extra, sizeof(extra));
		}
		Database::YXDBStorage trailingReader;
		check(!trailingReader.open(trailingPath, compress, 0, false, err) && !err.empty(),
			  "strict open must reject trailing data after " + std::string(compress ? "LZ4" : "raw") + " YXDB");
	}

	// [P2-02] Raw DB whose header declares fewer records than present must fail strict open.
	{
		const auto shortCountPath = dir / "short_count.db";
		Database::YXDBStorage w;
		std::string err;
		check(w.open(shortCountPath, false, 0, false, err), "open short_count failed");
		Database::DBRecord r{Database::LABEL_NONE, 10, 0, ""};
		r.set_depth_bound(4, BOUND_EXACT);
		w.set(Database::construct_key(make_pos({Square(7, 7)})), r);
		w.set(Database::construct_key(make_pos({Square(7, 7), Square(8, 8)})), r);
		check(w.flush(err), "flush short_count failed");
		// Decrement the 4-byte record count header by 1 so the last record becomes trailing data.
		{
			std::fstream f(shortCountPath, std::ios::in | std::ios::out | std::ios::binary);
			uint32_t cnt = 0;
			f.read(reinterpret_cast<char*>(&cnt), sizeof(cnt));
			check(cnt == 3, "expected 3 records (metadata + 2)");
			cnt -= 1;
			f.seekp(0);
			f.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
		}
		Database::YXDBStorage strictReader;
		check(!strictReader.open(shortCountPath, false, 0, false, err) && !err.empty(),
			  "strict open must reject raw DB with under-declared record count");
	}

	// Corrupted / truncated file must fail cleanly instead of crashing.
	const auto badPath = dir / "corrupt.db";
	{
		std::ofstream f(badPath, std::ios::binary | std::ios::trunc);
		const char junk[6] = {0x04, 0x22, 0x4D, 0x18, 0x7F, 0x7F}; // LZ4 magic + garbage
		f.write(junk, sizeof(junk));
	}
	Database::YXDBStorage badReader;
	std::string err;
	check(!badReader.open(badPath, true, 0, false, err) && !err.empty(),
		  "corrupted LZ4 database must fail with an error message");

	std::filesystem::remove_all(dir, ec);
}

void test_engine_search_integration_and_autorecord() {
	const auto dir = unique_temp_dir("engine");
	const auto path = dir / "engine.db";
	std::error_code ec;

	Engine engine(16ULL * 1024ULL * 1024ULL);
	std::vector<RootMove> lastResult;
	InfoFull lastFull{};
	engine.set_on_update_no_moves([](const InfoShort&) {});
	engine.set_on_update_full([&](const InfoFull& info) { lastFull = info; });
	engine.set_on_iter([](const InfoIteration&) {});
	engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

	std::string err;
	check(engine.load_database(path, err), "load_database failed: " + err);

	// 1. [P1-05 / T04] Competing LABEL_FORCEMOVE children: child value is opponent's perspective, so
	//    root must pick the move with the LOWER child value (higher root-perspective value), and report
	//    the negated root score (and mate distance adjusted by ply=1).
	const std::vector<Square> baseSeq{Square(7, 7), Square(8, 8)};
	const Square forcedGoodSq(2, 2); // child value = -500 => root value = +500
	const Square forcedBadSq(2, 3);	 // child value = +500 => root value = -500
	Database::DBRecord forceGood{Database::LABEL_FORCEMOVE, -500, 0, "good forced"};
	forceGood.set_depth_bound(5, BOUND_EXACT);
	Database::DBRecord forceBad{Database::LABEL_FORCEMOVE, 500, 0, "bad forced"};
	forceBad.set_depth_bound(5, BOUND_EXACT);
	std::vector<Square> forcedGoodChild = baseSeq;
	forcedGoodChild.push_back(forcedGoodSq);
	std::vector<Square> forcedBadChild = baseSeq;
	forcedBadChild.push_back(forcedBadSq);
	check(engine.db_put(RULE_BOARD_SIZE, forcedGoodChild, forceGood, err), "db_put forcedGood failed: " + err);
	check(engine.db_put(RULE_BOARD_SIZE, forcedBadChild, forceBad, err), "db_put forcedBad failed: " + err);

	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == forcedGoodSq && lastResult.front().score == 500 &&
			  lastFull.score == 500,
		  "LABEL_FORCEMOVE must pick highest root-perspective move (child -500 -> root +500)");

	// Also verify mate distance adjustment for LABEL_FORCEMOVE (child DB mated-in-10 -> root mate_in(11)).
	Database::DBRecord forceMate{Database::LABEL_FORCEMOVE, -29990, 0, "forced mate"};
	forceMate.set_depth_bound(6, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, forcedGoodChild, forceMate, err), "db_put forceMate failed");
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == forcedGoodSq &&
			  lastResult.front().score == mate_in(11),
		  "LABEL_FORCEMOVE mate distance must adjust by ply=1 from child");

	bool existed = false;
	check(engine.db_del(RULE_BOARD_SIZE, forcedGoodChild, existed, err) && existed, "db_del forcedGood failed");
	check(engine.db_del(RULE_BOARD_SIZE, forcedBadChild, existed, err) && existed, "db_del forcedBad failed");

	// First see what normal search picks at depth 4 from baseSeq.
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() != Square::NONE, "normal search returned no move");
	const Square naturalMove = lastResult.front().pv.front();

	// Block `naturalMove` in DB and verify search avoids it.
	std::vector<Square> blockedChild = baseSeq;
	blockedChild.push_back(naturalMove);
	Database::DBRecord blockRec{Database::LABEL_BLOCKMOVE, 0, 0, ""};
	check(engine.db_put(RULE_BOARD_SIZE, blockedChild, blockRec, err), "db_put block failed: " + err);

	engine.search_clear();
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() != naturalMove,
		  "LABEL_BLOCKMOVE child must be excluded from root selection");
	check(engine.db_del(RULE_BOARD_SIZE, blockedChild, existed, err) && existed, "db_del block failed");

	// 2. [P1-07] Auto-recording must upgrade an existing LABEL_NULL placeholder to LABEL_NONE so
	//    value/depth/bound survive flush and reload!
	Database::DBRecord nullPlaceholder{Database::LABEL_NULL, 0, 0, ""};
	check(engine.db_put(RULE_BOARD_SIZE, baseSeq, nullPlaceholder, err), "db_put nullPlaceholder failed");
	check(engine.set_options("DatabaseReadonly", 0), "set DatabaseReadonly=0 failed");
	check(engine.set_options("DatabaseWriteMinDepth", 4), "set DatabaseWriteMinDepth=4 failed");
	check(engine.set_options("DatabaseWritePly", 2), "set DatabaseWritePly=2 failed");
	engine.search_clear();
	engine.set_options("depth_limit", 6);
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();

	Database::DBRecord recorded;
	check(engine.db_query(RULE_BOARD_SIZE, baseSeq, recorded), "auto-record must write searched root position to DB");
	check(!recorded.is_null() && recorded.depth() >= 2,
		  "auto-record must upgrade LABEL_NULL placeholder to a non-null record with positive depth");
	check(engine.save_database(err), "save_database failed: " + err);
	check(std::filesystem::exists(path), "saved DB file must exist on disk");
	// Reload from disk to confirm upgraded LABEL_NULL persisted (not stripped to 0-byte null record).
	Database::YXDBStorage reloadAuto;
	check(reloadAuto.open(path, true, 0, false, err), "reload auto-recorded DB failed: " + err);
	Database::DBRecord reloadedAutoRec;
	check(reloadAuto.get(Database::construct_key(make_pos(baseSeq)), reloadedAutoRec) && !reloadedAutoRec.is_null() &&
			  reloadedAutoRec.depth() >= 2,
		  "upgraded LABEL_NULL record must survive flush and reload with non-null label and depth");

	// 3. [T01] Versioned DBClient cache invalidation: warm cache BEFORE db_del, then delete,
	//    then re-query with the SAME DBClient instance and confirm immediate miss!
	const std::vector<Square> bookRoot{Square(7, 7), Square(8, 8)};
	const Square bookSq(3, 3);
	std::vector<Square> bookChild = bookRoot;
	bookChild.push_back(bookSq);

	Database::DBRecord rootRec{Database::LABEL_NONE, 100, 0, ""};
	rootRec.set_depth_bound(20, BOUND_EXACT);
	Database::DBRecord childRec{Database::LABEL_NONE, -100, 0, ""};
	childRec.set_depth_bound(20, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, bookRoot, rootRec, err), "db_put bookRoot failed: " + err);
	check(engine.db_put(RULE_BOARD_SIZE, bookChild, childRec, err), "db_put bookChild failed: " + err);
	check(engine.get_database()->max_stones() >= 3, "max_stones() must reflect deepest stored position");

	check(engine.set_options("DatabaseReadonly", 1), "set DatabaseReadonly=1 failed");
	check(engine.set_options("DatabaseBookMinDepth", 16), "set DatabaseBookMinDepth=16 failed");
	engine.search_clear();
	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, bookRoot);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == bookSq,
		  "DatabaseBookMinDepth must return verified deep exact book child immediately");
	check(engine.set_options("DatabaseBookMinDepth", 0), "restore DatabaseBookMinDepth=0 failed");

	// Warm client cache on BOTH bookRoot and bookChild before deleting bookChild.
	Database::DBClient client(const_cast<Database::YXDBStorage*>(engine.get_database()));
	Database::DBRecord probed;
	check(client.query(make_pos(bookRoot), probed), "DBClient must hit bookRoot before del");
	check(client.query(make_pos(bookChild), probed) && probed.value == -100, "DBClient must hit bookChild before del");
	check(engine.db_del(RULE_BOARD_SIZE, bookChild, existed, err) && existed, "db_del bookChild failed");
	check(client.query(make_pos(bookRoot), probed), "DBClient must still hit bookRoot after del");
	check(!client.query(make_pos(bookChild), probed),
		  "warmed DBClient cache must immediately observe deleted bookChild as miss");

	// 4. Verify Engine::db_query_children preserves record text, and immediate T5 wins override LABEL_FORCEMOVE.
	Database::DBRecord textChild{Database::LABEL_NONE, 12, 0, "kept comment"};
	textChild.set_depth_bound(5, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, bookChild, textChild, err), "db_put textChild failed");
	const auto queriedChildren = engine.db_query_children(RULE_BOARD_SIZE, bookRoot);
	bool sawText = false;
	for (const auto& [sq, rec] : queriedChildren) {
		if (sq == bookSq && rec.text == "kept comment")
			sawText = true;
	}
	check(sawText, "Engine::db_query_children must preserve record text");

	const std::vector<Square> fourSeq{Square(7, 7), Square(7, 8), Square(8, 7),	 Square(8, 8),
									  Square(9, 7), Square(9, 8), Square(10, 7), Square(10, 8)};
	std::vector<Square> badForce = fourSeq;
	badForce.emplace_back(0, 0);
	Database::DBRecord staleForce{Database::LABEL_FORCEMOVE, -500, 0, ""};
	staleForce.set_depth_bound(20, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, badForce, staleForce, err), "db_put staleForce failed");
	engine.search_clear();
	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, fourSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() &&
			  (lastResult.front().pv.front() == Square(11, 7) || lastResult.front().pv.front() == Square(6, 7)),
		  "immediate 5-in-a-row win must override stale LABEL_FORCEMOVE");

	// 5. Verify DBKey::operator< distinguishes pass-move keys with equal stones vector & total count.
	Database::DBKey k2b0w;
	k2b0w.sideToMove = P1;
	k2b0w.numBlackStones = 2;
	k2b0w.numWhiteStones = 0;
	k2b0w.stones = {{5, 5}, {6, 6}};
	Database::DBKey k1b1w = k2b0w;
	k1b1w.numBlackStones = 1;
	k1b1w.numWhiteStones = 1;
	check((k1b1w < k2b0w) && !(k2b0w < k1b1w), "DBKey::operator< must distinguish differing numBlackStones");

	// 6. [T02] Verify distant DB child expansion genuinely works on a non-border root (where
	//    Opening::expandBorderCandidates does nothing) AND with LABEL_NONE (so dbWinMove promotion
	//    cannot mask expansion failure!). Put a deep exact -5000 (our +5000) LABEL_NONE record at (0,0)
	//    after center (7,7); without DB expansion, (0,0) is outside CAND_RANGE=2 and would never be searched.
	const std::vector<Square> centerSeq{Square(7, 7)};
	const std::vector<Square> farCornerChild{Square(7, 7), Square(0, 0)};
	Database::DBRecord farStrongRec{Database::LABEL_NONE, -5000, 0, "far-corner"};
	farStrongRec.set_depth_bound(20, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, farCornerChild, farStrongRec, err), "db_put farCornerChild failed");
	engine.search_clear();
	engine.set_options("DatabaseBookMinDepth", 0);
	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, centerSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == Square(0, 0),
		  "distant LABEL_NONE DB child (0,0) from center (7,7) must be expanded into root search");

	check(engine.close_database(err), "close_database failed: " + err);
	check(!engine.has_database(), "database must be detached after close_database");
	std::filesystem::remove_all(dir, ec);
}

void test_pr45_review_regressions() {
	std::error_code ec;
	const auto dir = unique_temp_dir("pr45_reg");

	// 1. Multi-dot filename backup must not overwrite sibling `team.db`.
	{
		const auto teamDb = dir / "team.db";
		const auto multiDotDb = dir / "team.openings.db";
		const auto expectedBak1 = dir / "team.openings_bak1.db";
		std::string err;

		Database::YXDBStorage sTeam;
		check(sTeam.open(teamDb, true, 1, false, err), "open team.db failed");
		Database::DBRecord rTeam{Database::LABEL_NONE, 990, 0, ""};
		rTeam.set_depth_bound(10, BOUND_EXACT);
		sTeam.set(Database::construct_key(make_pos({Square(7, 7)})), rTeam);
		check(sTeam.flush(err), "flush team.db failed");

		Database::YXDBStorage sMulti;
		check(sMulti.open(multiDotDb, true, 1, false, err), "open team.openings.db failed");
		Database::DBRecord rMulti{Database::LABEL_NONE, 75, 0, ""};
		rMulti.set_depth_bound(10, BOUND_EXACT);
		sMulti.set(Database::construct_key(make_pos({Square(7, 7)})), rMulti);
		check(sMulti.flush(err), "first flush team.openings.db failed");
		rMulti.value = 80;
		sMulti.set(Database::construct_key(make_pos({Square(7, 7)})), rMulti);
		check(sMulti.flush(err), "second flush team.openings.db failed");

		check(std::filesystem::exists(expectedBak1), "expected multi-dot backup team.openings_bak1.db");
		Database::YXDBStorage verifyTeam;
		check(verifyTeam.open(teamDb, true, 0, false, err), "reopen team.db failed");
		Database::DBRecord got;
		check(verifyTeam.get(Database::construct_key(make_pos({Square(7, 7)})), got) && got.value == 990,
			  "sibling team.db was clobbered by multi-dot backup");
	}

	// 2. [P2-01] Same-path reload keeps uncommitted writes; failed atomic replace (directory at target)
	//    keeps current DB intact for retry and cleans up unique temp file.
	{
		const auto dbA = dir / "reload_a.db";
		const auto dbB = dir / "reload_b.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([](const InfoFull&) {});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([](const std::vector<RootMove>&) {});

		std::string err;
		check(engine.set_options("DatabaseReadonly", 0), "set readonly=0 failed");
		check(engine.load_database(dbA, err), "load dbA failed: " + err);
		Database::DBRecord rec{Database::LABEL_NONE, 123, 0, "pending"};
		rec.set_depth_bound(8, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, rec, err), "db_put on dbA failed");

		// Reloading the exact same path must keep the uncommitted edit in memory.
		check(engine.load_database(dbA, err), "same-path reload failed: " + err);
		Database::DBRecord out;
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == 123,
			  "same-path reload lost uncommitted in-memory record");

		// Block atomic replacement by placing a directory at dbA itself (which does not exist on disk yet).
		std::filesystem::create_directory(dbA, ec);
		check(!engine.load_database(dbB, err) && !err.empty(), "switch must fail when old DB flush fails");
		check(engine.has_database() && engine.get_database()->is_dirty(), "old DB must remain attached and dirty");
		check(!engine.close_database(err) && !err.empty(), "close must fail when dirty DB flush fails");
		check(engine.has_database() && engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == 123,
			  "failed close must retain old DB and pending records");

		// Unblock and verify retry succeeds.
		std::filesystem::remove(dbA, ec);
		check(engine.save_database(err), "retry save_database failed: " + err);
		check(engine.close_database(err), "close_database after retry failed: " + err);
	}

	// 3. [P1-02 & P1-03] DBClient cross-D4 cache invalidation and concurrent multi-thread consistency.
	{
		const auto cachePath = dir / "d4_cache.db";
		Database::YXDBStorage storage;
		std::string err;
		check(storage.open(cachePath, true, 0, false, err), "open d4_cache.db failed");

		// Same DBClient queries A=(7,7)(7,6), writes updated value via D4-symmetric B=(7,7)(8,7),
		// then re-queries A — must immediately see updated value!
		const Position posA = make_pos({Square(7, 7), Square(7, 6)});
		const Position posB = make_pos({Square(7, 7), Square(8, 7)});
		check(posA.key() != posB.key(), "posA and posB must have distinct Zobrist keys");
		check(Database::construct_key(posA) == Database::construct_key(posB),
			  "posA and posB must share canonical DBKey");

		Database::DBRecord recOld{Database::LABEL_NONE, 10, 0, ""};
		recOld.set_depth_bound(5, BOUND_EXACT);
		storage.set(Database::construct_key(posA), recOld);

		Database::DBClient client(&storage);
		Database::DBRecord q1;
		check(client.query(posA, q1) && q1.value == 10, "initial query on posA must hit value 10");

		Database::DBRecord recNew{Database::LABEL_NONE, 250, 0, ""};
		recNew.set_depth_bound(12, BOUND_EXACT);
		check(client.save(posB, recNew, Database::OverwriteRule::Always), "save via posB failed");

		Database::DBRecord q2;
		check(client.query(posA, q2) && q2.value == 250 && q2.depth() == 12,
			  "re-query on D4-symmetric posA must observe new value 250 instead of stale cache");

		// Concurrent writers sharing storage: final query on every client must see the latest committed value.
		std::atomic<bool> startFlag{false};
		Database::DBClient clientA(&storage);
		Database::DBClient clientB(&storage);
		std::thread tA([&]() {
			while (!startFlag.load(std::memory_order_acquire)) {
			}
			for (int i = 1; i <= 40; ++i) {
				Database::DBRecord r{Database::LABEL_NONE, static_cast<Database::DBValue>(i), 0, ""};
				r.set_depth_bound(10 + i, BOUND_EXACT);
				clientA.save(posA, r, Database::OverwriteRule::BetterValueDepthBound);
				Database::DBRecord tmp;
				clientA.query(posB, tmp);
			}
		});
		std::thread tB([&]() {
			while (!startFlag.load(std::memory_order_acquire)) {
			}
			for (int i = 1; i <= 40; ++i) {
				Database::DBRecord r{Database::LABEL_NONE, static_cast<Database::DBValue>(100 + i), 0, ""};
				r.set_depth_bound(10 + i, BOUND_EXACT);
				clientB.save(posB, r, Database::OverwriteRule::BetterValueDepthBound);
				Database::DBRecord tmp;
				clientB.query(posA, tmp);
			}
		});
		startFlag.store(true, std::memory_order_release);
		tA.join();
		tB.join();

		Database::DBRecord truth, fromA, fromB;
		check(storage.get(Database::construct_key(posA), truth), "storage truth missing");
		check(clientA.query(posA, fromA) && fromA.value == truth.value && fromA.depth() == truth.depth(),
			  "clientA returned stale record after concurrent writes");
		check(clientB.query(posB, fromB) && fromB.value == truth.value && fromB.depth() == truth.depth(),
			  "clientB returned stale record after concurrent writes");
	}

	// 4. [P1-06, P2-05 / T05] Blocked sentinel (recursive & root), PV/IIR W/L clamping, TT invalidation,
	//    LABEL_LOSE ordering behind unknown moves, dbWinMove PV, multi-thread block.
	{
		const auto dbPath = dir / "search_reg.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		InfoFull lastFull{};
		bool sawFull = false;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([&](const InfoFull& info) {
			lastFull = info;
			sawFull = true;
		});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		std::string err;
		check(engine.set_options("DatabaseReadonly", 0), "set readonly=0 failed");
		check(engine.load_database(dbPath, err), "load search_reg.db failed");

		// dbput / dbdel must invalidate TT immediately without ucinewgame (even with TT-clear coalescing!).
		Database::DBRecord drawRec{Database::LABEL_DRAW, 0, 0, ""};
		drawRec.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, drawRec, err), "db_put draw on 7,7 failed");
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, {});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().score == VALUE_DRAW, "draw DB entry must produce score 0");

		bool existed = false;
		check(engine.db_del(RULE_BOARD_SIZE, {Square(7, 7)}, existed, err) && existed, "db_del 7,7 failed");
		engine.go(RULE_BOARD_SIZE, {});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().score != VALUE_DRAW,
			  "search after db_del must not return stale TT draw score");

		// [P2-05 / T05] Recursive VALUE_BLOCKED: empty board has single root move (7,7), and EVERY reply
		// in cands77 (root wide range, a superset of interior MovePicker range) is marked LABEL_BLOCKMOVE.
		// At depth 6 (deep enough for ply 1 after IIRReduction=2), root receives recursive VALUE_BLOCKED
		// and synchronizes VALUE_DRAW into RootMove & PV info cleanly.
		const Position p77 = make_pos({Square(7, 7)});
		const auto cands77 = genRootMove(p77);
		Database::DBRecord blockRec{Database::LABEL_BLOCKMOVE, 0, 0, ""};
		for (Square sq : cands77)
			check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), sq}, blockRec, err), "db_put block child failed");
		engine.set_options("DatabaseReadonly", 1);
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, {});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().score == VALUE_DRAW && lastFull.score == VALUE_DRAW,
			  "recursive all-blocked subtree must synchronize VALUE_DRAW into RootMove and PV info");

		// Direct all-blocked root at (7,7) must return bestmove none with VALUE_DRAW and never write fake mate.
		engine.set_options("DatabaseReadonly", 0);
		engine.set_options("DatabaseWritePly", 2);
		engine.set_options("DatabaseWriteMinDepth", 4);
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == Square::NONE &&
				  lastResult.front().score == VALUE_DRAW,
			  "all-blocked root must return bestmove none with VALUE_DRAW");
		Database::DBRecord parentAfterBlock;
		check(!engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, parentAfterBlock) ||
				  !Database::label_equals(parentAfterBlock.label, Database::LABEL_WIN),
			  "all-blocked root must never write fake LABEL_WIN to parent");

		// [P1-06] Depth-1 (IIR -> qsearch) and depth-6 PV search must BOTH clamp against child LABEL_LOSE bounds.
		check(engine.set_options("DatabaseReadonly", 1), "set readonly=1 failed");
		Database::DBRecord loseRec{Database::LABEL_LOSE, 29973, 0, ""};
		loseRec.set_depth_bound(1, BOUND_EXACT);
		for (Square sq : cands77)
			check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), sq}, loseRec, err), "db_put lose child failed");
		engine.set_options("depth_limit", 1);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && is_loss(lastResult.front().score),
			  "depth-1 IIR/qsearch path must still enforce child LABEL_LOSE clamp");
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && is_loss(lastResult.front().score),
			  "depth-6 PV search must clamp against child LABEL_LOSE bounds");
		for (Square sq : cands77)
			engine.db_del(RULE_BOARD_SIZE, {Square(7, 7), sq}, existed, err);

		// [P1-06] A single LABEL_LOSE child must be sorted AFTER unknown moves, never promoted to first move!
		const std::vector<Square> losingSeq{Square(1, 4), Square(9, 8), Square(3, 6)};
		std::vector<Square> losingChild = losingSeq;
		losingChild.emplace_back(4, 5);
		Database::DBRecord loseSingle{Database::LABEL_LOSE, 29973, 0, ""};
		loseSingle.set_depth_bound(28, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, losingChild, loseSingle, err), "db_put loseSingle failed");
		engine.set_options("depth_limit", 0);
		engine.set_options("nodes_limit", 1);
		engine.go(RULE_BOARD_SIZE, losingSeq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(4, 5),
			  "LABEL_LOSE child (4,5) must be sorted behind unknown moves and never chosen at nodes=1");
		engine.set_options("nodes_limit", 0);

		// [R12-P1-01 & T12-01] Continuous depth 1..6 regression on real freestyle15.db LABEL_LOSE (+29973, d28, exact):
		// With all sibling root moves of losingSeq blocked so (4,5) is the sole candidate, both default IIRReduction=2
		// and IIRReduction=0 must preserve the trusted losing score at EVERY depth 1, 2, 3, 4, 5, 6 (never dropping
		// LABEL_LOSE into raw qsearch at depths 2..4!).
		{
			const auto iirLosePath = dir / "r12_iir_lose_matrix.db";
			Engine iirEng(16ULL * 1024ULL * 1024ULL);
			std::vector<RootMove> iirRes;
			std::vector<InfoFull> iirPvs;
			iirEng.set_on_update_no_moves([](const InfoShort&) {});
			iirEng.set_on_update_full([&](const InfoFull& info) { iirPvs.push_back(info); });
			iirEng.set_on_iter([](const InfoIteration&) {});
			iirEng.set_on_bestmove([&](const std::vector<RootMove>& rms) { iirRes = rms; });
			std::string iirErr;
			check(iirEng.load_database(iirLosePath, iirErr), "load r12_iir_lose_matrix.db failed: " + iirErr);
			check(iirEng.set_options("DatabaseReadonly", 1), "set readonly=1 for R12-P1-01 failed");
			check(iirEng.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 for R12-P1-01 failed");
			check(iirEng.db_put(RULE_BOARD_SIZE, losingChild, loseSingle, iirErr), "put losingChild failed");
			for (Square sq : genRootMove(make_pos(losingSeq))) {
				if (sq == Square(4, 5))
					continue;
				std::vector<Square> blk = losingSeq;
				blk.push_back(sq);
				check(iirEng.db_put(RULE_BOARD_SIZE, blk, blockRec, iirErr), "put losingSeq sibling block failed");
			}
			iirEng.set_options("timeout_turn", 0);
			for (int iirRed : {2, 0}) {
				check(iirEng.set_options("IIRReduction", iirRed), "set IIRReduction for R12-P1-01 failed");
				for (int d : {1, 2, 3, 4, 5, 6}) {
					iirEng.set_options("depth_limit", d);
					iirRes.clear();
					iirPvs.clear();
					iirEng.search_clear();
					iirEng.go(RULE_BOARD_SIZE, losingSeq);
					iirEng.wait_for_search_finished();
					check(!iirRes.empty() && iirRes.front().pv.front() == Square(4, 5) &&
							  iirRes.front().score == -31972 && !iirPvs.empty() && iirPvs.back().depth == d &&
							  iirPvs.back().score == -31972,
						  "R12-P1-01 & T13-04 (IIR=" + std::to_string(iirRed) + ", depth=" + std::to_string(d) +
							  "): trusted LABEL_LOSE must reach target depth and return exact -31972");
				}
			}
		}
		engine.db_del(RULE_BOARD_SIZE, losingChild, existed, err);

		// Promoting dbWinMove in single-thread search must genuinely fire the post-search promotion branch
		// and emit a matching final PV update. Here White has a live 3-in-a-row at (0,0)-(0,2) so ply-1
		// qsearch enters a VCF move and immediately trips `nodes_limit=1` (`threads.stop=true`):
		// iterative_deepening() emits 1 aborted depth-1 non-winning PV (score 0), leaving rootMoves[0]
		// unscored; ONLY the post-search dbWinMove promotion branch emits the 2nd PV with bestmove (2,2),
		// winning score, and depth = db_ply_to_depth(10) = 20!
		const std::vector<Square> seq2{Square(7, 7), Square(8, 8)};
		const std::vector<Square> seqVcf{Square(7, 7), Square(0, 0),  Square(7, 10),
										 Square(0, 1), Square(10, 7), Square(0, 2)};
		std::vector<Square> winVcfChild = seqVcf;
		winVcfChild.emplace_back(2, 2);
		Database::DBRecord winChild{Database::LABEL_WIN, -29990, 0, ""};
		winChild.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, winVcfChild, winChild, err), "db_put winVcfChild failed");
		std::vector<InfoFull> winPvLog;
		engine.set_on_update_full([&](const InfoFull& info) {
			lastFull = info;
			sawFull = true;
			winPvLog.push_back(info);
		});
		sawFull = false;
		engine.set_options("depth_limit", 0);
		engine.set_options("nodes_limit", 1);
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, seqVcf);
		engine.wait_for_search_finished();
		check(winPvLog.size() == 2 && !is_win(winPvLog[0].score) && is_win(winPvLog[1].score) &&
				  winPvLog[1].depth == Database::db_ply_to_depth(10),
			  "search must finish non-winning before post-search dbWinMove promotion emits the winning promoted PV");
		check(!lastResult.empty() && lastResult.front().pv.front() == Square(2, 2) && is_win(lastResult.front().score),
			  "post-search dbWinMove promotion must select 2,2 with winning score");
		check(sawFull && !lastFull.pv.empty() && lastFull.pv.front() == Square(2, 2) && is_win(lastFull.score),
			  "final promoted info PV must match dbWinMove 2,2 and winning score");
		engine.set_options("nodes_limit", 0);
		engine.set_on_update_full([&](const InfoFull& info) {
			lastFull = info;
			sawFull = true;
		});
		engine.db_del(RULE_BOARD_SIZE, winVcfChild, existed, err);

		// Multi-thread search must sync root LABEL_BLOCKMOVE across all worker threads.
		check(engine.set_options("Threads", 2), "set Threads=2 failed");
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, seq2);
		engine.wait_for_search_finished();
		const Square naturalMt = lastResult.front().pv.front();
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), naturalMt}, blockRec, err),
			  "db_put mt block failed");
		engine.go(RULE_BOARD_SIZE, seq2);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != naturalMt,
			  "Threads=2 must exclude LABEL_BLOCKMOVE root candidate on all workers");
		check(engine.set_options("Threads", 1), "restore Threads=1 failed");

		// Over-long comment (> 65530 bytes) must be rejected cleanly.
		Database::DBRecord tooLong{Database::LABEL_NONE, 10, 0, std::string(Database::DB_MAX_TEXT_BYTES + 1, 'a')};
		tooLong.set_depth_bound(4, BOUND_EXACT);
		check(!engine.db_put(RULE_BOARD_SIZE, seq2, tooLong, err) && !err.empty(),
			  "comment exceeding DB_MAX_TEXT_BYTES must be rejected");

		check(engine.close_database(err), "close search_reg.db failed");
	}

	// 5. Legacy GBK->UTF-8, truncated header, null+text, streaming LZ4, OverwriteRule, safe format_label.
	{
		const auto legacyPath = dir / "legacy_gbk.db";
		{
			std::ofstream f(legacyPath, std::ios::binary | std::ios::trunc);
			const uint32_t numRecs = 1;
			f.write(reinterpret_cast<const char*>(&numRecs), sizeof(numRecs));
			const uint16_t keyLen = 5;
			const int8_t keyData[5] = {0, 15, 15, 7, 7};
			f.write(reinterpret_cast<const char*>(&keyLen), sizeof(keyLen));
			f.write(reinterpret_cast<const char*>(keyData), sizeof(keyData));
			const unsigned char gbk[4] = {0xB2, 0xE2, 0xCA, 0xD4}; // "测试" in GBK
			const uint16_t recLen = 5 + 4;
			const int8_t label = static_cast<int8_t>(Database::LABEL_NONE);
			const int16_t val = 10;
			const int16_t dbnd = static_cast<int16_t>((4 << 2) | BOUND_EXACT);
			f.write(reinterpret_cast<const char*>(&recLen), sizeof(recLen));
			f.write(reinterpret_cast<const char*>(&label), 1);
			f.write(reinterpret_cast<const char*>(&val), 2);
			f.write(reinterpret_cast<const char*>(&dbnd), 2);
			f.write(reinterpret_cast<const char*>(gbk), 4);
		}
		Database::YXDBStorage legacy;
		std::string err;
		check(legacy.open(legacyPath, false, 0, false, err), "open legacy GBK DB failed: " + err);
		check(legacy.flush(err), "flush transcoded legacy DB failed: " + err);

		Database::YXDBStorage reloaded;
		check(reloaded.open(legacyPath, false, 0, false, err), "reload transcoded DB failed: " + err);
		Database::DBRecord rec;
		check(reloaded.get(Database::construct_key(make_pos({Square(7, 7)})), rec), "query transcoded record failed");
		const std::string expectedUtf8("\xE6\xB5\x8B\xE8\xAF\x95", 6);
		check(rec.text == expectedUtf8, "legacy GBK comment was not transcoded to UTF-8");

		// Strict mode must fail on an invalid key header with truncated payload.
		const auto truncPath = dir / "trunc_invalid_hdr.db";
		{
			std::ofstream f(truncPath, std::ios::binary | std::ios::trunc);
			const uint32_t numRecs = 1;
			const uint16_t keyLen = 3;
			const int8_t badHdr[3] = {99, 15, 15};
			f.write(reinterpret_cast<const char*>(&numRecs), sizeof(numRecs));
			f.write(reinterpret_cast<const char*>(&keyLen), sizeof(keyLen));
			f.write(reinterpret_cast<const char*>(badHdr), sizeof(badHdr));
		}
		Database::YXDBStorage strictReader;
		check(!strictReader.open(truncPath, false, 0, false, err) && !err.empty(),
			  "strict open must reject invalid key header with truncated record payload");

		// Inserting LABEL_NULL with non-empty text normalizes to LABEL_NONE; empty text zeroes value/depth.
		const auto normPath = dir / "null_text.db";
		Database::YXDBStorage normDb;
		check(normDb.open(normPath, true, 0, false, err), "open null_text.db failed");
		Database::DBRecord nullWithText{Database::LABEL_NULL, 0, 0, "memo"};
		normDb.set(Database::construct_key(make_pos({Square(7, 7)})), nullWithText);
		Database::DBRecord nullWithJunk{Database::LABEL_NULL, 999, 0, ""};
		nullWithJunk.set_depth_bound(15, BOUND_EXACT);
		normDb.set(Database::construct_key(make_pos({Square(7, 7), Square(8, 8)})), nullWithJunk);
		Database::DBRecord nullCheck;
		check(normDb.get(Database::construct_key(make_pos({Square(7, 7), Square(8, 8)})), nullCheck) &&
				  nullCheck.is_null() && nullCheck.value == 0 && nullCheck.depthbound == 0,
			  "empty-text LABEL_NULL must zero value and depthbound in memory");
		check(normDb.flush(err), "flush null_text.db failed");
		Database::YXDBStorage normReload;
		check(normReload.open(normPath, true, 0, false, err), "reload null_text.db failed");
		Database::DBRecord normOut;
		check(normReload.get(Database::construct_key(make_pos({Square(7, 7)})), normOut) &&
				  normOut.label == Database::LABEL_NONE && normOut.text == "memo",
			  "LABEL_NULL with text must normalize to LABEL_NONE and survive reload");

		// Streaming LZ4 multi-chunk roundtrip (> 150 KiB raw payload across multiple 64 KiB chunks).
		const auto bigPath = dir / "streaming_lz4.db";
		Database::YXDBStorage bigWriter;
		check(bigWriter.open(bigPath, true, 0, false, err), "open streaming_lz4.db failed");
		const std::string payload(200, 'X');
		int inserted = 0;
		for (int x = 0; x < 15 && inserted < 900; ++x) {
			for (int y = 0; y < 15 && inserted < 900; ++y) {
				if (x == 7 && y == 7)
					continue;
				for (int x2 = 0; x2 < 4 && inserted < 900; ++x2) {
					if ((x2 == 7 && 0 == 7) || (x2 == x && 0 == y))
						continue;
					Database::DBRecord r{Database::LABEL_NONE, static_cast<Database::DBValue>(inserted), 0, payload};
					r.set_depth_bound(12, BOUND_EXACT);
					bigWriter.set(Database::construct_key(make_pos({Square(7, 7), Square(x, y), Square(x2, 0)})), r);
					++inserted;
				}
			}
		}
		const size_t expectedCount = bigWriter.size();
		check(bigWriter.flush(err), "flush streaming_lz4.db failed: " + err);
		Database::YXDBStorage bigReader;
		check(bigReader.open(bigPath, true, 0, false, err), "reload streaming_lz4.db failed: " + err);
		check(bigReader.size() == expectedCount, "streaming LZ4 record count mismatch");

		// OverwriteRule alignment: same mate distance BOUND_EXACT must overwrite non-exact bound.
		Database::DBRecord winUpper{Database::LABEL_WIN, -29990, 0, ""};
		winUpper.set_depth_bound(6, BOUND_UPPER);
		Database::DBRecord winExact{Database::LABEL_WIN, -29990, 0, ""};
		winExact.set_depth_bound(6, BOUND_EXACT);
		check(Database::check_overwrite(winUpper, winExact, Database::OverwriteRule::BetterValueDepthBound),
			  "same-distance BOUND_EXACT mate must overwrite non-exact mate");
		check(!Database::check_overwrite(winExact, winUpper, Database::OverwriteRule::BetterValueDepthBound),
			  "same-distance non-exact mate must not overwrite BOUND_EXACT mate");

		// [P2-04] Unknown raw DBLabel must format safely as hex instead of raw control byte.
		check(Database::format_label(static_cast<Database::DBLabel>('\n')) == "0x0a",
			  "unknown control DBLabel must format as safe hex escape");

		// [R2-P2-02] Strict LZ4 load must reject BOTH a duplicated non-empty 2nd frame AND a 0-byte empty 2nd frame
		// (the 0-byte empty frame specifically tests that underflow() stops at frameComplete instead of consuming it).
		const auto frame1Path = dir / "frame1.db";
		const auto concatPath = dir / "concat_two_frames.db";
		const auto concatEmptyPath = dir / "concat_empty_frame2.db";
		Database::YXDBStorage frameWriter;
		check(frameWriter.open(frame1Path, true, 0, false, err), "open frame1.db failed");
		Database::DBRecord fRec{Database::LABEL_NONE, 42, 0, "f1"};
		fRec.set_depth_bound(8, BOUND_EXACT);
		frameWriter.set(Database::construct_key(make_pos({Square(7, 7)})), fRec);
		check(frameWriter.flush(err), "flush frame1.db failed: " + err);
		{
			std::ifstream in1(frame1Path, std::ios::binary);
			std::string bytes((std::istreambuf_iterator<char>(in1)), std::istreambuf_iterator<char>());
			check(!bytes.empty(), "frame1.db must be non-empty");
			std::ofstream outConcat(concatPath, std::ios::binary | std::ios::trunc);
			outConcat.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
			outConcat.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
			// Valid 11-byte empty LZ4 frame (0 decompressed bytes): magic + FLG(0x60) + BD(0x40) + HC(0x82) +
			// EndMark(0).
			static constexpr unsigned char emptyLz4Frame[11] = {0x04, 0x22, 0x4D, 0x18, 0x60, 0x40,
																0x82, 0x00, 0x00, 0x00, 0x00};
			std::ofstream outEmpty2(concatEmptyPath, std::ios::binary | std::ios::trunc);
			outEmpty2.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
			outEmpty2.write(reinterpret_cast<const char*>(emptyLz4Frame), sizeof(emptyLz4Frame));
		}
		Database::YXDBStorage concatStrict;
		check(!concatStrict.open(concatPath, true, 0, false, err) && !err.empty(),
			  "strict LZ4 load must reject concatenated 2nd LZ4 frame");
		Database::YXDBStorage concatEmptyStrict;
		check(!concatEmptyStrict.open(concatEmptyPath, true, 0, false, err) && !err.empty(),
			  "strict LZ4 load must reject concatenated 0-byte empty 2nd LZ4 frame");

		// [R2-P2-06 & R3-P2-03] Malformed / out-of-bounds / duplicate-stone DBKeys must be safe to compare and
		// rejected by public storage APIs so flush() can never produce an unreloadable DB file.
		Database::DBKey badKeyA;
		badKeyA.numBlackStones = 1;
		badKeyA.numWhiteStones = 0;
		Database::DBKey badKeyB = badKeyA;
		Database::to_smallest_key(badKeyA);
		check(!(badKeyA < badKeyB) && !(badKeyB < badKeyA), "malformed empty-stones DBKey compare must be safe");
		Database::DBKey goodKey = Database::construct_key(make_pos({Square(7, 7)}));
		check((badKeyA < goodKey) != (goodKey < badKeyA), "malformed vs valid DBKey must maintain strict weak order");
		const Database::DBKey badChild = Database::construct_child_key(badKeyA, Square(7, 7));
		check(badChild.stones.empty(), "construct_child_key must safely handle malformed parent DBKey");

		const auto validApiPath = dir / "valid_key_guard.db";
		Database::YXDBStorage guardedStore;
		check(guardedStore.open(validApiPath, true, 0, false, err), "open valid_key_guard.db failed");
		Database::DBKey oobKey;
		oobKey.boardWidth = 15;
		oobKey.boardHeight = 15;
		oobKey.sideToMove = P2;
		oobKey.numBlackStones = 1;
		oobKey.numWhiteStones = 0;
		oobKey.stones = {{15, 7}};
		Database::DBKey dupKey;
		dupKey.boardWidth = 15;
		dupKey.boardHeight = 15;
		dupKey.sideToMove = P1;
		dupKey.numBlackStones = 1;
		dupKey.numWhiteStones = 1;
		dupKey.stones = {{7, 7}, {7, 7}};
		guardedStore.set(oobKey, fRec);
		guardedStore.set(dupKey, fRec);
		check(!guardedStore.save_with_rule(oobKey, fRec, Database::OverwriteRule::Always),
			  "save_with_rule must reject out-of-bounds stone coordinates");
		check(!guardedStore.save_with_rule(dupKey, fRec, Database::OverwriteRule::Always),
			  "save_with_rule must reject duplicate stone coordinates");
		check(guardedStore.size() == 0, "invalid DBKeys must never be inserted by YXDBStorage::set");

		// [R4-P2-03] Non-canonical D4-equivalent keys written via public API must canonicalize on write
		// (so size stays 1 and flush/reload preserves exact count and latest value without silent loss).
		Database::DBKey rawA;
		rawA.boardWidth = 15;
		rawA.boardHeight = 15;
		rawA.sideToMove = P2;
		rawA.numBlackStones = 1;
		rawA.numWhiteStones = 0;
		rawA.stones = {{0, 0}};
		Database::DBKey rawB = rawA;
		rawB.stones = {{14, 14}};
		Database::DBRecord recA1{Database::LABEL_NONE, 11, 0, "a1"};
		recA1.set_depth_bound(6, BOUND_EXACT);
		Database::DBRecord recB2{Database::LABEL_NONE, 77, 0, "b2"};
		recB2.set_depth_bound(8, BOUND_EXACT);
		guardedStore.set(rawA, recA1);
		guardedStore.set(rawB, recB2);
		Database::DBRecord gotA, gotB, gotVA, gotVB;
		uint64_t verA = 0, verB = 0;
		check(guardedStore.size() == 1, "D4-equivalent non-canonical keys must merge to 1 canonical entry");
		check(guardedStore.get(rawA, gotA) && gotA.value == 77, "get(rawA) must see canonical update");
		check(guardedStore.get(rawB, gotB) && gotB.value == 77, "get(rawB) must see canonical update");
		// [R5-P3-01] get_versioned() must share canonical D4 fallback parity with get().
		check(guardedStore.get_versioned(rawA, gotVA, Database::RECORD_MASK_ALL, verA) && gotVA.value == 77,
			  "get_versioned(rawA) must see canonical update");
		check(guardedStore.get_versioned(rawB, gotVB, Database::RECORD_MASK_ALL, verB) && gotVB.value == 77 &&
				  verA == verB,
			  "get_versioned(rawB) must match get(rawB) via D4 canonical fallback at same version");
		check(guardedStore.flush(err), "flush guardedStore failed: " + err);
		Database::YXDBStorage reloadGuarded;
		check(reloadGuarded.open(validApiPath, true, 0, false, err), "reload guardedStore failed: " + err);
		check(reloadGuarded.size() == 1 && reloadGuarded.get(rawB, gotB) && gotB.value == 77,
			  "reloaded DB must preserve canonical single entry and latest value");
		uint64_t reloadVer = 0;
		check(reloadGuarded.get_versioned(rawB, gotVB, Database::RECORD_MASK_ALL, reloadVer) && gotVB.value == 77,
			  "reloaded DB get_versioned(rawB) must match canonical entry");
	}

	// 6. [R2-P1-02, R2-P1-03, R2-P1-04, R2-P2-05] Astra Round 2 engine-level regressions.
	{
		const auto r2Path = dir / "r2_search.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		std::vector<InfoFull> pvEvents;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([&](const InfoFull& info) { pvEvents.push_back(info); });
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		std::string err;
		check(engine.load_database(r2Path, err), "load r2_search.db failed: " + err);

		// [R2-P1-02] MultiPV=2 on an asymmetric root (trivial D4 stabilizer so every candidate has a unique DBKey):
		// root moves constrained to [moveA LABEL_LOSE, moveB recursively all-blocked].
		// moveB must NEVER receive fake VALUE_DRAW (0) and get sorted ahead of moveA as bestmove!
		const std::vector<Square> r2Parent{Square(7, 7), Square(8, 8)};
		const std::vector<Square> r2Root{Square(7, 7), Square(8, 8), Square(6, 7)};
		const Square moveA(7, 6);
		const Square moveB(9, 8);
		const auto allCands = genRootMove(make_pos(r2Root));
		Database::DBRecord blockRec{Database::LABEL_BLOCKMOVE, 0, 0, ""};
		for (Square sq : allCands) {
			if (sq == moveA || sq == moveB)
				continue;
			std::vector<Square> seq = r2Root;
			seq.push_back(sq);
			check(engine.db_put(RULE_BOARD_SIZE, seq, blockRec, err), "db_put root block failed");
		}
		std::vector<Square> seqA = r2Root;
		seqA.push_back(moveA);
		std::vector<Square> seqB = r2Root;
		seqB.push_back(moveB);
		Database::DBRecord loseA{Database::LABEL_LOSE, 29973, 0, "lose-a"};
		loseA.set_depth_bound(6, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, seqA, loseA, err), "db_put loseA failed");
		for (Square reply : genRootMove(make_pos(seqB))) {
			std::vector<Square> seqBChild = seqB;
			seqBChild.push_back(reply);
			check(engine.db_put(RULE_BOARD_SIZE, seqBChild, blockRec, err), "db_put moveB child block failed");
		}
		check(engine.set_options("MultiPV", 2), "set MultiPV=2 failed");
		check(engine.set_options("DatabaseReadonly", 1), "set readonly=1 failed");
		engine.set_options("depth_limit", 6);
		pvEvents.clear();
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, r2Root);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == moveA && is_loss(lastResult.front().score),
			  "MultiPV=2 must keep unblocked moveA as bestmove and never promote recursively blocked moveB");
		check(!pvEvents.empty() && pvEvents.back().multiPV == 1 && !pvEvents.back().pv.empty() &&
				  pvEvents.back().pv.front() == moveA,
			  "MultiPV=2 final PV must truncate to valid unblocked line (moveA) without bogus multipv 2 draw");

		// [R5-P2-02] Public Engine::db_query / db_query_children / db_put / db_del must reject invalid
		// board sizes, out-of-bounds/NONE squares, duplicate squares, and oversized sequences before make_move().
		{
			Database::DBRecord probeRec;
			Database::DBRecord putRec{Database::LABEL_NONE, 12, 0, "bad-input"};
			bool badExisted = true;
			std::string badErr;
			const std::vector<std::pair<int, std::vector<Square>>> invalidInputs = {
				{14, {Square(7, 7)}},
				{16, {Square(7, 7)}},
				{0, {}},
				{RULE_BOARD_SIZE, {Square::NONE}},
				{RULE_BOARD_SIZE, {Square(-1)}},
				{RULE_BOARD_SIZE, {Square(BOARD_SIZE)}},
				{RULE_BOARD_SIZE, {Square(-1, 7)}},
				{RULE_BOARD_SIZE, {Square(15, 7)}},
				{RULE_BOARD_SIZE, {Square(7, 7), Square(7, 7)}},
				{RULE_BOARD_SIZE, std::vector<Square>(size_t(RULE_BOARD_SIZE * RULE_BOARD_SIZE + 1), Square(7, 7))},
			};
			for (const auto& [badSize, badSeq] : invalidInputs) {
				check(!engine.db_query(badSize, badSeq, probeRec), "db_query must reject invalid board/move input");
				check(engine.db_query_children(badSize, badSeq).empty(),
					  "db_query_children must reject invalid board/move input");
				badErr.clear();
				check(!engine.db_put(badSize, badSeq, putRec, badErr) && !badErr.empty(),
					  "db_put must fail cleanly with error on invalid board/move input");
				if (badSeq.size() > size_t(RULE_BOARD_SIZE * RULE_BOARD_SIZE))
					check(badErr.find("capacity") != std::string::npos,
						  "oversized move sequence must be rejected by capacity check before duplicate check, got: " +
							  badErr);
				badErr.clear();
				badExisted = true;
				check(!engine.db_del(badSize, badSeq, badExisted, badErr) && !badExisted && !badErr.empty(),
					  "db_del must fail cleanly with error on invalid board/move input");
				if (badSeq.size() > size_t(RULE_BOARD_SIZE * RULE_BOARD_SIZE))
					check(badErr.find("capacity") != std::string::npos,
						  "db_del oversized sequence must report capacity error, got: " + badErr);
			}
		}

		// [R6-P3-01 & R6-P2-03] Field mask parity on initial insert vs update for set() and save_with_rule(),
		// plus concurrent thread-safe config accessors during flush().
		{
			const auto maskPath = dir / "r6_mask_and_sync.db";
			Database::YXDBStorage ms;
			check(ms.open(maskPath, true, 0, false, err), "open maskPath failed: " + err);
			Database::DBKey k1 = Database::construct_key(make_pos({Square(7, 7), Square(7, 8)}));
			Database::DBKey k2 = Database::construct_key(make_pos({Square(7, 7), Square(8, 8)}));
			Database::DBRecord richRec{Database::LABEL_NONE, 123, 0, "private comment"};
			richRec.set_depth_bound(12, BOUND_EXACT);

			// Initial insert with RECORD_MASK_LABEL must NOT copy value, depth/bound, or text!
			ms.set(k1, richRec, Database::RECORD_MASK_LABEL);
			Database::DBRecord got1;
			check(ms.get(k1, got1) && got1.label == Database::LABEL_NONE && got1.value == 0 && got1.depthbound == 0 &&
					  got1.text.empty(),
				  "initial set(RECORD_MASK_LABEL) must only populate label, leaving value/depth/text default");
			// Subsequent update with RECORD_MASK_TEXT must preserve existing label/value/depth while adding text.
			ms.set(k1, richRec, Database::RECORD_MASK_TEXT);
			check(ms.get(k1, got1) && got1.value == 0 && got1.depthbound == 0 && got1.text == "private comment",
				  "update set(RECORD_MASK_TEXT) must update only text");

			// Initial save_with_rule(RECORD_MASK_LVDB) must populate label/value/depthbound but NOT text!
			check(ms.save_with_rule(k2, richRec, Database::OverwriteRule::Always, Database::RECORD_MASK_LVDB),
				  "initial save_with_rule(RECORD_MASK_LVDB) failed");
			Database::DBRecord got2;
			check(ms.get(k2, got2) && got2.value == 123 && got2.depth() == 12 && got2.bound() == BOUND_EXACT &&
					  got2.text.empty(),
				  "initial save_with_rule(RECORD_MASK_LVDB) must omit unmasked text");

			// [R7-P3-02 & R8-P3-01] Verify YXDBStorage::get_child matches get(construct_child_key(...)) on hits &
			// misses, and rejects malformed parent keys even when an empty-board record exists in storage!
			{
				const Database::DBKey emptyKey = Database::construct_key(make_pos({}));
				Database::DBRecord emptyRec{Database::LABEL_NONE, 352, 0, "empty-board"};
				emptyRec.set_depth_bound(30, BOUND_EXACT);
				ms.set(emptyKey, emptyRec);

				const Position rootP = make_pos({Square(7, 7)});
				const Database::DBKey rawP = Database::construct_raw_key(rootP);
				Database::DBRecord directRec, childRec;
				const bool h1 = ms.get(Database::construct_child_key(rawP, Square(8, 8)), directRec);
				const bool h2 = ms.get_child(rawP, Square(8, 8), childRec);
				check(h1 == h2 && h2 && directRec.value == childRec.value && directRec.label == childRec.label,
					  "YXDBStorage::get_child must match get(construct_child_key) on hit");
				Database::DBRecord missRec;
				check(!ms.get_child(rawP, Square(0, 0), missRec),
					  "YXDBStorage::get_child must return false on missing canonical child");

				// Malformed parent key (numBlackStones=1, stones empty) must NOT fall back to DBKey{} empty board!
				Database::DBKey malformedParent;
				malformedParent.numBlackStones = 1;
				Database::DBRecord badRec;
				check(
					!ms.get_child(malformedParent, Square(7, 7), badRec),
					"R8-P3-01: get_child() with malformed parent key must return false, never hit empty-board record");
				check(!ms.get_child(rawP, Square(-1, 0), badRec) && !ms.get_child(rawP, Square(15, 0), badRec),
					  "R8-P3-01: get_child() with out-of-bounds square must return false");
			}

			// [R8-P2-03] save_with_rule() must evaluate check_overwrite() on the masked & normalized candidate,
			// never letting an unmasked label in `record` downgrade depth/value under BetterValueDepthBound!
			{
				const Database::DBKey kMask = Database::construct_key(make_pos({Square(6, 6), Square(7, 7)}));
				Database::DBRecord deepNorm{Database::LABEL_NONE, 120, 0, "deep-norm"};
				deepNorm.set_depth_bound(20, BOUND_EXACT);
				ms.set(kMask, deepNorm);

				Database::DBRecord shallowWin{Database::LABEL_WIN, -29990, 0, "shallow-win"};
				shallowWin.set_depth_bound(1, BOUND_EXACT);

				// Depth-only mask: candidate keeps LABEL_NONE & value 120, downgrades depth 20 -> 1 -> MUST REJECT!
				check(!ms.save_with_rule(kMask, shallowWin, Database::OverwriteRule::BetterValueDepthBound,
										 Database::RECORD_MASK_DEPTHBOUND),
					  "R8-P2-03: save_with_rule(RECORD_MASK_DEPTHBOUND) must reject depth 20->1 downgrade");
				Database::DBRecord afterReject;
				check(ms.get(kMask, afterReject) && afterReject.label == Database::LABEL_NONE &&
						  afterReject.value == 120 && afterReject.depth() == 20,
					  "R8-P2-03: rejected depth-only mask must leave existing depth-20 record intact");

				// Value-only mask: same label (none) & same depth (20) & same bound (exact) -> MUST REJECT!
				check(!ms.save_with_rule(kMask, shallowWin, Database::OverwriteRule::BetterValueDepthBound,
										 Database::RECORD_MASK_VALUE),
					  "R8-P2-03: save_with_rule(RECORD_MASK_VALUE) with equal depth/label must reject");
				check(ms.get(kMask, afterReject) && afterReject.value == 120 && afterReject.depth() == 20,
					  "R8-P2-03: rejected value-only mask must preserve value 120");

				// Label-only mask: upgrading none -> w while preserving depth 20 -> MUST ACCEPT!
				check(ms.save_with_rule(kMask, shallowWin, Database::OverwriteRule::BetterValueDepthBound,
										Database::RECORD_MASK_LABEL),
					  "R8-P2-03: save_with_rule(RECORD_MASK_LABEL) upgrading none->w must accept");
				Database::DBRecord afterAccept;
				check(ms.get(kMask, afterAccept) && afterAccept.label == Database::LABEL_WIN &&
						  afterAccept.value == 120 && afterAccept.depth() == 20,
					  "R8-P2-03: label-only upgrade must keep depth 20 and value 120");
			}

			// [Sec 7.5 & T8-05] Concurrent config read/write + flush with phased interleaving handshake guaranteeing
			// config accessors execute strictly between flushes (not purely serialized before or after).
			std::atomic<bool> cfgStarted{false};
			std::atomic<bool> stopCfg{false};
			std::atomic<int> cfgIters{0};
			std::thread cfgThread([&]() {
				cfgStarted.store(true, std::memory_order_release);
				for (int i = 0; i < 64 || !stopCfg.load(std::memory_order_relaxed); ++i) {
					ms.set_compressed((i & 1) == 0);
					ms.set_backups(i % 2);
					(void)ms.is_compressed();
					(void)ms.path();
					cfgIters.fetch_add(1, std::memory_order_release);
				}
			});
			while (!cfgStarted.load(std::memory_order_acquire) || cfgIters.load(std::memory_order_acquire) == 0)
				std::this_thread::yield();
			int prevObservedCfg = 0;
			int observedInterleaves = 0;
			for (int i = 0; i < 4; ++i) {
				std::string flushErr;
				check(ms.flush(flushErr), "concurrent flush failed: " + flushErr);
				ms.set(k1, richRec, Database::RECORD_MASK_LABEL);
				if (i < 3) {
					prevObservedCfg = cfgIters.load(std::memory_order_acquire);
					while (cfgIters.load(std::memory_order_acquire) == prevObservedCfg)
						std::this_thread::yield();
					++observedInterleaves;
				}
			}
			stopCfg.store(true, std::memory_order_relaxed);
			cfgThread.join();
			check(cfgIters.load(std::memory_order_relaxed) >= 64 && observedInterleaves == 3,
				  "T8-05: concurrent config thread must interleave strictly between flushes");
		}

		// [R3-P1-02 & R4-P1-01 & R4-P1-02] Even if moveB ALSO carries LABEL_WIN (identified as dbWinMove),
		// once search confirms all replies under moveB are LABEL_BLOCKMOVE, neither shallow depth=1/2/3 re-search,
		// post-search dbWinMove promotion, nor node-budget expiry right after blocking moveB (wideReplyCnt+1/+2)
		// may ever resurrect moveB in MultiPV=1 or MultiPV=2!
		Database::DBRecord winB{Database::LABEL_WIN, -29990, 0, "win-b-blocked"};
		winB.set_depth_bound(6, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, seqB, winB, err), "db_put winB failed");
		check(engine.set_options("IIRReduction", 0), "set IIRReduction=0 failed");
		for (int d : {1, 2, 3}) {
			engine.set_options("depth_limit", d);
			engine.set_options("nodes_limit", 0);
			for (size_t mpv : {size_t(2), size_t(1)}) {
				check(engine.set_options("MultiPV", mpv), "set MultiPV failed");
				pvEvents.clear();
				engine.search_clear();
				engine.go(RULE_BOARD_SIZE, r2Root);
				engine.wait_for_search_finished();
				check(!lastResult.empty() && lastResult.front().pv.front() == moveA &&
						  is_loss(lastResult.front().score),
					  "depth=" + std::to_string(d) + " MultiPV=" + std::to_string(mpv) +
						  " must never resurrect recursively blocked moveB");
				check(!pvEvents.empty(), "depth=" + std::to_string(d) + " MultiPV=" + std::to_string(mpv) +
											 " must publish at least one PV event");
				for (const InfoFull& ev : pvEvents) {
					check(!ev.pv.empty() && ev.pv.front() == moveA, "every published PV at depth=" + std::to_string(d) +
																		" must select moveA, never blocked moveB");
				}
			}
		}
		// [R4-P1-02 & R5-P1-01 & Sec 7.3] Exact node-budget cutoffs with wide-expansion block proof:
		//   Proving moveB recursively blocked requires 1 (moveB) + wideReplyCnt (all SQUARE3_LINE4 replies):
		//   - nodes = wideReplyCnt stops 1 node before all wide replies under moveB are checked: moveB MUST NOT
		//     be prematurely marked dbBlocked in MultiPV=1 or MultiPV=2!
		//   - nodes = wideReplyCnt + 1 / wideReplyCnt + 2 abort right after moveB is proven recursively blocked:
		//     moveB MUST be marked dbBlocked, bestmove MUST be moveA, and final multiPV=1 PV MUST be moveA!
		const size_t wideReplyCnt = genRootMove(make_pos(seqB)).size();
		check(wideReplyCnt > 58, "expected seqB wide reply count to exceed compact count");
		engine.set_options("depth_limit", 0);
		for (size_t mpv : {size_t(1), size_t(2)}) {
			check(engine.set_options("MultiPV", mpv), "set MultiPV for pre-proof boundary test failed");
			engine.set_options("nodes_limit", wideReplyCnt);
			engine.search_clear();
			engine.go(RULE_BOARD_SIZE, r2Root);
			engine.wait_for_search_finished();
			check(!lastResult.empty() &&
					  (lastResult.front().pv.front() == moveA || lastResult.front().pv.front() == moveB) &&
					  lastResult.front().score != -VALUE_BLOCKED && lastResult.front().score != VALUE_BLOCKED,
				  "MultiPV=" + std::to_string(mpv) +
					  " nodes=wideReplyCnt pre-proof boundary abort must finish cleanly without sentinel score");
			check(!EngineTestAccess::root_move_is_blocked(engine, moveB),
				  "MultiPV=" + std::to_string(mpv) +
					  " nodes=wideReplyCnt must not prematurely mark moveB blocked before all wide replies finish");
		}
		for (size_t mpv : {size_t(1), size_t(2)}) {
			check(engine.set_options("MultiPV", mpv), "set MultiPV for post-proof node-cap test failed");
			for (size_t nodeCap : {wideReplyCnt + 1, wideReplyCnt + 2}) {
				engine.set_options("nodes_limit", nodeCap);
				pvEvents.clear();
				engine.search_clear();
				engine.go(RULE_BOARD_SIZE, r2Root);
				engine.wait_for_search_finished();
				check(!lastResult.empty() && lastResult.front().pv.front() == moveA &&
						  EngineTestAccess::root_move_is_blocked(engine, moveB),
					  "MultiPV=" + std::to_string(mpv) + " nodes=" + std::to_string(nodeCap) +
						  " abort after blocking moveB must mark moveB blocked and return unblocked moveA");
				const InfoFull* lastPv1 = nullptr;
				for (const InfoFull& ev : pvEvents) {
					if (ev.multiPV == 1)
						lastPv1 = &ev;
				}
				check(lastPv1 != nullptr && !lastPv1->pv.empty() && lastPv1->pv.front() == moveA,
					  "MultiPV=" + std::to_string(mpv) + " nodes=" + std::to_string(nodeCap) +
						  " final multiPV=1 PV must select unblocked moveA");
			}
		}
		engine.set_options("nodes_limit", 0);

		// [R5-P1-01 & R12-P1-02 & T12-02] Complete 4-case interior expansion matrix under seqB:
		//   1. All 90 wide replies = x, no extra DB reply -> moveB blocked, picks moveA (verified above);
		//   2. 89 wide replies = x, 1 strictly wide-only reply = LABEL_LOSE -> expands wide, wins with moveB;
		//   3. Trusted consistent DB (moveB = LABEL_NONE(0), no LABEL_WIN): all 90 wide replies = x, non-local
		//      (0,0) = LABEL_DRAW -> interior DB fallback discovers (0,0), keeps moveB unblocked, draws with moveB;
		//   4. Non-local (0,0) = LABEL_NULL -> ignores NULL, keeps moveB blocked, picks moveA.
		//   Plus neutralized vs unneutralized T4H3 interior non-local check verifying mandatory T4H3 defense is
		//   never bypassed by a non-local quiet DB move.
		{
			const Position posB = make_pos(seqB);
			const auto wideReplies = genRootMove(posB);
			std::vector<Square> compactReplies;
			{
				MainHistory mh{};
				CounterMoveHistory cmh{};
				ContinuationHistory c1{}, c2{};
				SearchParams sp{};
				MovePicker compactMp(P_main, posB, &mh, &cmh, Square::NONE, &sp, 1, &c1, &c2, /*wideRange=*/false);
				for (Square sq = compactMp.nextMove(); sq != Square::NONE; sq = compactMp.nextMove())
					compactReplies.push_back(sq);
			}
			Square wideOnlyReply = Square::NONE;
			for (Square sq : wideReplies) {
				if (std::find(compactReplies.begin(), compactReplies.end(), sq) == compactReplies.end()) {
					wideOnlyReply = sq;
					break;
				}
			}
			check(wideOnlyReply != Square::NONE, "expected at least one strictly wide-only reply under seqB");
			std::vector<Square> seqBWide = seqB;
			seqBWide.push_back(wideOnlyReply);
			// Mark seqBWide as LABEL_LOSE (+29992): Black playing wideOnlyReply loses -> White's moveB WINS!
			Database::DBRecord wideLose{Database::LABEL_LOSE, 29992, 0, "wide-reply-lose"};
			wideLose.set_depth_bound(6, BOUND_EXACT);
			check(engine.db_put(RULE_BOARD_SIZE, seqBWide, wideLose, err), "db_put seqBWide failed");
			for (int d : {1, 2, 3}) {
				engine.set_options("depth_limit", d);
				for (size_t mpv : {size_t(1), size_t(2)}) {
					check(engine.set_options("MultiPV", mpv), "set MultiPV for wide-expand test failed");
					pvEvents.clear();
					engine.search_clear();
					engine.go(RULE_BOARD_SIZE, r2Root);
					engine.wait_for_search_finished();
					check(!lastResult.empty() && lastResult.front().pv.front() == moveB &&
							  is_win(lastResult.front().score),
						  "depth=" + std::to_string(d) + " MultiPV=" + std::to_string(mpv) +
							  " must expand wide past all-blocked compact replies and win with moveB");
					check(!EngineTestAccess::root_move_is_blocked(engine, moveB),
						  "moveB must not be marked dbBlocked when an unblocked wide reply exists");
					const InfoFull* lastPv1 = nullptr;
					for (const InfoFull& ev : pvEvents) {
						if (ev.multiPV == 1)
							lastPv1 = &ev;
					}
					check(lastPv1 != nullptr && !lastPv1->pv.empty() && lastPv1->pv.front() == moveB &&
							  is_win(lastPv1->score),
						  "wide-expand test must publish winning moveB as multiPV=1");
				}
			}
			// Restore wideOnlyReply back to LABEL_BLOCKMOVE (now all 90 wide replies under seqB are blocked).
			check(engine.db_put(RULE_BOARD_SIZE, seqBWide, blockRec, err), "restore seqBWide block failed");

			// [R12-P1-02 & T12-02 Case 3 & 4] Trusted consistent DB (seqB = LABEL_NONE(0), NOT LABEL_WIN;
			// seqB + (0,0) = LABEL_DRAW): must discover non-local (0,0), pick moveB with VALUE_DRAW, and
			// keep moveB unblocked; replacing (0,0) with LABEL_NULL must ignore NULL and pick moveA.
			Database::DBRecord neutralB{Database::LABEL_NONE, 0, 0, "neutral-b"};
			neutralB.set_depth_bound(6, BOUND_EXACT);
			Database::DBRecord drawNonLocal{Database::LABEL_DRAW, 0, 0, "nl-draw"};
			drawNonLocal.set_depth_bound(6, BOUND_EXACT);
			check(engine.db_put(RULE_BOARD_SIZE, seqB, neutralB, err), "put neutralB failed");
			const Square nonLocalReply(0, 0);
			check(std::find(wideReplies.begin(), wideReplies.end(), nonLocalReply) == wideReplies.end(),
				  "(0,0) must lie outside SQUARE3_LINE4 wide candidates of seqB");
			std::vector<Square> seqBNonLocal = seqB;
			seqBNonLocal.push_back(nonLocalReply);
			check(engine.db_put(RULE_BOARD_SIZE, seqBNonLocal, drawNonLocal, err), "db_put seqBNonLocal draw failed");
			for (int d : {1, 2, 3}) {
				engine.set_options("depth_limit", d);
				for (size_t mpv : {size_t(1), size_t(2)}) {
					check(engine.set_options("MultiPV", mpv), "set MultiPV for non-local draw test failed");
					pvEvents.clear();
					engine.search_clear();
					engine.go(RULE_BOARD_SIZE, r2Root);
					engine.wait_for_search_finished();
					check(!lastResult.empty() && lastResult.front().pv.front() == moveB &&
							  lastResult.front().score == VALUE_DRAW &&
							  !EngineTestAccess::root_move_is_blocked(engine, moveB),
						  "R12-P1-02 (depth=" + std::to_string(d) + ", MultiPV=" + std::to_string(mpv) +
							  "): consistent DB with non-local (0,0)=d must draw with moveB, never block moveB");
				}
			}

			Database::DBRecord nullRec{};
			nullRec.label = Database::LABEL_NULL;
			check(engine.db_put(RULE_BOARD_SIZE, seqBNonLocal, nullRec, err), "db_put seqBNonLocal null failed");
			engine.set_options("depth_limit", 2);
			check(engine.set_options("MultiPV", 1), "set MultiPV=1 for non-local NULL test failed");
			engine.search_clear();
			engine.go(RULE_BOARD_SIZE, r2Root);
			engine.wait_for_search_finished();
			check(!lastResult.empty() && lastResult.front().pv.front() == moveA &&
					  EngineTestAccess::root_move_is_blocked(engine, moveB),
				  "R12-P1-02 Case 4: non-local LABEL_NULL placeholder must be ignored, keeping moveB blocked");
			bool delNlExisted = false;
			check(engine.db_del(RULE_BOARD_SIZE, seqBNonLocal, delNlExisted, err) && delNlExisted,
				  "cleanup seqBNonLocal failed");
			check(engine.db_put(RULE_BOARD_SIZE, seqB, winB, err), "restore winB failed");

			// Interior T4H3 guard: neutralized T4H3 allows non-local DB fallback, whereas unneutralized T4H3
			// restricts replies to mandatory T4H3 defenses and must NOT bypass defense with quiet (14,14).
			{
				const auto t4IntPath = dir / "r12_t4h3_interior.db";
				Engine t4Eng(16ULL * 1024ULL * 1024ULL);
				std::vector<RootMove> t4Res;
				t4Eng.set_on_update_no_moves([](const InfoShort&) {});
				t4Eng.set_on_update_full([](const InfoFull&) {});
				t4Eng.set_on_iter([](const InfoIteration&) {});
				t4Eng.set_on_bestmove([&](const std::vector<RootMove>& rms) { t4Res = rms; });
				std::string tErr;
				check(t4Eng.load_database(t4IntPath, tErr), "load r12_t4h3_interior.db failed: " + tErr);
				check(t4Eng.set_options("DatabaseReadonly", 1), "set readonly=1 failed");
				check(t4Eng.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 failed");
				check(t4Eng.set_options("IIRReduction", 0), "set IIRReduction=0 failed");

				const std::vector<Square> P{Square(3, 7), Square(4, 7),	 Square(8, 8),	Square(5, 7),
											Square(8, 9), Square(6, 7),	 Square(8, 10), Square(7, 6),
											Square(0, 0), Square(8, 11), Square(4, 1)};
				const Square moveA_t4(3, 5), moveB_t4(7, 8), nonLocalC(14, 14);
				std::vector<Square> PA = P, N = P;
				PA.push_back(moveA_t4);
				N.push_back(moveB_t4);
				std::vector<Square> NC = N;
				NC.push_back(nonLocalC);

				Database::DBRecord losePA{Database::LABEL_LOSE, 29990, 0, "pa-lose"};
				losePA.set_depth_bound(6, BOUND_EXACT);
				check(t4Eng.db_put(RULE_BOARD_SIZE, PA, losePA, tErr), "put PA lose failed");
				check(t4Eng.db_put(RULE_BOARD_SIZE, N, neutralB, tErr), "put N neutral failed");
				for (Square sq : genRootMove(make_pos(P))) {
					if (sq == moveA_t4 || sq == moveB_t4)
						continue;
					std::vector<Square> blk = P;
					blk.push_back(sq);
					check(t4Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, tErr), "put P sibling block failed");
				}
				const auto wideN = genRootMove(make_pos(N));
				check(std::find(wideN.begin(), wideN.end(), nonLocalC) == wideN.end(),
					  "(14,14) must lie outside wide candidates of neutralized T4H3 node N");
				for (Square sq : wideN) {
					std::vector<Square> blk = N;
					blk.push_back(sq);
					check(t4Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, tErr), "put N wide block failed");
				}
				check(t4Eng.db_put(RULE_BOARD_SIZE, NC, drawNonLocal, tErr), "put NC draw failed");
				t4Eng.set_options("depth_limit", 1);
				t4Eng.search_clear();
				t4Eng.go(RULE_BOARD_SIZE, P);
				t4Eng.wait_for_search_finished();
				check(!t4Res.empty() && t4Res.front().pv.front() == moveB_t4 && t4Res.front().score == VALUE_DRAW &&
						  !EngineTestAccess::root_move_is_blocked(t4Eng, moveB_t4),
					  "R12-P1-02 T4H3 neutralized: non-local DB fallback (14,14)=d must keep moveB unblocked and draw");

				// [T13-02] Unneutralized T4H3: move counter-four stone (8,10) -> (0,1); White has a real forced win
				// after quiet (14,14), so label NuC truthfully as LABEL_LOSE (consistent with board truth) while
				// verifying all T4H3 defenses blocked keeps moveB blocked and picks moveA (never bypassing defense).
				const std::vector<Square> Pu{Square(3, 7), Square(4, 7),  Square(8, 8), Square(5, 7),
											 Square(8, 9), Square(6, 7),  Square(0, 1), Square(7, 6),
											 Square(0, 0), Square(8, 11), Square(4, 1)};
				std::vector<Square> PuA = Pu, Nu = Pu;
				PuA.push_back(moveA_t4);
				Nu.push_back(moveB_t4);
				std::vector<Square> NuC = Nu;
				NuC.push_back(nonLocalC);
				const auto t4Defs = genT4H3Defence(make_pos(Nu));
				check(!t4Defs.empty() && std::find(t4Defs.begin(), t4Defs.end(), nonLocalC) == t4Defs.end(),
					  "R12-P1-02 T4H3 unneutralized precondition failed");
				check(t4Eng.db_put(RULE_BOARD_SIZE, PuA, losePA, tErr), "put PuA lose failed");
				check(t4Eng.db_put(RULE_BOARD_SIZE, Nu, neutralB, tErr), "put Nu neutral failed");
				for (Square sq : genRootMove(make_pos(Pu))) {
					if (sq == moveA_t4 || sq == moveB_t4)
						continue;
					std::vector<Square> blk = Pu;
					blk.push_back(sq);
					check(t4Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, tErr), "put Pu sibling block failed");
				}
				for (Square sq : t4Defs) {
					std::vector<Square> blk = Nu;
					blk.push_back(sq);
					check(t4Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, tErr), "put Nu T4H3 defense block failed");
				}
				check(t4Eng.db_put(RULE_BOARD_SIZE, NuC, losePA, tErr), "put NuC lose failed");
				t4Eng.search_clear();
				t4Eng.go(RULE_BOARD_SIZE, Pu);
				t4Eng.wait_for_search_finished();
				check(!t4Res.empty() && t4Res.front().pv.front() == moveA_t4 &&
						  EngineTestAccess::root_move_is_blocked(t4Eng, moveB_t4),
					  "R12-P1-02 T4H3 unneutralized: must NOT bypass mandatory T4H3 defense with non-local (14,14)");
			}

			// [R13-P1-01 & T13-01] Dual non-local DB fallback replies across D4 orientations (0/90/180/270 deg +
			// mirror): P+B = none(0, d0, none), P+A = draw(d6, exact), P+B wide replies = x, P+B+F = draw or none(0),
			// P+B+G = LABEL_WIN(-29990, d6, exact). Must NEVER allow accumulated blocked moveCount LMP or shallow
			// trivial pruning to drop G after F; must choose drawing A' with VALUE_DRAW and keep B' unblocked in ALL
			// orientations!
			{
				const auto dualPath = dir / "r13_dual_nonlocal_d4.db";
				Engine dualEng(16ULL * 1024ULL * 1024ULL);
				std::vector<RootMove> dualRes;
				dualEng.set_on_update_no_moves([](const InfoShort&) {});
				dualEng.set_on_update_full([](const InfoFull&) {});
				dualEng.set_on_iter([](const InfoIteration&) {});
				dualEng.set_on_bestmove([&](const std::vector<RootMove>& rms) { dualRes = rms; });
				std::string dErr;
				check(dualEng.load_database(dualPath, dErr), "load r13_dual_nonlocal_d4.db failed: " + dErr);
				check(dualEng.set_options("DatabaseReadonly", 1), "set readonly=1 for R13-P1-01 failed");
				check(dualEng.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 for R13-P1-01 failed");
				check(dualEng.set_options("IIRReduction", 0), "set IIRReduction=0 for R13-P1-01 failed");
				dualEng.set_options("timeout_turn", 0);
				dualEng.set_options("depth_limit", 1);

				const std::vector<Square> baseP{Square(7, 7), Square(8, 8), Square(6, 7)};
				const Square baseB(9, 8), baseA(10, 7), baseF(0, 0), baseG(0, 1);
				std::vector<Square> pB = baseP, pA = baseP;
				pB.push_back(baseB);
				pA.push_back(baseA);
				std::vector<Square> pBF = pB, pBG = pB;
				pBF.push_back(baseF);
				pBG.push_back(baseG);

				Database::DBRecord unspecB{Database::LABEL_NONE, 0, 0, "unspec-b"};
				unspecB.set_depth_bound(0, BOUND_NONE);
				Database::DBRecord drawRec6{Database::LABEL_DRAW, 0, 0, "draw-6"};
				drawRec6.set_depth_bound(6, BOUND_EXACT);
				Database::DBRecord evalZero6{Database::LABEL_NONE, 0, 0, "eval-0-6"};
				evalZero6.set_depth_bound(6, BOUND_EXACT);
				Database::DBRecord winRecG{Database::LABEL_WIN, -29990, 0, "win-g"};
				winRecG.set_depth_bound(6, BOUND_EXACT);

				check(dualEng.db_put(RULE_BOARD_SIZE, pB, unspecB, dErr), "put pB failed");
				check(dualEng.db_put(RULE_BOARD_SIZE, pA, drawRec6, dErr), "put pA failed");
				for (Square sq : genRootMove(make_pos(baseP))) {
					if (sq == baseA || sq == baseB)
						continue;
					std::vector<Square> blk = baseP;
					blk.push_back(sq);
					check(dualEng.db_put(RULE_BOARD_SIZE, blk, blockRec, dErr), "put baseP block failed");
				}
				for (Square sq : genRootMove(make_pos(pB))) {
					std::vector<Square> blk = pB;
					blk.push_back(sq);
					check(dualEng.db_put(RULE_BOARD_SIZE, blk, blockRec, dErr), "put pB wide block failed");
				}
				check(dualEng.db_put(RULE_BOARD_SIZE, pBG, winRecG, dErr), "put pBG win failed");

				auto transformSq = [](Square s, int mirror, int turns) -> Square {
					int x = mirror ? (RULE_BOARD_SIZE - 1 - s.x()) : s.x();
					int y = s.y();
					for (int t = 0; t < turns; ++t) {
						const int nx = y;
						const int ny = RULE_BOARD_SIZE - 1 - x;
						x = nx;
						y = ny;
					}
					return Square(x, y);
				};

				for (bool normalFirst : {false, true}) {
					check(dualEng.db_put(RULE_BOARD_SIZE, pBF, normalFirst ? evalZero6 : drawRec6, dErr),
						  "put pBF first reply failed");
					for (const auto& [mirror, turns] :
						 std::array<std::pair<int, int>, 5>{{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 0}}}) {
						std::vector<Square> rotP;
						rotP.reserve(baseP.size());
						for (Square sq : baseP)
							rotP.push_back(transformSq(sq, mirror, turns));
						const Square rotA = transformSq(baseA, mirror, turns);
						const Square rotB = transformSq(baseB, mirror, turns);
						dualRes.clear();
						dualEng.search_clear();
						dualEng.go(RULE_BOARD_SIZE, rotP);
						dualEng.wait_for_search_finished();
						check(!dualRes.empty() && dualRes.front().pv.front() == rotA &&
								  dualRes.front().score == VALUE_DRAW &&
								  EngineTestAccess::has_root_move(dualEng, rotB) &&
								  !EngineTestAccess::root_move_is_blocked(dualEng, rotB),
							  "R13-P1-01 (normalFirst=" + std::to_string(normalFirst) +
								  ", mirror=" + std::to_string(mirror) + ", turns=" + std::to_string(turns) +
								  "): dual non-local replies must discover G=LABEL_WIN past F without LMP/trivial "
								  "pruning, select drawing A', and keep B' present and unblocked");
					}
				}
			}

			// [R14-P1-01 & T14-01] Cross-iteration retention of a discovered non-local DB winning refutation:
			// P = {(7,7), (8,8), (0,12)}, B = (9,8) (none/0/d0/none), A = (10,7) (draw/d6/exact),
			// P+B wide replies = x, P+B+F(0,0) = draw, P+B+G(0,1) = LABEL_WIN(-29990, d6, exact).
			// Because staticEval(P+B) = -72 (White sees +72 > 0), dropping the sound BOUND_LOWER refutation on P+B
			// after depth=1 causes depth=2 qsearch to flip back from drawing A to refuted B!
			{
				const auto r14Path = dir / "r14_partial_lower_bound.db";
				Engine r14Eng(16ULL * 1024ULL * 1024ULL);
				std::vector<RootMove> r14Res;
				std::vector<InfoFull> r14Pvs;
				r14Eng.set_on_update_no_moves([](const InfoShort&) {});
				r14Eng.set_on_update_full([&](const InfoFull& info) { r14Pvs.push_back(info); });
				r14Eng.set_on_iter([](const InfoIteration&) {});
				r14Eng.set_on_bestmove([&](const std::vector<RootMove>& rms) { r14Res = rms; });
				std::string rErr;
				check(r14Eng.load_database(r14Path, rErr), "load r14_partial_lower_bound.db failed: " + rErr);
				check(r14Eng.set_options("DatabaseReadonly", 1), "set readonly=1 for R14-P1-01 failed");
				check(r14Eng.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 for R14-P1-01 failed");
				check(r14Eng.set_options("IIRReduction", 0), "set IIRReduction=0 for R14-P1-01 failed");
				r14Eng.set_options("timeout_turn", 0);

				const std::vector<Square> baseP{Square(7, 7), Square(8, 8), Square(0, 12)};
				const Square baseB(9, 8), baseA(10, 7), baseF(0, 0), baseG(0, 1);
				std::vector<Square> pB = baseP, pA = baseP;
				pB.push_back(baseB);
				pA.push_back(baseA);
				std::vector<Square> pBF = pB, pBG = pB;
				pBF.push_back(baseF);
				pBG.push_back(baseG);

				Database::DBRecord unspecB{Database::LABEL_NONE, 0, 0, "r14-unspec-b"};
				unspecB.set_depth_bound(0, BOUND_NONE);
				Database::DBRecord drawRec6{Database::LABEL_DRAW, 0, 0, "r14-draw-6"};
				drawRec6.set_depth_bound(6, BOUND_EXACT);
				Database::DBRecord winRecG{Database::LABEL_WIN, -29990, 0, "r14-win-g"};
				winRecG.set_depth_bound(6, BOUND_EXACT);

				check(r14Eng.db_put(RULE_BOARD_SIZE, pB, unspecB, rErr), "R14-P1-01 put pB failed");
				check(r14Eng.db_put(RULE_BOARD_SIZE, pA, drawRec6, rErr), "R14-P1-01 put pA failed");
				for (Square sq : genRootMove(make_pos(baseP))) {
					if (sq == baseA || sq == baseB)
						continue;
					std::vector<Square> blk = baseP;
					blk.push_back(sq);
					check(r14Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, rErr), "R14-P1-01 put baseP block failed");
				}
				for (Square sq : genRootMove(make_pos(pB))) {
					std::vector<Square> blk = pB;
					blk.push_back(sq);
					check(r14Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, rErr), "R14-P1-01 put pB block failed");
				}
				check(r14Eng.db_put(RULE_BOARD_SIZE, pBF, drawRec6, rErr), "R14-P1-01 put pBF failed");
				check(r14Eng.db_put(RULE_BOARD_SIZE, pBG, winRecG, rErr), "R14-P1-01 put pBG failed");

				auto transformSq = [](Square s, int mirror, int turns) -> Square {
					int x = mirror ? (RULE_BOARD_SIZE - 1 - s.x()) : s.x();
					int y = s.y();
					for (int t = 0; t < turns; ++t) {
						const int nx = y;
						const int ny = RULE_BOARD_SIZE - 1 - x;
						x = nx;
						y = ny;
					}
					return Square(x, y);
				};

				for (const auto& [mirror, turns] :
					 std::array<std::pair<int, int>, 5>{{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 0}}}) {
					std::vector<Square> rotP;
					rotP.reserve(baseP.size());
					for (Square sq : baseP)
						rotP.push_back(transformSq(sq, mirror, turns));
					const Square rotA = transformSq(baseA, mirror, turns);
					const Square rotB = transformSq(baseB, mirror, turns);
					const Square rotG = transformSq(baseG, mirror, turns);
					const bool bFirst = (mirror == 0 && (turns == 0 || turns == 3));

					// Continuous deepening go depth 3: check every completed iteration PV, final bestmove,
					// root candidate presence, and TT BOUND_LOWER win proof for P+B -> rotG.
					r14Res.clear();
					r14Pvs.clear();
					r14Eng.set_options("depth_limit", 3);
					r14Eng.search_clear();
					r14Eng.go(RULE_BOARD_SIZE, rotP);
					r14Eng.wait_for_search_finished();
					check(!r14Res.empty() && r14Res.front().pv.front() == rotA && r14Res.front().score == VALUE_DRAW &&
							  EngineTestAccess::has_root_move(r14Eng, rotB) &&
							  !EngineTestAccess::root_move_is_blocked(r14Eng, rotB),
						  "R14-P1-01 (depth 3, mirror=" + std::to_string(mirror) + ", turns=" + std::to_string(turns) +
							  "): must select drawing A', keep B' present and unblocked");
					const Key pbKey = EngineTestAccess::last_root_child_key(r14Eng, rotB);
					Value ttVal = VALUE_NONE;
					Bound ttBnd = BOUND_NONE;
					Depth ttDep = DEPTH_UNSEARCHED;
					check(EngineTestAccess::probe_tt_entry(r14Eng, pbKey, ttVal, ttBnd, ttDep) &&
							  ttBnd == BOUND_LOWER && is_win(ttVal) &&
							  EngineTestAccess::verify_tt_move(r14Eng, pbKey, rotG),
						  "R14-P1-01 (mirror=" + std::to_string(mirror) + ", turns=" + std::to_string(turns) +
							  "): P+B must cache sound BOUND_LOWER winning refutation with ttMove=G'");
					bool sawD1A = false, sawD2A = false, sawD3A = false;
					for (const InfoFull& ev : r14Pvs) {
						if (ev.multiPV != 1 || ev.pv.empty())
							continue;
						if (ev.depth == 1 && ev.pv.front() == rotA && ev.score == VALUE_DRAW)
							sawD1A = true;
						if (ev.depth == 2 && ev.pv.front() == rotA && ev.score == VALUE_DRAW)
							sawD2A = true;
						if (ev.depth == 3 && ev.pv.front() == rotA && ev.score == VALUE_DRAW)
							sawD3A = true;
					}
					check((!bFirst || sawD1A) && sawD2A && sawD3A,
						  "T14-01 (mirror=" + std::to_string(mirror) + ", turns=" + std::to_string(turns) +
							  "): iterative deepening must hold A'=DRAW at depth 2 and depth 3 (and depth 1 when B' "
							  "leads) without flipping back to refuted B'");

					// Explicit standalone go depth 2 check (original R14-P1-01 repro command).
					r14Res.clear();
					r14Eng.set_options("depth_limit", 2);
					r14Eng.search_clear();
					r14Eng.go(RULE_BOARD_SIZE, rotP);
					r14Eng.wait_for_search_finished();
					check(!r14Res.empty() && r14Res.front().pv.front() == rotA && r14Res.front().score == VALUE_DRAW &&
							  EngineTestAccess::has_root_move(r14Eng, rotB) &&
							  !EngineTestAccess::root_move_is_blocked(r14Eng, rotB),
						  "R14-P1-01 standalone go depth 2 (mirror=" + std::to_string(mirror) +
							  ", turns=" + std::to_string(turns) + "): must retain A'=DRAW across depth 1 -> 2");
				}
			}

			// [R15-P1-01 & T15-01] Warm-TT transposition test (Q -> P without clearing TT):
			// Searching Q = {(7,7), (9,8), (0,12)} at depth=3 seeds C = Q+W = P+B with a deeper weaker
			// normal TT lower bound (-100 / LOWER / depth 12) from DB. Then searching P = {(7,7), (8,8), (0,12)}
			// at depth=2 WITHOUT clearing TT discovers C+G = LABEL_WIN at depth=1 and must upgrade C's TT entry
			// past TTEntry::save's depth+2 protection (to BOUND_LOWER / MAX_PLY-1 / move=G) so depth=2 qsearch
			// keeps drawing A instead of flipping back to refuted B!
			{
				const auto r15Path = dir / "r15_warm_tt_lower_bound.db";
				Engine r15Eng(16ULL * 1024ULL * 1024ULL);
				std::vector<RootMove> r15Res;
				std::vector<InfoFull> r15Pvs;
				r15Eng.set_on_update_no_moves([](const InfoShort&) {});
				r15Eng.set_on_update_full([&](const InfoFull& info) { r15Pvs.push_back(info); });
				r15Eng.set_on_iter([](const InfoIteration&) {});
				r15Eng.set_on_bestmove([&](const std::vector<RootMove>& rms) { r15Res = rms; });
				std::string r15Err;
				check(r15Eng.load_database(r15Path, r15Err), "load r15_warm_tt_lower_bound.db failed: " + r15Err);
				check(r15Eng.set_options("DatabaseReadonly", 1), "R15-P1-01 set readonly=1 failed");
				check(r15Eng.set_options("DatabaseBookMinDepth", 0), "R15-P1-01 set bookMinDepth=0 failed");
				check(r15Eng.set_options("DatabaseQueryPly", 3), "R15-P1-01 set DatabaseQueryPly=3 failed");
				check(r15Eng.set_options("IIRReduction", 0), "R15-P1-01 set IIRReduction=0 failed");
				r15Eng.set_options("timeout_turn", 0);

				const std::vector<Square> seqP{Square(7, 7), Square(8, 8), Square(0, 12)};
				const std::vector<Square> seqQ{Square(7, 7), Square(9, 8), Square(0, 12)};
				const Square sqB(9, 8), sqW(8, 8), sqA(10, 7), sqR(6, 7), sqF(0, 0), sqG(0, 1);
				std::vector<Square> seqC = seqP;
				seqC.push_back(sqB);
				std::vector<Square> seqPA = seqP;
				seqPA.push_back(sqA);
				std::vector<Square> seqQR = seqQ;
				seqQR.push_back(sqR);
				std::vector<Square> seqCF = seqC;
				seqCF.push_back(sqF);
				std::vector<Square> seqCG = seqC;
				seqCG.push_back(sqG);

				Database::DBRecord weakLowerC{Database::LABEL_NONE, -100, 0, "r15-c-lower"};
				weakLowerC.set_depth_bound(6, BOUND_LOWER);
				Database::DBRecord drawRec6{Database::LABEL_DRAW, 0, 0, "r15-draw-6"};
				drawRec6.set_depth_bound(6, BOUND_EXACT);
				Database::DBRecord winRec6{Database::LABEL_WIN, -29990, 0, "r15-win-6"};
				winRec6.set_depth_bound(6, BOUND_EXACT);

				check(r15Eng.db_put(RULE_BOARD_SIZE, seqC, weakLowerC, r15Err), "R15-P1-01 put C failed");
				check(r15Eng.db_put(RULE_BOARD_SIZE, seqPA, drawRec6, r15Err), "R15-P1-01 put P+A failed");
				check(r15Eng.db_put(RULE_BOARD_SIZE, seqQR, winRec6, r15Err), "R15-P1-01 put Q+R failed");
				for (Square sq : genRootMove(make_pos(seqP))) {
					if (sq == sqA || sq == sqB)
						continue;
					std::vector<Square> blk = seqP;
					blk.push_back(sq);
					check(r15Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, r15Err), "R15-P1-01 put P block failed");
				}
				for (Square sq : genRootMove(make_pos(seqQ))) {
					if (sq == sqR || sq == sqW)
						continue;
					std::vector<Square> blk = seqQ;
					blk.push_back(sq);
					check(r15Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, r15Err), "R15-P1-01 put Q block failed");
				}
				for (Square sq : genRootMove(make_pos(seqC))) {
					std::vector<Square> blk = seqC;
					blk.push_back(sq);
					check(r15Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, r15Err), "R15-P1-01 put C block failed");
				}
				check(r15Eng.db_put(RULE_BOARD_SIZE, seqCF, drawRec6, r15Err), "R15-P1-01 put C+F failed");
				check(r15Eng.db_put(RULE_BOARD_SIZE, seqCG, winRec6, r15Err), "R15-P1-01 put C+G failed");

				// Step 1: search Q at depth 3 (cold TT) to naturally seed C = Q+W with (-100, BOUND_LOWER, depth 12).
				r15Eng.search_clear();
				r15Eng.set_options("depth_limit", 3);
				r15Res.clear();
				r15Pvs.clear();
				r15Eng.go(RULE_BOARD_SIZE, seqQ);
				r15Eng.wait_for_search_finished();
				const Key keyCFromQ = EngineTestAccess::last_root_child_key(r15Eng, sqW);
				Value warmVal = VALUE_NONE;
				Bound warmBnd = BOUND_NONE;
				Depth warmDep = DEPTH_UNSEARCHED;
				check(EngineTestAccess::probe_tt_entry(r15Eng, keyCFromQ, warmVal, warmBnd, warmDep) &&
						  warmVal == -100 && warmBnd == BOUND_LOWER && warmDep == Database::db_ply_to_depth(6),
					  "T15-01 precondition: Q depth 3 must seed C=Q+W in TT with (-100, BOUND_LOWER, depth=12)");

				// Step 2: search P at depth 2 WITHOUT clearing TT (warm TT!) — must upgrade C's TT entry
				// past depth=12 protection and keep drawing A across both depth=1 and depth=2!
				r15Eng.set_options("depth_limit", 2);
				r15Res.clear();
				r15Pvs.clear();
				r15Eng.go(RULE_BOARD_SIZE, seqP);
				r15Eng.wait_for_search_finished();
				const Key keyCFromP = EngineTestAccess::last_root_child_key(r15Eng, sqB);
				check(keyCFromP == keyCFromQ, "T15-01 precondition: P+B and Q+W must share exact Zobrist key");
				bool sawWarmD1A = false, sawWarmD2A = false;
				for (const InfoFull& ev : r15Pvs) {
					if (ev.multiPV != 1 || ev.pv.empty())
						continue;
					if (ev.depth == 1 && ev.pv.front() == sqA && ev.score == VALUE_DRAW)
						sawWarmD1A = true;
					if (ev.depth == 2 && ev.pv.front() == sqA && ev.score == VALUE_DRAW)
						sawWarmD2A = true;
				}
				check(!r15Res.empty() && r15Res.front().pv.front() == sqA && r15Res.front().score == VALUE_DRAW &&
						  sawWarmD1A && sawWarmD2A && EngineTestAccess::has_root_move(r15Eng, sqB) &&
						  !EngineTestAccess::root_move_is_blocked(r15Eng, sqB),
					  "R15-P1-01 & T15-01: warm-TT P depth 2 after Q depth 3 must keep A=DRAW at both depth 1 and "
					  "depth 2 without flipping back to refuted B");
				Value upgVal = VALUE_NONE;
				Bound upgBnd = BOUND_NONE;
				Depth upgDep = DEPTH_UNSEARCHED;
				check(EngineTestAccess::probe_tt_entry(r15Eng, keyCFromP, upgVal, upgBnd, upgDep) &&
						  upgBnd == BOUND_LOWER && is_win(upgVal) && upgDep == Depth(MAX_PLY - 1) &&
						  EngineTestAccess::verify_tt_move(r15Eng, keyCFromP, sqG),
					  "R15-P1-01 & T15-01: C's TT entry must upgrade from (-100, LOWER, d12) to proven winning "
					  "BOUND_LOWER at depth MAX_PLY-1 with ttMove=G");

				// Step 3: continued warm-TT depth 3 on P also preserves A=DRAW.
				r15Eng.set_options("depth_limit", 3);
				r15Res.clear();
				r15Eng.go(RULE_BOARD_SIZE, seqP);
				r15Eng.wait_for_search_finished();
				check(!r15Res.empty() && r15Res.front().pv.front() == sqA && r15Res.front().score == VALUE_DRAW &&
						  EngineTestAccess::has_root_move(r15Eng, sqB) &&
						  !EngineTestAccess::root_move_is_blocked(r15Eng, sqB),
					  "T15-01: continued warm-TT P depth 3 must retain A=DRAW with B present and unblocked");

				// [R16-P1-01 & T16-01] Return-to-Q reverse-overwrite & MultiPV=2 re-entry matrix:
				// Verify normal (LABEL_NONE) DB lower bounds at depth 124, 125, 8191 (Path A: Q3 -> P2 -> Q3 -> P1)
				// AND normal depth 6 after MultiPV=2 shallow EXACT (Path B: Q3 -> P2 -> Q1(MultiPV=2) -> Q3 -> P1)
				// NEVER degrade an already-proven TT win back to -100, and final P depth 1 never selects refuted B.
				const Square sqD(0, 9), sqX(7, 6);
				std::vector<Square> seqT = seqP;
				seqT.push_back(sqD);
				std::vector<Square> seqTX = seqT;
				seqTX.push_back(sqX);
				Database::DBRecord unspecD{Database::LABEL_NONE, -200, 0, "r16-d-unspec"};
				unspecD.set_depth_bound(0, BOUND_NONE);

				struct R16Case {
					const char* name;
					int cDbPly;
					bool withMultiPvReentry;
				};
				const std::array<R16Case, 4> r16Cases{{
					{"A1(d124)", 124, false},
					{"A2(d125)", 125, false},
					{"A3(d8191)", 8191, false},
					{"B(d6+MultiPV2)", 6, true},
				}};

				for (const R16Case& tc : r16Cases) {
					const auto tcPath = dir / ("r16_case_" + std::to_string(tc.cDbPly) + ".db");
					Engine tcEng(16ULL * 1024ULL * 1024ULL);
					std::vector<RootMove> tcRes;
					tcEng.set_on_update_no_moves([](const InfoShort&) {});
					tcEng.set_on_update_full([](const InfoFull&) {});
					tcEng.set_on_iter([](const InfoIteration&) {});
					tcEng.set_on_bestmove([&](const std::vector<RootMove>& rms) { tcRes = rms; });
					std::string tcErr;
					check(tcEng.load_database(tcPath, tcErr),
						  std::string("R16-P1-01 load DB failed for ") + tc.name + ": " + tcErr);
					check(tcEng.set_options("DatabaseReadonly", 1), "R16-P1-01 set readonly=1 failed");
					check(tcEng.set_options("DatabaseBookMinDepth", 0), "R16-P1-01 set bookMinDepth=0 failed");
					check(tcEng.set_options("DatabaseQueryPly", 3), "R16-P1-01 set DatabaseQueryPly=3 failed");
					check(tcEng.set_options("IIRReduction", 0), "R16-P1-01 set IIRReduction=0 failed");
					tcEng.set_options("timeout_turn", 0);

					Database::DBRecord cRec{Database::LABEL_NONE, -100, 0, "r16-c-lower"};
					cRec.set_depth_bound(tc.cDbPly, BOUND_LOWER);
					check(tcEng.db_put(RULE_BOARD_SIZE, seqC, cRec, tcErr), "R16 put C failed");
					check(tcEng.db_put(RULE_BOARD_SIZE, seqPA, drawRec6, tcErr), "R16 put P+A failed");
					check(tcEng.db_put(RULE_BOARD_SIZE, seqQR, winRec6, tcErr), "R16 put Q+R failed");
					check(tcEng.db_put(RULE_BOARD_SIZE, seqT, unspecD, tcErr), "R16 put P+D failed");
					check(tcEng.db_put(RULE_BOARD_SIZE, seqTX, drawRec6, tcErr), "R16 put T+X failed");
					for (Square sq : genRootMove(make_pos(seqP))) {
						if (sq == sqA || sq == sqB || sq == sqD)
							continue;
						std::vector<Square> blk = seqP;
						blk.push_back(sq);
						check(tcEng.db_put(RULE_BOARD_SIZE, blk, blockRec, tcErr), "R16 put P block failed");
					}
					for (Square sq : genRootMove(make_pos(seqQ))) {
						if (sq == sqR || sq == sqW)
							continue;
						std::vector<Square> blk = seqQ;
						blk.push_back(sq);
						check(tcEng.db_put(RULE_BOARD_SIZE, blk, blockRec, tcErr), "R16 put Q block failed");
					}
					for (Square sq : genRootMove(make_pos(seqC))) {
						std::vector<Square> blk = seqC;
						blk.push_back(sq);
						check(tcEng.db_put(RULE_BOARD_SIZE, blk, blockRec, tcErr), "R16 put C block failed");
					}
					for (Square sq : genRootMove(make_pos(seqT))) {
						if (sq == sqX)
							continue;
						std::vector<Square> blk = seqT;
						blk.push_back(sq);
						check(tcEng.db_put(RULE_BOARD_SIZE, blk, blockRec, tcErr), "R16 put T block failed");
					}
					check(tcEng.db_put(RULE_BOARD_SIZE, seqCF, drawRec6, tcErr), "R16 put C+F failed");
					check(tcEng.db_put(RULE_BOARD_SIZE, seqCG, winRec6, tcErr), "R16 put C+G failed");

					// 1) Initial Q depth 3 (cold TT): seeds C with (-100, BOUND_LOWER, min(dbDepth, MAX_PLY-1)).
					tcEng.search_clear();
					check(tcEng.set_options("MultiPV", 1), "R16 set MultiPV=1 failed");
					tcEng.set_options("depth_limit", 3);
					tcRes.clear();
					tcEng.go(RULE_BOARD_SIZE, seqQ);
					tcEng.wait_for_search_finished();
					const Key tcKeyC = EngineTestAccess::last_root_child_key(tcEng, sqW);
					Value cVal = VALUE_NONE;
					Bound cBnd = BOUND_NONE;
					Depth cDep = DEPTH_UNSEARCHED;
					const Depth expectedInitDep = std::min<Depth>(Database::db_ply_to_depth(tc.cDbPly), MAX_PLY - 1);
					check(EngineTestAccess::probe_tt_entry(tcEng, tcKeyC, cVal, cBnd, cDep) && cVal == -100 &&
							  cBnd == BOUND_LOWER && cDep == expectedInitDep,
						  std::string("T16-01 ") + tc.name + " step 1: Q d3 must seed C with (-100, LOWER)");

					// 2) Warm-TT P depth 2: discovers C+G=LABEL_WIN and upgrades C to (is_win, LOWER, MAX_PLY-1, G).
					tcEng.set_options("depth_limit", 2);
					tcRes.clear();
					tcEng.go(RULE_BOARD_SIZE, seqP);
					tcEng.wait_for_search_finished();
					check(!tcRes.empty() && tcRes.front().pv.front() != sqB && tcRes.front().score == VALUE_DRAW &&
							  EngineTestAccess::probe_tt_entry(tcEng, tcKeyC, cVal, cBnd, cDep) &&
							  cBnd == BOUND_LOWER && is_win(cVal) && cDep == Depth(MAX_PLY - 1) &&
							  EngineTestAccess::verify_tt_move(tcEng, tcKeyC, sqG),
						  std::string("T16-01 ") + tc.name +
							  " step 2: P d2 must upgrade C to (win, LOWER, MAX_PLY-1, G) and avoid refuted B");

					// 2b) Path B: intermediate Q depth 1 with MultiPV=2 re-enters C at PV depth=1 -> (win, EXACT, d1,
					// G).
					if (tc.withMultiPvReentry) {
						check(tcEng.set_options("MultiPV", 2), "R16 Path B set MultiPV=2 failed");
						tcEng.set_options("depth_limit", 1);
						tcRes.clear();
						tcEng.go(RULE_BOARD_SIZE, seqQ);
						tcEng.wait_for_search_finished();
						check(EngineTestAccess::probe_tt_entry(tcEng, tcKeyC, cVal, cBnd, cDep) &&
								  cBnd == BOUND_EXACT && is_win(cVal) && cDep == 1 &&
								  EngineTestAccess::verify_tt_move(tcEng, tcKeyC, sqG),
							  "T16-01 B(d6+MultiPV2) step 2b: Q d1 MultiPV=2 must transition C to (win, EXACT, d1, G)");
						check(tcEng.set_options("MultiPV", 1), "R16 Path B restore MultiPV=1 failed");
					}

					// 3) Return to Q depth 3 (warm TT): normal DB lower bound on C MUST NOT overwrite proven TT win!
					tcEng.set_options("depth_limit", 3);
					tcRes.clear();
					tcEng.go(RULE_BOARD_SIZE, seqQ);
					tcEng.wait_for_search_finished();
					const Bound expectedAfterQ3Bnd = tc.withMultiPvReentry ? BOUND_EXACT : BOUND_LOWER;
					const Depth expectedAfterQ3Dep = tc.withMultiPvReentry ? Depth(1) : Depth(MAX_PLY - 1);
					check(EngineTestAccess::probe_tt_entry(tcEng, tcKeyC, cVal, cBnd, cDep) &&
							  cBnd == expectedAfterQ3Bnd && is_win(cVal) && cDep == expectedAfterQ3Dep &&
							  EngineTestAccess::verify_tt_move(tcEng, tcKeyC, sqG),
						  std::string("R16-P1-01 ") + tc.name +
							  " step 3: returning to Q d3 must NOT let normal DB record overwrite proven TT win on C");

					// 4) Final warm-TT P depth 1: D returns 0 first, B hits proven TT win in qsearch -> NEVER picks B!
					tcEng.set_options("depth_limit", 1);
					tcRes.clear();
					tcEng.go(RULE_BOARD_SIZE, seqP);
					tcEng.wait_for_search_finished();
					check(!tcRes.empty() && (tcRes.front().pv.front() == sqD || tcRes.front().pv.front() == sqA) &&
							  tcRes.front().pv.front() != sqB && tcRes.front().score == VALUE_DRAW &&
							  EngineTestAccess::has_root_move(tcEng, sqB) &&
							  !EngineTestAccess::root_move_is_blocked(tcEng, sqB),
						  std::string("R16-P1-01 ") + tc.name +
							  " step 4: final warm-TT P d1 must keep DRAW (D/A) and never promote refuted B (+72)");
				}
			}

			// [T14-02] Independent discrimination tests for BOTH `!dbExtraChecked` pruning guards
			// (line 1790 pre-picker LMP & line 1901 shallow trivial pruning) plus negative control proving a
			// block-induced child win (`bestChildBlockSkipped == true`) must NOT write a partial TT bound.
			{
				const auto t14GuardPath = dir / "t14_fallback_guards.db";
				Engine gEng(16ULL * 1024ULL * 1024ULL);
				gEng.set_on_update_no_moves([](const InfoShort&) {});
				gEng.set_on_update_full([](const InfoFull&) {});
				gEng.set_on_iter([](const InfoIteration&) {});
				gEng.set_on_bestmove([](const std::vector<RootMove>&) {});
				std::string gErr;
				check(gEng.load_database(t14GuardPath, gErr), "load t14_fallback_guards.db failed: " + gErr);
				check(gEng.set_options("DatabaseReadonly", 1), "T14-02 set readonly=1 failed");
				check(gEng.set_options("DatabaseBookMinDepth", 0), "T14-02 set bookMinDepth=0 failed");
				check(gEng.set_options("IIRReduction", 0), "T14-02 set IIRReduction=0 failed");
				check(gEng.set_options("RazorMaxDepth", 0), "T14-02 set RazorMaxDepth=0 failed");
				check(gEng.set_options("FutilityMaxDepth", 0), "T14-02 set FutilityMaxDepth=0 failed");

				const std::vector<Square> cornerSeq{Square(0, 0)};
				const Position cornerPos = make_pos(cornerSeq);
				const auto cornerWide = genRootMove(cornerPos);
				check(cornerWide.size() == 18, "T14-02 precondition: corner (0,0) must have exactly 18 wide replies");
				for (Square sq : cornerWide) {
					check(gEng.db_put(RULE_BOARD_SIZE, {Square(0, 0), sq}, blockRec, gErr),
						  "T14-02 put corner wide block failed");
				}
				// Two non-determined LABEL_NONE DB records (3 non-local fallback moves under diagonal D4 symmetry of
				// corner (0,0), since recG maps identically to both (13,14) and (14,13)):
				//   F = (14,14): rec(none, -300, d0, none) -> ranked 1st (ourEst=+300), actual search score ~0 (<200).
				//   G = (14,13)/(13,14): rec(none, -250, d50, exact) -> ranked after F (ourEst=+250), DB value = +250.
				Database::DBRecord recF{Database::LABEL_NONE, -300, 0, "t14-first-worse"};
				recF.set_depth_bound(0, BOUND_NONE);
				Database::DBRecord recG{Database::LABEL_NONE, -250, 0, "t14-second-better"};
				recG.set_depth_bound(50, BOUND_EXACT);
				check(gEng.db_put(RULE_BOARD_SIZE, {Square(0, 0), Square(14, 14)}, recF, gErr), "T14-02 put F failed");

				// Baseline with only F present: confirm F is non-losing and strictly below +200.
				{
					Position pOnlyF = cornerPos;
					bool skF = false;
					const Value vOnlyF = EngineTestAccess::run_node_probe(gEng, PV, pOnlyF, /*depth=*/3,
																		  -VALUE_INFINITE, VALUE_INFINITE, false, skF);
					check(skF && !is_loss(vOnlyF) && vOnlyF < 200,
						  "T14-02 precondition: first-ranked non-local reply F must be non-losing and < +200");
				}
				check(gEng.db_put(RULE_BOARD_SIZE, {Square(0, 0), Square(14, 13)}, recG, gErr), "T14-02 put G failed");

				// Sub-probe A: isolate pre-picker LMP `!dbExtraChecked` (TrivialPruneDepth=0 disables trivial pruning;
				// depth=3 with default LMP has lmpLimit ~2.15 < moveCount+1 = 20).
				check(gEng.set_options("TrivialPruneDepth", 0), "T14-02A set TrivialPruneDepth=0 failed");
				check(gEng.set_options("LMPDepthCoeff", 11), "T14-02A set LMPDepthCoeff=11 failed");
				check(gEng.set_options("LMPBase", 1), "T14-02A set LMPBase=1 failed");
				{
					Position pNonPv = cornerPos;
					bool skA1 = false;
					const Value vA1 =
						EngineTestAccess::run_nonpv_probe(gEng, pNonPv, /*depth=*/3, 200, 201, true, skA1);
					Position pPv = cornerPos;
					bool skA2 = false;
					const Value vA2 = EngineTestAccess::run_node_probe(gEng, PV, pPv, /*depth=*/3, -VALUE_INFINITE,
																	   VALUE_INFINITE, false, skA2);
					check(skA1 && vA1 == 250 && skA2 && vA2 == 250,
						  "T14-02A (LMP guard isolated): second non-local LABEL_NONE reply G (+250) must NOT be "
						  "LMP-broken after F in NonPV or PV (skA1=" +
							  std::to_string(skA1) + ", vA1=" + std::to_string(vA1) + ", skA2=" + std::to_string(skA2) +
							  ", vA2=" + std::to_string(vA2) + ")");
				}

				// Sub-probe B: isolate shallow trivial-pruning `!dbExtraChecked` (LMPDepthCoeff=60, LMPBase=20 at
				// depth=4 gives lmpLimit >= 22.0 > moveCount+1 = 20 so LMP cannot fire; TrivialPruneDepth=4 would
				// prune trivial move G=(14,13) without `!dbExtraChecked`).
				check(gEng.set_options("LMPDepthCoeff", 60), "T14-02B set LMPDepthCoeff=60 failed");
				check(gEng.set_options("LMPBase", 20), "T14-02B set LMPBase=20 failed");
				check(gEng.set_options("TrivialPruneDepth", 4), "T14-02B set TrivialPruneDepth=4 failed");
				{
					Position pNonPv = cornerPos;
					bool skB1 = false;
					const Value vB1 =
						EngineTestAccess::run_nonpv_probe(gEng, pNonPv, /*depth=*/4, 200, 201, true, skB1);
					Position pPv = cornerPos;
					bool skB2 = false;
					const Value vB2 = EngineTestAccess::run_node_probe(gEng, PV, pPv, /*depth=*/4, -VALUE_INFINITE,
																	   VALUE_INFINITE, false, skB2);
					check(skB1 && vB1 == 250 && skB2 && vB2 == 250,
						  "T14-02B (trivial-pruning guard isolated): second non-local LABEL_NONE reply G (+250) must "
						  "NOT be shallow trivial-pruned after F in NonPV or PV (skB1=" +
							  std::to_string(skB1) + ", vB1=" + std::to_string(vB1) + ", skB2=" + std::to_string(skB2) +
							  ", vB2=" + std::to_string(vB2) + ")");
				}

				// Negative control for soundPartialLowerBound: if the winning child G itself relied on blocked
				// opponent defenses (`bestChildBlockSkipped == true`), parent must NOT cache any TT entry!
				const auto t14NegPath = dir / "t14_child_blocked_neg.db";
				Engine negEng(16ULL * 1024ULL * 1024ULL);
				negEng.set_on_update_no_moves([](const InfoShort&) {});
				negEng.set_on_update_full([](const InfoFull&) {});
				negEng.set_on_iter([](const InfoIteration&) {});
				negEng.set_on_bestmove([](const std::vector<RootMove>&) {});
				check(negEng.load_database(t14NegPath, gErr), "load t14_child_blocked_neg.db failed: " + gErr);
				check(negEng.set_options("DatabaseReadonly", 1), "T14-neg set readonly=1 failed");
				check(negEng.set_options("DatabaseBookMinDepth", 0), "T14-neg set bookMinDepth=0 failed");
				check(negEng.set_options("IIRReduction", 0), "T14-neg set IIRReduction=0 failed");
				for (Square sq : cornerWide) {
					check(negEng.db_put(RULE_BOARD_SIZE, {Square(0, 0), sq}, blockRec, gErr),
						  "T14-neg put corner wide block failed");
				}
				Database::DBRecord unspecG{Database::LABEL_NONE, 0, 0, "neg-g"};
				unspecG.set_depth_bound(0, BOUND_NONE);
				check(negEng.db_put(RULE_BOARD_SIZE, {Square(0, 0), Square(14, 13)}, unspecG, gErr),
					  "T14-neg put G failed");
				const std::vector<Square> cgSeq{Square(0, 0), Square(14, 13)};
				const Square onlyChildReply(14, 12);
				Database::DBRecord loseChildRec{Database::LABEL_LOSE, 29990, 0, "neg-child-lose"};
				loseChildRec.set_depth_bound(6, BOUND_EXACT);
				for (Square sq : genRootMove(make_pos(cgSeq))) {
					std::vector<Square> s = cgSeq;
					s.push_back(sq);
					if (sq == onlyChildReply)
						check(negEng.db_put(RULE_BOARD_SIZE, s, loseChildRec, gErr), "T14-neg put child lose failed");
					else
						check(negEng.db_put(RULE_BOARD_SIZE, s, blockRec, gErr), "T14-neg put child block failed");
				}
				Position pNeg = cornerPos;
				bool skNeg = false;
				const Value vNeg =
					EngineTestAccess::run_nonpv_probe(negEng, pNeg, /*depth=*/3, 0, 1, /*cutNode=*/true, skNeg);
				Value negTtVal = VALUE_NONE;
				Bound negTtBnd = BOUND_NONE;
				Depth negTtDep = DEPTH_UNSEARCHED;
				const bool hasNegTt =
					EngineTestAccess::probe_tt_entry(negEng, cornerPos.key(), negTtVal, negTtBnd, negTtDep);
				check(skNeg && is_win(vNeg) && (!hasNegTt || !is_valid(negTtVal)),
					  "R14-P1-01 negative control: block-induced child win (bestChildBlockSkipped==true) must NEVER "
					  "cache a partial BOUND_LOWER win in TT");
			}
		}

		// [R12-P3-01 & T12-05] Dedicated ParentQueryContext storage API + Engine::db_query_children() tests:
		// Full-field equality (label, value, depth, bound, text), RECORD_MASK_LABEL vs RECORD_MASK_ALL,
		// multiple children on the same context, asymmetric parent + D4-symmetric child, cross-rule isolation,
		// and invalid parent fail-closed behavior.
		{
			const auto ctxPath = dir / "parent_ctx_test.db";
			Database::YXDBStorage ctxDb;
			std::string ctxErr;
			check(ctxDb.open(ctxPath, true, 0, false, ctxErr), "open parent_ctx_test.db failed: " + ctxErr);
			const Position pAsym = make_pos({Square(7, 7), Square(8, 7), Square(6, 8)});
			Database::DBRecord rec1{Database::LABEL_NONE, 42, 0, "child-1"};
			rec1.set_depth_bound(8, BOUND_EXACT);
			Database::DBRecord rec2{Database::LABEL_DRAW, 0, 0, "child-2"};
			rec2.set_depth_bound(12, BOUND_LOWER);
			ctxDb.set(Database::construct_key(make_pos({Square(7, 7), Square(8, 7), Square(6, 8), Square(9, 6)})),
					  rec1);
			ctxDb.set(Database::construct_key(make_pos({Square(7, 7), Square(8, 7), Square(6, 8), Square(5, 5)})),
					  rec2);
			// Cross-rule record with identical coordinates under Standard rule.
			Database::DBRecord stdRec{Database::LABEL_WIN, -29990, 0, "std-only"};
			stdRec.set_depth_bound(14, BOUND_UPPER);
			ctxDb.set(Database::construct_key(make_pos({Square(7, 7), Square(8, 7), Square(6, 8), Square(9, 6)}),
											  Database::Rule::STANDARD),
					  stdRec);
			// Symmetric parent with D4-equivalent child check.
			const Position pSym = make_pos({Square(7, 7)});
			Database::DBRecord symRec{Database::LABEL_LOSE, 29970, 0, "sym-diag"};
			symRec.set_depth_bound(10, BOUND_EXACT);
			ctxDb.set(Database::construct_key(make_pos({Square(7, 7), Square(8, 8)})), symRec);

			const auto asymCtx = ctxDb.make_parent_context(Database::construct_raw_key(pAsym));
			check(asymCtx.is_valid(), "asymmetric parent key must produce valid ParentQueryContext");
			Database::DBRecord rCtx1{}, rDir1{}, rCtx2{}, rMaskLbl{};
			check(ctxDb.get_child(asymCtx, Square(9, 6), rCtx1, Database::RECORD_MASK_ALL) &&
					  ctxDb.get_child(Database::construct_raw_key(pAsym), Square(9, 6), rDir1,
									  Database::RECORD_MASK_ALL) &&
					  rCtx1.label == rec1.label && rCtx1.value == rec1.value && rCtx1.depth() == rec1.depth() &&
					  rCtx1.bound() == rec1.bound() && rCtx1.text == rec1.text && rCtx1.label == rDir1.label &&
					  rCtx1.value == rDir1.value && rCtx1.depthbound == rDir1.depthbound && rCtx1.text == rDir1.text,
				  "T12-05: ParentQueryContext RECORD_MASK_ALL must match all fields of direct get_child");
			check(ctxDb.get_child(asymCtx, Square(5, 5), rCtx2, Database::RECORD_MASK_ALL) &&
					  rCtx2.label == rec2.label && rCtx2.value == rec2.value && rCtx2.depth() == rec2.depth() &&
					  rCtx2.bound() == rec2.bound() && rCtx2.text == rec2.text,
				  "T12-05: same ParentQueryContext must accurately query multiple distinct children");
			rMaskLbl.value = 777;
			rMaskLbl.depthbound = 0x55;
			rMaskLbl.text = "keep";
			check(ctxDb.get_child(asymCtx, Square(5, 5), rMaskLbl, Database::RECORD_MASK_LABEL) &&
					  rMaskLbl.label == rec2.label && rMaskLbl.value == 777 && rMaskLbl.depthbound == 0x55 &&
					  rMaskLbl.text == "keep",
				  "T12-05 & T13-06: RECORD_MASK_LABEL must update only label and preserve value, depthbound, and text");
			check(!ctxDb.get_child(asymCtx, Square(7, 8), rCtx1),
				  "T12-05: ParentQueryContext must return false on missing child");

			const auto stdCtx = ctxDb.make_parent_context(Database::construct_raw_key(pAsym, Database::Rule::STANDARD));
			Database::DBRecord rStd{};
			check(stdCtx.is_valid() && ctxDb.get_child(stdCtx, Square(9, 6), rStd, Database::RECORD_MASK_ALL) &&
					  rStd.label == stdRec.label && rStd.value == stdRec.value && rStd.depth() == stdRec.depth() &&
					  rStd.bound() == stdRec.bound() && rStd.text == stdRec.text,
				  "T12-05: cross-rule ParentQueryContext must isolate Standard record from Freestyle");

			const auto symCtx = ctxDb.make_parent_context(Database::construct_raw_key(pSym));
			Database::DBRecord rSym66{};
			check(symCtx.is_valid() && ctxDb.get_child(symCtx, Square(6, 6), rSym66, Database::RECORD_MASK_ALL) &&
					  rSym66.label == symRec.label && rSym66.value == symRec.value && rSym66.text == symRec.text,
				  "T12-05: ParentQueryContext must resolve D4-equivalent child (6,6) from stored (8,8)");

			Database::DBKey badParent{};
			badParent.boardWidth = 0;
			badParent.boardHeight = 0;
			const auto invalidCtx = ctxDb.make_parent_context(badParent);
			check(!invalidCtx.is_valid() && !ctxDb.get_child(invalidCtx, Square(8, 8), rCtx1),
				  "T12-05: invalid parent key must produce invalid ParentQueryContext and fail closed");
			check(ctxDb.flush(ctxErr), "flush parent_ctx_test.db failed: " + ctxErr);

			// Verify Engine::db_query_children() using ParentQueryContext returns both stored Freestyle children.
			Engine chEng(8ULL * 1024ULL * 1024ULL);
			check(chEng.load_database(ctxPath, ctxErr), "load parent_ctx_test.db in Engine failed: " + ctxErr);
			const auto kids = chEng.db_query_children(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 7), Square(6, 8)});
			check(kids.size() == 2, "R12-P3-01: Engine::db_query_children must find both Freestyle children");
		}
		engine.clear_tune_param_overrides();

		// [T05 & Sec 7.1] Non-false-positive iterSingularRoot checks (single-PV):
		//   (a) Negative control at depth_limit=1: on iteration 1 BOTH moveA (LABEL_DRAW, nonMatedCount==1) and
		//       moveB (recursively blocked, dbBlocked becomes true during this iteration!) are entered in the root
		//       loop so moveCount == 2 == rootMoves.size() and nonMatedCount == 1; ONLY `unblockedMoveCount > 1`
		//       keeps iterSingularRoot == false!
		//   (b) Positive control at depth_limit=1 and depth_limit=3: unblock moveB's children and set moveB=LABEL_LOSE
		//       (unblockedMoveCount == 2, nonMatedCount == 1) -> iterSingularRoot MUST become true!
		Database::DBRecord drawA{Database::LABEL_DRAW, 0, 0, "draw-a"};
		drawA.set_depth_bound(6, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, seqA, drawA, err), "db_put drawA failed");
		check(engine.set_options("MultiPV", 1), "set MultiPV=1 for singular test failed");
		check(engine.set_options("IIRReduction", 0), "set IIRReduction=0 for singular test failed");
		for (int d : {1, 3}) {
			engine.set_options("depth_limit", d);
			engine.search_clear();
			engine.go(RULE_BOARD_SIZE, r2Root);
			engine.wait_for_search_finished();
			check(EngineTestAccess::root_move_count(engine) == 2 &&
					  EngineTestAccess::root_move_is_blocked(engine, moveB) && !lastResult.empty() &&
					  lastResult.front().pv.front() == moveA && !is_loss(lastResult.front().score),
				  "iterSingularRoot negative control preconditions failed at depth=" + std::to_string(d));
			check(!EngineTestAccess::iter_singular_root(engine),
				  "iterSingularRoot must stay false at depth=" + std::to_string(d) +
					  " when nonMatedCount==1 only because the other move was blocked");
		}

		bool existed = false;
		for (Square reply : genRootMove(make_pos(seqB))) {
			std::vector<Square> seqBChild = seqB;
			seqBChild.push_back(reply);
			engine.db_del(RULE_BOARD_SIZE, seqBChild, existed, err);
		}
		check(engine.db_put(RULE_BOARD_SIZE, seqB, loseA, err), "db_put loseB failed");
		for (int d : {1, 3}) {
			engine.set_options("depth_limit", d);
			engine.search_clear();
			engine.go(RULE_BOARD_SIZE, r2Root);
			engine.wait_for_search_finished();
			check(EngineTestAccess::iter_singular_root(engine),
				  "iterSingularRoot must become true at depth=" + std::to_string(d) +
					  " when >=2 unblocked moves exist and exactly 1 is non-mated");
		}
		engine.clear_tune_param_overrides();
		// Restore moveA=LABEL_LOSE and moveB child blocks for partial-block auto-write tests below.
		check(engine.db_put(RULE_BOARD_SIZE, seqA, loseA, err), "restore loseA failed");
		for (Square reply : genRootMove(make_pos(seqB))) {
			std::vector<Square> seqBChild = seqB;
			seqBChild.push_back(reply);
			check(engine.db_put(RULE_BOARD_SIZE, seqBChild, blockRec, err), "restore moveB child block failed");
		}

		// [R2-P1-03 & T05] Separate partial-block auto-write tests without mutual masking:
		//   (a) initial NO record on r2Root, (b) initial LABEL_NONE on r2Root, (c) initial LABEL_DRAW on r2Root
		//   (with save/close/reload BEFORE deletion), plus forced-visit ancestor propagation from r2Parent.
		check(engine.set_database_readonly(false, err), "set readonly=false failed");
		check(engine.set_options("DatabaseWritePly", 3), "set writePly=3 failed");
		check(engine.set_options("DatabaseWriteMinDepth", 4), "set writeMinDepth=4 failed");
		engine.set_options("depth_limit", 6);

		// (a) Initial NO record on r2Root -> must NOT write any record!
		engine.db_del(RULE_BOARD_SIZE, r2Root, existed, err);
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, r2Root);
		engine.wait_for_search_finished();
		Database::DBRecord afterPartial;
		check(!engine.db_query(RULE_BOARD_SIZE, r2Root, afterPartial) ||
				  (!Database::is_determined_label(afterPartial.label) && afterPartial.is_null()),
			  "partial LABEL_BLOCKMOVE search must not write evaluation or determined win/loss on empty root");

		// (b) Initial LABEL_NONE (+50, depth 2) on r2Root -> must stay LABEL_NONE (+50), never become LABEL_WIN!
		Database::DBRecord existingNone{Database::LABEL_NONE, 50, 0, "known-none"};
		existingNone.set_depth_bound(2, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, r2Root, existingNone, err), "db_put existingNone failed");
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, r2Root);
		engine.wait_for_search_finished();
		check(engine.db_query(RULE_BOARD_SIZE, r2Root, afterPartial) &&
				  Database::normalize_label(afterPartial.label) == Database::LABEL_NONE && afterPartial.value == 50,
			  "partial LABEL_BLOCKMOVE search must not overwrite existing LABEL_NONE on root");

		// (c) Initial LABEL_DRAW on r2Root -> must stay LABEL_DRAW even after save/close/reload!
		Database::DBRecord existingDraw{Database::LABEL_DRAW, 0, 0, "known-draw"};
		existingDraw.set_depth_bound(12, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, r2Root, existingDraw, err), "db_put existingDraw failed");
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, r2Root);
		engine.wait_for_search_finished();
		check(engine.save_database(err), "save r2_search.db after partial-block DRAW test failed");
		check(engine.close_database(err), "close r2_search.db after partial-block DRAW test failed");
		check(engine.load_database(r2Path, err), "reload r2_search.db after partial-block DRAW test failed");
		check(engine.db_query(RULE_BOARD_SIZE, r2Root, afterPartial) &&
				  Database::normalize_label(afterPartial.label) == Database::LABEL_DRAW,
			  "partial LABEL_BLOCKMOVE search must never overwrite existing LABEL_DRAW on root across reload");

		// (d) Pure interior partial-block propagation from r2Parent -> r2Root (with ZERO root blocks on r2Parent!):
		//     Mark every non-D4-equivalent sibling of r2Root under r2Parent as LABEL_LOSE so r2Parent has
		//     rootFilteredByDb == false, searches r2Root (6,7)/(7,6) first as its only unknown child, observes
		//     a block-induced win from r2Root's partial-block subtree (proving r2Root was genuinely visited!),
		//     and yet persists NO determined win/loss on either r2Parent or r2Root across save/close/reload.
		check(engine.db_del(RULE_BOARD_SIZE, r2Root, existed, err) && existed, "db_del existingDraw failed");
		const Database::DBKey r2RootKey = Database::construct_key(make_pos(r2Root));
		for (Square sq : genRootMove(make_pos(r2Parent))) {
			std::vector<Square> pSib = r2Parent;
			pSib.push_back(sq);
			if (Database::construct_key(make_pos(pSib)) == r2RootKey)
				continue;
			check(engine.db_put(RULE_BOARD_SIZE, pSib, loseA, err), "db_put r2Parent sibling lose failed");
		}
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, r2Parent);
		engine.wait_for_search_finished();
		check(!lastResult.empty() &&
				  (lastResult.front().pv.front() == Square(6, 7) || lastResult.front().pv.front() == Square(7, 6)) &&
				  is_win(lastResult.front().score),
			  "r2Parent search must genuinely visit r2Root and observe its block-induced winning score");
		check(engine.save_database(err), "save r2_search.db after interior propagation test failed");
		check(engine.close_database(err), "close r2_search.db after interior propagation test failed");
		check(engine.load_database(r2Path, err), "reload r2_search.db after interior propagation test failed");
		Database::DBRecord parentAfterPartial;
		check(!engine.db_query(RULE_BOARD_SIZE, r2Parent, parentAfterPartial) ||
				  !Database::is_determined_label(parentAfterPartial.label),
			  "ancestor of partial-block subtree must never auto-record a fake determined win/loss");
		Database::DBRecord childAfterPartial;
		check(!engine.db_query(RULE_BOARD_SIZE, r2Root, childAfterPartial) ||
				  !Database::is_determined_label(childAfterPartial.label),
			  "interior partial-block node must never auto-record a fake determined win/loss");

		// [R4-P2-01, R6-P1-02 & Sec 7.2] Deterministic Step-14 singular-verification blocked-sentinel regressions:
		// Seed TT on sC with (move=sKeep, value=200, depth=8, BOUND_LOWER) and probe NonPV search at
		// depth=10, alpha=49, beta=50 (singularBeta = 200 - 15 = 185 >= beta = 50):
		//   (a) All non-excluded children of sC are LABEL_BLOCKMOVE and sKeep has LABEL_LOSE (+29990, parent loses):
		//       singular search returns -VALUE_BLOCKED (+32002), which MUST NOT multi-cut to +185; search must set
		//       db_block_skipped and return sKeep's proven loss!
		//   (b) [R6-P1-02] Same all-blocked DB, PLUS pre-warmed TT on blocked child sC + sAlt (-500, depth=8, EXACT):
		//       NonPV TT cutoff MUST NOT bypass LABEL_BLOCKMOVE to return +500 / multi-cut to +185!
		//   (c) Positive control: unblock sAlt with LABEL_WIN (-29990, parent wins) -> singular search finds the
		//       winning alternative and MUST trigger genuine multi-cut returning +185!
		{
			const auto singPath = dir / "r4_singular_block.db";
			check(engine.save_database(err), "save r2_search.db before singular test failed");
			check(engine.set_database_readonly(true, err), "set readonly=true for singular test failed");
			check(engine.load_database(singPath, err), "load r4_singular_block.db failed");
			const std::vector<Square> sC{Square(7, 7), Square(8, 8), Square(6, 7)};
			const Square sKeep(7, 6);
			const Square sAlt(6, 6);
			for (Square sq : genRootMove(make_pos(sC))) {
				if (sq == sKeep)
					continue;
				std::vector<Square> sBlk = sC;
				sBlk.push_back(sq);
				check(engine.db_put(RULE_BOARD_SIZE, sBlk, blockRec, err), "db_put singular block failed");
			}
			std::vector<Square> sKeepSeq = sC;
			sKeepSeq.push_back(sKeep);
			Database::DBRecord sKeepLoseParent{Database::LABEL_LOSE, 29990, 0, "keep-lose-parent"};
			sKeepLoseParent.set_depth_bound(12, BOUND_EXACT);
			check(engine.db_put(RULE_BOARD_SIZE, sKeepSeq, sKeepLoseParent, err), "db_put sKeepLoseParent failed");
			Position posC = make_pos(sC);
			bool dbBlockSkipped = false;
			const Value negVal =
				EngineTestAccess::run_singular_probe(engine, posC, /*depth=*/10, /*alpha=*/49, /*beta=*/50, sKeep,
													 /*ttValue=*/200, /*ttDepth=*/8, BOUND_LOWER, dbBlockSkipped);
			check(negVal != 185 && is_loss(negVal) && dbBlockSkipped,
				  "all-blocked singular search must set db_block_skipped and return sKeep's proven loss, "
				  "never multi-cut to singularBeta=185 (got " +
					  std::to_string(negVal) + ")");

			// [R6-P1-02] Pre-warm TT on blocked child sC + sAlt with EXACT -500 @ depth 8 (would negate to +500
			// and trigger bogus 185 multi-cut if NonPV TT cutoff ran before LABEL_BLOCKMOVE check!).
			std::vector<Square> sAltSeq = sC;
			sAltSeq.push_back(sAlt);
			Position posAlt = make_pos(sAltSeq);
			bool ttBypassBlockSkipped = false;
			const Value ttBypassVal = EngineTestAccess::run_singular_probe(
				engine, posC, /*depth=*/10, /*alpha=*/49, /*beta=*/50, sKeep, /*ttValue=*/200, /*ttDepth=*/8,
				BOUND_LOWER, ttBypassBlockSkipped, &posAlt, /*extraTtValue=*/-500, /*extraTtDepth=*/8, BOUND_EXACT);
			check(ttBypassVal != 185 && is_loss(ttBypassVal) && ttBypassBlockSkipped,
				  "R6-P1-02: pre-warmed NonPV TT on LABEL_BLOCKMOVE child sAlt must not bypass block and trigger "
				  "bogus multi-cut 185 (got " +
					  std::to_string(ttBypassVal) + ")");

			// Positive control: unblocking sAlt as a winning move (LABEL_WIN -29990 for parent) must multi-cut!
			Database::DBRecord sAltWinParent{Database::LABEL_WIN, -29990, 0, "alt-win-parent"};
			sAltWinParent.set_depth_bound(12, BOUND_EXACT);
			check(engine.db_put(RULE_BOARD_SIZE, sAltSeq, sAltWinParent, err), "db_put sAltWinParent failed");
			bool posBlockSkipped = false;
			const Value posVal =
				EngineTestAccess::run_singular_probe(engine, posC, /*depth=*/10, /*alpha=*/49, /*beta=*/50, sKeep,
													 /*ttValue=*/200, /*ttDepth=*/8, BOUND_LOWER, posBlockSkipped);
			check(posVal == 185,
				  "singular positive control with unblocked winning sibling must multi-cut to singularBeta=185 (got " +
					  std::to_string(posVal) + ")");
			check(engine.close_database(err), "close r4_singular_block.db failed");
			check(engine.load_database(r2Path, err), "reload r2_search.db after singular test failed");
		}

		// [R6-P1-03 & R7-P1-02 & Sec 7.1] Empty board with center (7,7) blocked by LABEL_BLOCKMOVE must
		// genuinely search non-center DB fallback candidates (nodes > 0, onIter visited, real scores,
		// recursive-block demotion, and MultiPV=2 distinct moves) without false-positive dbWinMove masking.
		{
			const auto emptyForcePath = dir / "r6_empty_force.db";
			Engine efEngine(16ULL * 1024ULL * 1024ULL);
			std::vector<RootMove> efResult;
			std::vector<InfoFull> efPvs;
			std::vector<Square> efVisited;
			efEngine.set_on_update_no_moves([](const InfoShort&) {});
			efEngine.set_on_update_full([&](const InfoFull& info) { efPvs.push_back(info); });
			efEngine.set_on_iter([&](const InfoIteration& it) { efVisited.push_back(it.currmove); });
			efEngine.set_on_bestmove([&](const std::vector<RootMove>& rms) { efResult = rms; });
			std::string efErr;
			check(efEngine.load_database(emptyForcePath, efErr), "load r6_empty_force.db failed: " + efErr);
			check(efEngine.set_options("DatabaseReadonly", 1), "set readonly=1 failed");
			check(efEngine.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 failed");
			check(efEngine.set_options("swap1", 0), "set swap1=0 failed");
			efEngine.set_options("depth_limit", 1);

			Database::DBRecord forceCorner{Database::LABEL_FORCEMOVE, -500, 0, "force-0-0"};
			forceCorner.set_depth_bound(6, BOUND_EXACT);

			// (a) Only (0,0) = LABEL_FORCEMOVE -> plays (0,0).
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, forceCorner, efErr), "put force (0,0) failed");
			efEngine.search_clear();
			efEngine.go(RULE_BOARD_SIZE, {});
			efEngine.wait_for_search_finished();
			check(!efResult.empty() && efResult.front().pv.front() == Square(0, 0) && efResult.front().score == 500,
				  "empty board with only (0,0) LABEL_FORCEMOVE must play (0,0) with +500");

			// (b) Both (7,7) = LABEL_BLOCKMOVE AND (0,0) = LABEL_FORCEMOVE -> MUST still play (0,0), never none!
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, blockRec, efErr), "put block (7,7) failed");
			efEngine.search_clear();
			efEngine.go(RULE_BOARD_SIZE, {});
			efEngine.wait_for_search_finished();
			check(!efResult.empty() && efResult.front().pv.front() == Square(0, 0) && efResult.front().score == 500,
				  "R6-P1-03: empty board with (7,7)=x and (0,0)=! must play (0,0), never bestmove none");

			// (c) [R7-P1-02 Min Counterexample 1] (7,7)=x + (0,0)=LABEL_LOSE (+29973, d6, exact):
			//     Must actually enter search (nodes > 0, onIter visits (0,0)) and return a real losing score!
			Database::DBRecord loseCorner{Database::LABEL_LOSE, 29973, 0, "lose-0-0"};
			loseCorner.set_depth_bound(6, BOUND_EXACT);
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, loseCorner, efErr), "put lose (0,0) failed");
			efPvs.clear();
			efVisited.clear();
			efEngine.search_clear();
			efEngine.go(RULE_BOARD_SIZE, {});
			efEngine.wait_for_search_finished();
			check(efEngine.nodes_searched() > 0,
				  "R7-P1-02: empty-board DB fallback (0,0)=l must search > 0 nodes (no zero-node fallback)");
			check(std::find(efVisited.begin(), efVisited.end(), Square(0, 0)) != efVisited.end(),
				  "R7-P1-02: empty-board DB fallback (0,0)=l must actually visit (0,0) in onIter");
			check(!efResult.empty() && is_loss(efResult.front().score) && !efPvs.empty() && is_loss(efPvs.back().score),
				  "R7-P1-02: empty-board (0,0)=l must return real losing score instead of unscored 0");

			// (d) [R7-P1-02 MultiPV=2] (7,7)=x + (0,0)=LABEL_NONE(-200) + (1,1)=LABEL_NONE(-100):
			//     MultiPV=2 must search > 0 nodes and publish two distinct non-center root moves.
			Database::DBRecord evalCorner{Database::LABEL_NONE, -200, 0, "eval-0-0"};
			evalCorner.set_depth_bound(6, BOUND_EXACT);
			Database::DBRecord evalInner{Database::LABEL_NONE, -100, 0, "eval-1-1"};
			evalInner.set_depth_bound(6, BOUND_EXACT);
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, evalCorner, efErr), "put eval (0,0) failed");
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(1, 1)}, evalInner, efErr), "put eval (1,1) failed");
			check(efEngine.set_options("MultiPV", 2), "set MultiPV=2 for empty-board test failed");
			efPvs.clear();
			efVisited.clear();
			efEngine.search_clear();
			efEngine.go(RULE_BOARD_SIZE, {});
			efEngine.wait_for_search_finished();
			Square pv1Sq = Square::NONE, pv2Sq = Square::NONE;
			for (const InfoFull& ev : efPvs) {
				if (ev.multiPV == 1 && !ev.pv.empty())
					pv1Sq = ev.pv.front();
				else if (ev.multiPV == 2 && !ev.pv.empty())
					pv2Sq = ev.pv.front();
			}
			check(efEngine.nodes_searched() > 0 && pv1Sq != Square::NONE && pv2Sq != Square::NONE && pv1Sq != pv2Sq &&
					  pv1Sq != Square(7, 7) && pv2Sq != Square(7, 7),
				  "R7-P1-02: empty-board MultiPV=2 must search and publish two distinct non-center root moves");
			check(efEngine.set_options("MultiPV", 1), "restore MultiPV=1 failed");

			// (e) Consistent empty-board LABEL_WIN checks across fixed-depth & pure-clock modes:
			//     1. center=x, (0,0)=w -> empty-board DB fallback searches and wins with corner
			//     2. center=d, (0,0)=w -> Rapfi-style off-root dbWinMove promotes corner win across depth & pure-clock
			Database::DBRecord winCorner{Database::LABEL_WIN, -29990, 0, "win-0-0"};
			winCorner.set_depth_bound(6, BOUND_EXACT);
			Database::DBRecord drawInner{Database::LABEL_DRAW, 0, 0, "draw-1-1"};
			drawInner.set_depth_bound(6, BOUND_EXACT);
			const auto isCornerD4 = [](Square s) {
				return s == Square(0, 0) || s == Square(0, 14) || s == Square(14, 0) || s == Square(14, 14);
			};
			const auto runEmptyMode = [&](bool pureClock) {
				efEngine.set_options("timeout_turn", pureClock ? 0 : 1000);
				efEngine.set_options("clock_p1", pureClock ? 10000 : 0);
				efEngine.set_options("clock_p2", pureClock ? 10000 : 0);
				efEngine.set_options("depth_limit", pureClock ? 0 : 1);
				efPvs.clear();
				efVisited.clear();
				efEngine.search_clear();
				efEngine.go(RULE_BOARD_SIZE, {});
				efEngine.wait_for_search_finished();
			};
			bool delExisted = false;
			check(efEngine.db_del(RULE_BOARD_SIZE, {Square(1, 1)}, delExisted, efErr) && delExisted,
				  "del (1,1) before matrix failed");

			// Case 1: (7,7)=x, (0,0)=w -> depth & pure-clock search and win with corner!
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, winCorner, efErr), "put win (0,0) failed");
			for (bool pureClock : {false, true}) {
				runEmptyMode(pureClock);
				const std::string mode = pureClock ? "clock" : "depth";
				check(EngineTestAccess::root_has_db_fallback_moves(efEngine),
					  "empty-board DB fallback (" + mode + "): must set rootHasDbFallbackMoves==true");
				check(efEngine.nodes_searched() > 0 &&
						  std::find(efVisited.begin(), efVisited.end(), Square(0, 0)) != efVisited.end(),
					  "empty-board DB fallback (" + mode + "): (7,7)=x, (0,0)=w must genuinely search (0,0)");
				check(!efResult.empty() && isCornerD4(efResult.front().pv.front()) && is_win(efResult.front().score),
					  "empty-board DB fallback (" + mode + "): (7,7)=x, (0,0)=w must select corner with win score");
			}

			// Case 2: center=(7,7)=d, (0,0)=w -> Rapfi-style off-root dbWinMove promotes corner win across modes!
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, drawInner, efErr), "put (7,7)=d failed");
			for (bool pureClock : {false, true}) {
				runEmptyMode(pureClock);
				const std::string mode = pureClock ? "clock" : "depth";
				check(!efResult.empty() && isCornerD4(efResult.front().pv.front()) && is_win(efResult.front().score) &&
						  !efPvs.empty() && isCornerD4(efPvs.back().pv.front()) && is_win(efPvs.back().score),
					  "off-center LABEL_WIN (" + mode +
						  "): center=d + (0,0)=w must promote corner win consistently across modes");
			}

			// [R12-P2-01 & T12-04] Writable mode + root TT consistency for off-center empty-board LABEL_WIN:
			// With DatabaseReadonly=false and DatabaseWriteMinDepth=2, searching `go depth 2` must promote the
			// corner win AND MUST NOT persist an inconsistent root `none/0` record in DB (in memory or after
			// save/reload) or exact `(7,7)=0` in root TT!
			{
				const auto r12WrPath = dir / "r12_offroot_win_writable.db";
				Engine wrEng(16ULL * 1024ULL * 1024ULL);
				std::vector<RootMove> wrRes;
				wrEng.set_on_update_no_moves([](const InfoShort&) {});
				wrEng.set_on_update_full([](const InfoFull&) {});
				wrEng.set_on_iter([](const InfoIteration&) {});
				wrEng.set_on_bestmove([&](const std::vector<RootMove>& rms) { wrRes = rms; });
				std::string wrErr;
				check(wrEng.load_database(r12WrPath, wrErr), "load r12_offroot_win_writable.db failed: " + wrErr);
				check(wrEng.set_options("DatabaseReadonly", 0), "set readonly=0 for R12-P2-01 failed");
				check(wrEng.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 for R12-P2-01 failed");
				check(wrEng.set_options("DatabaseWriteMinDepth", 2), "set writeMinDepth=2 for R12-P2-01 failed");
				check(wrEng.set_options("swap1", 0), "set swap1=0 for R12-P2-01 failed");
				check(wrEng.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, drawInner, wrErr), "put (7,7)=d failed");
				check(wrEng.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, winCorner, wrErr), "put (0,0)=w failed");
				wrEng.set_options("depth_limit", 2);
				wrEng.search_clear();
				wrEng.go(RULE_BOARD_SIZE, {});
				wrEng.wait_for_search_finished();
				check(!wrRes.empty() && isCornerD4(wrRes.front().pv.front()) && is_win(wrRes.front().score),
					  "R12-P2-01: writable depth=2 off-center LABEL_WIN must promote corner win");
				const Key emptyRootKey = EngineTestAccess::last_root_pos_key(wrEng);
				Value ttVal = VALUE_NONE;
				Bound ttBnd = BOUND_NONE;
				Depth ttDep = DEPTH_UNSEARCHED;
				const bool hasRootTt = EngineTestAccess::probe_tt_entry(wrEng, emptyRootKey, ttVal, ttBnd, ttDep);
				check(!hasRootTt || !is_valid(ttVal),
					  "R12-P2-01: incomplete root search before off-center dbWinMove must not cache exact 0 in TT");
				Database::DBRecord emptyMem;
				check(!wrEng.db_query(RULE_BOARD_SIZE, {}, emptyMem) || emptyMem.is_null(),
					  "R12-P2-01: incomplete root search before off-center dbWinMove must not write root eval in DB");
				check(wrEng.save_database(wrErr), "R12-P2-01 save failed: " + wrErr);
				check(wrEng.close_database(wrErr), "R12-P2-01 close failed: " + wrErr);
				check(wrEng.load_database(r12WrPath, wrErr), "R12-P2-01 reload failed: " + wrErr);
				Database::DBRecord emptyReload;
				check(!wrEng.db_query(RULE_BOARD_SIZE, {}, emptyReload) || emptyReload.is_null(),
					  "R12-P2-01: saved/reloaded DB must not hold inconsistent root draw record");

				// [R13-P2-01 & T13-05] MultiPV=2 with off-center empty-board LABEL_WIN:
				// Searching `go depth 2` must publish BOTH PV 1 (corner, depth=12, +31989) AND PV 2 ((7,7), depth=2,
				// VALUE_DRAW) without truncating MultiPV to 1 or inflating PV 2's depth to 12!
				std::vector<InfoFull> mpvPvs;
				wrEng.set_on_update_full([&](const InfoFull& info) { mpvPvs.push_back(info); });
				check(wrEng.set_options("DatabaseReadonly", 1), "set readonly=1 for R13-P2-01 failed");
				check(wrEng.set_options("MultiPV", 2), "set MultiPV=2 for R13-P2-01 failed");
				wrEng.set_options("timeout_turn", 0);
				wrEng.set_options("depth_limit", 2);
				wrRes.clear();
				mpvPvs.clear();
				wrEng.search_clear();
				wrEng.go(RULE_BOARD_SIZE, {});
				wrEng.wait_for_search_finished();
				const Value expectedWinScore = -Database::value_from_db(-29990, 1);
				check(expectedWinScore == 31989, "T14-03 precondition: expected off-center LABEL_WIN score is 31989");
				check(mpvPvs.size() >= 2 && mpvPvs[mpvPvs.size() - 2].multiPV == 1 && mpvPvs.back().multiPV == 2,
					  "T14-03: final MultiPV publication must emit PV 1 immediately followed by PV 2");
				const InfoFull& finalMpv1 = mpvPvs[mpvPvs.size() - 2];
				const InfoFull& finalMpv2 = mpvPvs.back();
				check(!finalMpv1.pv.empty() && isCornerD4(finalMpv1.pv.front()) &&
						  finalMpv1.score == expectedWinScore && finalMpv1.depth == Database::db_ply_to_depth(6),
					  "R13-P2-01 & T14-03: MultiPV=2 off-center LABEL_WIN must publish corner win as PV 1 with exact "
					  "score +31989 and dbWinDepth=12");
				check(!finalMpv2.pv.empty() && finalMpv2.pv.front() == Square(7, 7) && finalMpv2.score == VALUE_DRAW &&
						  finalMpv2.depth == 2,
					  "R13-P2-01 & T14-03: MultiPV=2 off-center LABEL_WIN must also publish (7,7) draw as PV 2 at its "
					  "true searched depth=2");
			}

			// [R10-P2-04 & T10-05F] Unrelated normal DB record (0,0)=LABEL_NONE(+100, d6) with IIRReduction=0,
			// cold TT, empty board, depth=1: initial unprobed `-VALUE_INFINITE` must NOT trigger shallow PV
			// decisive-scout extension (node count must match unloaded engine identically!).
			{
				const auto r10ScoutPath = dir / "r10_no_unprobed_scout.db";
				Engine sEng(16ULL * 1024ULL * 1024ULL);
				sEng.set_on_update_no_moves([](const InfoShort&) {});
				sEng.set_on_update_full([](const InfoFull&) {});
				sEng.set_on_iter([](const InfoIteration&) {});
				sEng.set_on_bestmove([](const std::vector<RootMove>&) {});
				check(sEng.set_options("IIRReduction", 0), "R10-P2-04: set IIRReduction=0 failed");
				check(sEng.set_options("swap1", 0), "R10-P2-04: set swap1=0 failed");
				sEng.set_options("depth_limit", 1);
				sEng.search_clear();
				sEng.go(RULE_BOARD_SIZE, {});
				sEng.wait_for_search_finished();
				const uint64_t unloadedNodes = sEng.nodes_searched();

				std::string sErr;
				check(sEng.load_database(r10ScoutPath, sErr), "R10-P2-04: load DB failed: " + sErr);
				check(sEng.set_options("DatabaseReadonly", 1), "R10-P2-04: set readonly=1 failed");
				check(sEng.set_options("DatabaseBookMinDepth", 0), "R10-P2-04: set bookMinDepth=0 failed");
				Database::DBRecord unrelatedNormal{Database::LABEL_NONE, 100, 0, "unrelated-0-0"};
				unrelatedNormal.set_depth_bound(6, BOUND_EXACT);
				check(sEng.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, unrelatedNormal, sErr),
					  "R10-P2-04: put unrelated (0,0) failed");
				sEng.search_clear();
				sEng.go(RULE_BOARD_SIZE, {});
				sEng.wait_for_search_finished();
				check(sEng.nodes_searched() == unloadedNodes,
					  "R10-P2-04: unrelated DB record at depth=1 (IIR=0) must not treat unprobed -VALUE_INFINITE as "
					  "decisive scout (unloaded=" +
						  std::to_string(unloadedNodes) + ", db=" + std::to_string(sEng.nodes_searched()) + ")");
			}

			// (f) Clean up non-center records so only (7,7)=x remains -> preserves all-blocked bestmove none / DRAW.
			check(efEngine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, blockRec, efErr), "restore (7,7)=x failed");
			check(efEngine.db_del(RULE_BOARD_SIZE, {Square(0, 0)}, delExisted, efErr) && delExisted,
				  "del (0,0) failed");
			efEngine.clear_tune_param_overrides();
			efEngine.set_options("timeout_turn", 1000);
			efEngine.set_options("clock_p1", 0);
			efEngine.set_options("clock_p2", 0);
			efEngine.set_options("depth_limit", 1);
			efEngine.search_clear();
			efEngine.go(RULE_BOARD_SIZE, {});
			efEngine.wait_for_search_finished();
			check(!efResult.empty() && efResult.front().pv.front() == Square::NONE &&
					  efResult.front().score == VALUE_DRAW,
				  "empty board with only (7,7)=x must preserve all-blocked bestmove none / VALUE_DRAW");
		}

		// [Rebase onto 1c1bb84 & R7-P1-04] select_search_tt_move() must preserve iteration-1 policy ordering for
		// unknown (tier 1) moves, seed positively DB-ranked moves (tier >= 2), reject dbBlocked moves, and never
		// let a warm-TT tier-0 LABEL_LOSE move jump ahead of unblocked tier >= 1 candidates.
		{
			std::vector<RootMove> rms{RootMove(Square(7, 7)), RootMove(Square(8, 8))};
			check(select_search_tt_move(true, 0, 0, 2, false, Square::NONE, rms) == Square::NONE,
				  "unranked iteration-1 rootMoves[0] must not seed ttMove");
			rms[0].dbTier = 2;
			check(select_search_tt_move(true, 0, 0, 2, false, Square::NONE, rms) == Square(7, 7),
				  "positively DB-ranked iteration-1 rootMoves[0] must seed ttMove");
			rms[0].dbBlocked = true;
			check(select_search_tt_move(true, 0, 0, 2, false, Square::NONE, rms) == Square::NONE,
				  "DB-blocked rootMoves[0] must never seed ttMove even when dbTier >= 2");
			check(select_search_tt_move(true, 1, 0, 2, false, Square::NONE, rms) == Square::NONE,
				  "DB-blocked rootMoves[0] must never seed ttMove on later iterations");
			check(select_search_tt_move(true, 0, 0, 2, true, Square(7, 7), rms) == Square::NONE,
				  "warm probed TT move that is DB-blocked must not seed ttMove");
			check(select_search_tt_move(true, 0, 0, 2, true, Square(8, 8), rms) == Square(8, 8),
				  "unblocked warm probed TT move must still seed ttMove");

			// Warm-TT tier-0 LABEL_LOSE rejection when unblocked tier-1 moves exist.
			std::vector<RootMove> mixedTiers{RootMove(Square(3, 7)), RootMove(Square(3, 3))};
			mixedTiers[0].dbTier = 1;
			mixedTiers[1].dbTier = 0;
			check(select_search_tt_move(true, 0, 0, 2, true, Square(3, 3), mixedTiers) == Square::NONE,
				  "R7-P1-04: warm TT move with dbTier=0 must not jump ahead of unknown tier-1 root moves");
			mixedTiers[0].dbTier = 0;
			check(select_search_tt_move(true, 0, 0, 2, true, Square(3, 3), mixedTiers) == Square(3, 3),
				  "R7-P1-04: warm TT move with dbTier=0 is allowed when all remaining root moves are tier 0");
		}

		// [R7-P1-04 & Sec 7.2] Real iteration-1 root search with PolicySelfWeight=0, PolicyOppWeight=0, nodes=1:
		// Without tier-0 deferral, MovePicker picks (3,3) first by coordinate tie-break and returns known losing
		// move (3,3) at nodes=1 (both cold TT and warm TT seeded with (3,3)).
		{
			const auto r7LosePath = dir / "r7_lose_demote.db";
			Engine loseEng(16ULL * 1024ULL * 1024ULL);
			std::vector<RootMove> loseRes;
			std::vector<Square> loseVisited;
			loseEng.set_on_update_no_moves([](const InfoShort&) {});
			loseEng.set_on_update_full([](const InfoFull&) {});
			loseEng.set_on_iter([&](const InfoIteration& it) { loseVisited.push_back(it.currmove); });
			loseEng.set_on_bestmove([&](const std::vector<RootMove>& rms) { loseRes = rms; });
			std::string lErr;
			check(loseEng.load_database(r7LosePath, lErr), "load r7_lose_demote.db failed: " + lErr);
			check(loseEng.set_options("DatabaseReadonly", 1), "set readonly=1 failed");
			check(loseEng.set_options("PolicySelfWeight", 0), "set PolicySelfWeight=0 failed");
			check(loseEng.set_options("PolicyOppWeight", 0), "set PolicyOppWeight=0 failed");
			check(loseEng.set_options("swap1", 0), "set swap1=0 failed");
			Database::DBRecord knownLose{Database::LABEL_LOSE, 29973, 0, "known-lose-3-3"};
			knownLose.set_depth_bound(28, BOUND_EXACT);
			check(loseEng.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(3, 3)}, knownLose, lErr),
				  "put knownLose (3,3) failed");
			const auto isKnownLoseCorner = [](Square s) {
				return s == Square(3, 3) || s == Square(3, 11) || s == Square(11, 3) || s == Square(11, 11);
			};

			// Cold TT + nodes=1
			loseEng.set_options("depth_limit", 0);
			loseEng.set_options("nodes_limit", 1);
			loseVisited.clear();
			loseEng.search_clear();
			loseEng.go(RULE_BOARD_SIZE, {Square(7, 7)});
			loseEng.wait_for_search_finished();
			check(!loseRes.empty() && !isKnownLoseCorner(loseRes.front().pv.front()),
				  "R7-P1-04: zero-policy nodes=1 search must demote known LABEL_LOSE (3,3) behind unknown moves");
			check(!loseVisited.empty() && !isKnownLoseCorner(loseVisited.front()),
				  "R7-P1-04: first searched move at nodes=1 must not be a tier-0 LABEL_LOSE square");

			// [T8-01] Positive control: warm TT with an unknown tier-1 move (5,7) using the EXACT expanded root key
			// proves warm TT hits and steers the first searched move to (5,7) under zero policy weights!
			loseVisited.clear();
			loseEng.search_clear();
			const Key posTtKey = EngineTestAccess::seed_root_tt(loseEng, RULE_BOARD_SIZE, {Square(7, 7)}, Square(5, 7),
																0, 2, BOUND_LOWER);
			check(EngineTestAccess::verify_tt_move(loseEng, posTtKey, Square(5, 7)),
				  "T8-01 precondition: seeded warm TT entry for (5,7) must be readable");
			loseEng.go(RULE_BOARD_SIZE, {Square(7, 7)});
			loseEng.wait_for_search_finished();
			check(EngineTestAccess::last_root_pos_key(loseEng) == posTtKey,
				  "T8-01: Engine::go() rootPos.key() must match the DB-expanded seeded TT key");
			check(!loseVisited.empty() && loseVisited.front() == Square(5, 7),
				  "T8-01 positive control: warm TT unknown move (5,7) must actually be searched first");

			// [T8-01] Negative control: warm TT pointing directly at tier-0 (3,3) on the EXACT expanded root key!
			loseVisited.clear();
			loseEng.search_clear();
			const Key negTtKey = EngineTestAccess::seed_root_tt(loseEng, RULE_BOARD_SIZE, {Square(7, 7)}, Square(3, 3),
																0, 2, BOUND_LOWER);
			check(EngineTestAccess::verify_tt_move(loseEng, negTtKey, Square(3, 3)),
				  "T8-01 precondition: seeded warm TT entry for (3,3) must be readable");
			loseEng.go(RULE_BOARD_SIZE, {Square(7, 7)});
			loseEng.wait_for_search_finished();
			check(EngineTestAccess::last_root_pos_key(loseEng) == negTtKey,
				  "T8-01: Engine::go() rootPos.key() must match the DB-expanded seeded TT key on negative control");
			check(!loseVisited.empty() && !isKnownLoseCorner(loseVisited.front()) && !loseRes.empty() &&
					  !isKnownLoseCorner(loseRes.front().pv.front()),
				  "R7-P1-04 & T8-01: warm TT pointing to tier-0 LABEL_LOSE (3,3) must not bypass tier-0 deferral at "
				  "nodes=1");
		}

		// [R9-P1-02] Non-empty board with unneutralized White T4H3 defenses all blocked by LABEL_BLOCKMOVE
		// must return bestmove none / VALUE_DRAW (never bypass mandatory tactical defenses with a quiet DB move),
		// while a quiet non-empty board with all local replies blocked natively expands evaluated DB children.
		{
			const auto r9T4Path = dir / "r9_t4h3_all_blocked.db";
			Engine r9Eng(16ULL * 1024ULL * 1024ULL);
			std::vector<RootMove> r9Res;
			std::vector<InfoFull> r9Pvs;
			std::vector<Square> r9Visited;
			r9Eng.set_on_update_no_moves([](const InfoShort&) {});
			r9Eng.set_on_update_full([&](const InfoFull& info) { r9Pvs.push_back(info); });
			r9Eng.set_on_iter([&](const InfoIteration& it) { r9Visited.push_back(it.currmove); });
			r9Eng.set_on_bestmove([&](const std::vector<RootMove>& rms) { r9Res = rms; });
			std::string r9Err;
			check(r9Eng.load_database(r9T4Path, r9Err), "load r9_t4h3_all_blocked.db failed: " + r9Err);
			check(r9Eng.set_options("DatabaseReadonly", 1), "set readonly=1 for R9-P1-02 failed");
			check(r9Eng.set_options("DatabaseBookMinDepth", 0), "set bookMinDepth=0 for R9-P1-02 failed");
			check(r9Eng.set_options("swap1", 0), "set swap1=0 for R9-P1-02 failed");

			const std::vector<Square> gT4{Square(3, 7), Square(4, 7),  Square(0, 11), Square(5, 7), Square(1, 11),
										  Square(6, 7), Square(2, 11), Square(7, 6),  Square(0, 0), Square(7, 8)};
			const auto gT4Defs = genRootMove(make_pos(gT4));
			check(!gT4Defs.empty() && std::find(gT4Defs.begin(), gT4Defs.end(), Square(14, 14)) == gT4Defs.end(),
				  "R9-P1-02 precondition: gT4 must restrict root moves to T4H3 defenses excluding (14,14)");
			for (Square sq : gT4Defs) {
				std::vector<Square> blk = gT4;
				blk.push_back(sq);
				check(r9Eng.db_put(RULE_BOARD_SIZE, blk, blockRec, r9Err), "put gT4 defense block failed");
			}
			std::vector<Square> gT4Blunder = gT4;
			gT4Blunder.emplace_back(14, 14);
			Database::DBRecord blunderWin{Database::LABEL_WIN, -29990, 0, "blunder-14-14"};
			blunderWin.set_depth_bound(6, BOUND_EXACT);
			check(r9Eng.db_put(RULE_BOARD_SIZE, gT4Blunder, blunderWin, r9Err), "put gT4 (14,14)=w failed");

			// (a) Fixed depth=1, (b) Pure clock (timeout_turn=0), (c) MultiPV=2 -> ALL return bestmove none / DRAW!
			for (int mode = 0; mode < 3; ++mode) {
				check(r9Eng.set_options("MultiPV", mode == 2 ? 2 : 1), "set MultiPV for R9-P1-02 failed");
				r9Eng.set_options("timeout_turn", mode == 1 ? 0 : 1000);
				r9Eng.set_options("clock_p1", mode == 1 ? 10000 : 0);
				r9Eng.set_options("clock_p2", mode == 1 ? 10000 : 0);
				r9Eng.set_options("depth_limit", mode == 1 ? 0 : 1);
				r9Pvs.clear();
				r9Visited.clear();
				r9Eng.search_clear();
				r9Eng.go(RULE_BOARD_SIZE, gT4);
				r9Eng.wait_for_search_finished();
				check(!r9Res.empty() && r9Res.front().pv.front() == Square::NONE && r9Res.front().score == VALUE_DRAW,
					  "R9-P1-02 (mode=" + std::to_string(mode) +
						  "): all-blocked T4H3 position must emit bestmove none / VALUE_DRAW, never promote (14,14)");
			}

			// (d) Quiet non-empty board positive control: G={(7,7)}, all 56 local replies=x, non-local (1,1)=d.
			//     Engine::go() natively expands evaluated DB children into candCol (rootHasDbFallbackMoves==false)
			//     and selects (1,1)=d cleanly!
			check(r9Eng.set_options("MultiPV", 1), "restore MultiPV=1 failed");
			r9Eng.set_options("timeout_turn", 1000);
			r9Eng.set_options("clock_p1", 0);
			r9Eng.set_options("clock_p2", 0);
			r9Eng.set_options("depth_limit", 1);
			const std::vector<Square> gQuiet{Square(7, 7)};
			for (Square sq : genRootMove(make_pos(gQuiet))) {
				check(r9Eng.db_put(RULE_BOARD_SIZE, {Square(7, 7), sq}, blockRec, r9Err),
					  "put quiet local block failed");
			}
			Database::DBRecord quietDraw{Database::LABEL_DRAW, 0, 0, "quiet-1-1-draw"};
			quietDraw.set_depth_bound(6, BOUND_EXACT);
			check(r9Eng.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(1, 1)}, quietDraw, r9Err),
				  "put quiet non-local (1,1)=d failed");
			r9Visited.clear();
			r9Eng.search_clear();
			r9Eng.go(RULE_BOARD_SIZE, gQuiet);
			r9Eng.wait_for_search_finished();
			const auto isInnerD4Quiet = [](Square s) {
				return s == Square(1, 1) || s == Square(1, 13) || s == Square(13, 1) || s == Square(13, 13);
			};
			check(!EngineTestAccess::root_has_db_fallback_moves(r9Eng) && r9Eng.nodes_searched() > 0 &&
					  !r9Res.empty() && isInnerD4Quiet(r9Res.front().pv.front()) && r9Res.front().score == VALUE_DRAW,
				  "quiet non-empty control must expand DB candidates natively and pick (1,1)=d");
		}

		// [R7-P1-03 & Sec 7.4] Immediate 5-in-a-row terminal priority over DB x, l, d across depth=1, depth=4,
		// clock fast-path, and writable mode (must never invert win score or persist inverted LABEL_WIN!).
		{
			const auto t5Path = dir / "r7_immediate_five.db";
			Engine t5Eng(16ULL * 1024ULL * 1024ULL);
			std::vector<RootMove> t5Res;
			std::vector<InfoFull> t5Pvs;
			std::vector<Square> t5Visited;
			t5Eng.set_on_update_no_moves([](const InfoShort&) {});
			t5Eng.set_on_update_full([&](const InfoFull& info) { t5Pvs.push_back(info); });
			t5Eng.set_on_iter([&](const InfoIteration& it) { t5Visited.push_back(it.currmove); });
			t5Eng.set_on_bestmove([&](const std::vector<RootMove>& rms) { t5Res = rms; });
			std::string fErr;
			check(t5Eng.load_database(t5Path, fErr), "load r7_immediate_five.db failed: " + fErr);
			check(t5Eng.set_options("DatabaseReadonly", 1), "set readonly=1 failed");

			const std::vector<Square> G{Square(0, 7), Square(7, 1),	  Square(1, 7), Square(8, 3),
										Square(2, 7), Square(10, 10), Square(3, 7), Square(12, 13)};
			const Square W(4, 7);
			std::vector<Square> GW = G;
			GW.push_back(W);

			Database::DBRecord staleLose{Database::LABEL_LOSE, 29990, 0, "stale-l"};
			staleLose.set_depth_bound(6, BOUND_EXACT);
			Database::DBRecord staleDraw{Database::LABEL_DRAW, 0, 0, "stale-d"};
			staleDraw.set_depth_bound(6, BOUND_EXACT);
			const std::array<std::pair<const char*, Database::DBRecord>, 3> cases{{
				{"x", blockRec},
				{"l", staleLose},
				{"d", staleDraw},
			}};

			for (const auto& [tag, rec] : cases) {
				check(t5Eng.db_put(RULE_BOARD_SIZE, GW, rec, fErr), std::string("put GW ") + tag + " failed");
				for (int d : {1, 4}) {
					t5Eng.set_options("clock_p1", 0);
					t5Eng.set_options("clock_p2", 0);
					t5Eng.set_options("depth_limit", d);
					t5Pvs.clear();
					t5Eng.search_clear();
					t5Eng.go(RULE_BOARD_SIZE, G);
					t5Eng.wait_for_search_finished();
					check(!t5Res.empty() && t5Res.front().pv.front() == W && t5Res.front().score == mate_in(0) &&
							  !t5Pvs.empty() && t5Pvs.back().score == mate_in(0),
						  std::string("R7-P1-03: immediate five-in-a-row must beat DB ") + tag +
							  " at depth=" + std::to_string(d));
				}
				// [T8-02] True pure-clock fast-path (timeout_turn=0 -> !limits.movetime, nodes==0, zero onIter!)
				t5Eng.set_options("timeout_turn", 0);
				t5Eng.set_options("depth_limit", 0);
				t5Eng.set_options("clock_p1", 10000);
				t5Eng.set_options("clock_p2", 10000);
				t5Pvs.clear();
				t5Visited.clear();
				t5Eng.search_clear();
				t5Eng.go(RULE_BOARD_SIZE, G);
				t5Eng.wait_for_search_finished();
				check(t5Eng.nodes_searched() == 0 && t5Visited.empty() && !t5Res.empty() &&
						  t5Res.front().pv.front() == W && t5Res.front().score == mate_in(0) && !t5Pvs.empty() &&
						  t5Pvs.back().score == mate_in(0),
					  std::string("R7-P1-03 & T8-02: pure-clock fast-path immediate five must take 0-node fast path "
								  "and beat DB ") +
						  tag);
				t5Eng.set_options("timeout_turn", 1000);
			}

			// [R8-P1-01 Counterexample B] 224-stone board whose only remaining move (14,13) fills the board without
			// making 5 (terminal full-board DRAW) carries stale LABEL_WIN (-29990): BOTH fixed-depth, pure-clock
			// fast-path, and direct-book modes MUST report VALUE_DRAW, never +31989 win!
			{
				std::vector<Square> black224, white224, seq224;
				for (int x = 0; x < 15; ++x) {
					for (int y = 0; y < 15; ++y) {
						if ((x + 2 * y) % 4 < 2)
							black224.emplace_back(x, y);
						else
							white224.emplace_back(x, y);
					}
				}
				for (size_t i = 0; i < white224.size(); ++i) {
					seq224.push_back(black224[i]);
					seq224.push_back(white224[i]);
				}
				const Square lastEmpty = black224.back();
				check(seq224.size() == 224 && lastEmpty == Square(14, 13),
					  "R8-P1-01B precondition: expected 224 stones and unique empty square (14,13)");
				std::vector<Square> seq225 = seq224;
				seq225.push_back(lastEmpty);
				Database::DBRecord fullWinStale{Database::LABEL_WIN, -29990, 0, "stale-full-win"};
				fullWinStale.set_depth_bound(6, BOUND_EXACT);
				check(t5Eng.db_put(RULE_BOARD_SIZE, seq225, fullWinStale, fErr), "put seq225 stale win failed");
				check(t5Eng.db_put(RULE_BOARD_SIZE, seq224, staleDraw, fErr), "put seq224 draw failed");

				// Fixed-depth (depth=1) & direct-book (bookMinDepth=6): stale LABEL_WIN must be REJECTED by direct
				// book and fall back to real search (nodes > 0) returning VALUE_DRAW!
				for (int bookDepth : {0, 6}) {
					check(t5Eng.set_options("DatabaseBookMinDepth", bookDepth),
						  "set bookMinDepth for R8-P1-01B failed");
					t5Eng.set_options("timeout_turn", 1000);
					t5Eng.set_options("clock_p1", 0);
					t5Eng.set_options("clock_p2", 0);
					t5Eng.set_options("depth_limit", 1);
					t5Pvs.clear();
					t5Visited.clear();
					t5Eng.search_clear();
					t5Eng.go(RULE_BOARD_SIZE, seq224);
					t5Eng.wait_for_search_finished();
					check(t5Eng.nodes_searched() > 0 && !t5Visited.empty() && !t5Res.empty() &&
							  t5Res.front().pv.front() == lastEmpty && t5Res.front().score == VALUE_DRAW &&
							  !t5Pvs.empty() && t5Pvs.back().score == VALUE_DRAW,
						  "R8-P1-01B & T9-03B (bookMinDepth=" + std::to_string(bookDepth) +
							  "): stale LABEL_WIN on 224-stone draw must reject direct book and fall back to search");
				}

				// [T9-03B positive control] Replacing stale LABEL_WIN with LABEL_DRAW on seq225 lets direct-book
				// (bookMinDepth=6) take the 0-node direct-book path with VALUE_DRAW!
				check(t5Eng.db_put(RULE_BOARD_SIZE, seq225, staleDraw, fErr), "put seq225 draw control failed");
				check(t5Eng.set_options("DatabaseBookMinDepth", 6), "set bookMinDepth=6 for T9-03B control failed");
				t5Eng.set_options("timeout_turn", 1000);
				t5Eng.set_options("clock_p1", 0);
				t5Eng.set_options("clock_p2", 0);
				t5Eng.set_options("depth_limit", 1);
				t5Pvs.clear();
				t5Visited.clear();
				t5Eng.search_clear();
				t5Eng.go(RULE_BOARD_SIZE, seq224);
				t5Eng.wait_for_search_finished();
				check(
					t5Eng.nodes_searched() == 0 && t5Visited.empty() && !t5Res.empty() &&
						t5Res.front().pv.front() == lastEmpty && t5Res.front().score == VALUE_DRAW && !t5Pvs.empty() &&
						t5Pvs.back().score == VALUE_DRAW,
					"T9-03B positive control: valid LABEL_DRAW on seq225 must take 0-node direct book with VALUE_DRAW");
				check(t5Eng.db_put(RULE_BOARD_SIZE, seq225, fullWinStale, fErr), "restore seq225 stale win failed");
				check(t5Eng.set_options("DatabaseBookMinDepth", 0), "restore bookMinDepth=0 failed");

				// Pure-clock single-move fast-path (timeout_turn=0 -> 0 nodes, VALUE_DRAW)
				t5Eng.set_options("timeout_turn", 0);
				t5Eng.set_options("depth_limit", 0);
				t5Eng.set_options("clock_p1", 10000);
				t5Eng.set_options("clock_p2", 10000);
				t5Pvs.clear();
				t5Visited.clear();
				t5Eng.search_clear();
				t5Eng.go(RULE_BOARD_SIZE, seq224);
				t5Eng.wait_for_search_finished();
				check(t5Eng.nodes_searched() == 0 && t5Visited.empty() && !t5Res.empty() &&
						  t5Res.front().pv.front() == lastEmpty && t5Res.front().score == VALUE_DRAW &&
						  !t5Pvs.empty() && t5Pvs.back().score == VALUE_DRAW,
					  "R8-P1-01B (pure-clock): 224-stone full-board draw must match fixed-depth VALUE_DRAW");
				t5Eng.set_options("timeout_turn", 1000);
			}

			// Writable mode with stale LABEL_LOSE (+29990) on G+W at depth=1 must NOT persist inverted LABEL_WIN on G!
			check(t5Eng.db_put(RULE_BOARD_SIZE, GW, staleLose, fErr), "put GW staleLose for writable test failed");
			check(t5Eng.set_database_readonly(false, fErr), "set readonly=false for writable immediate-five failed");
			check(t5Eng.set_options("DatabaseWritePly", 2), "set writePly=2 failed");
			check(t5Eng.set_options("DatabaseWriteMinDepth", 1), "set writeMinDepth=1 failed");
			t5Eng.set_options("clock_p1", 0);
			t5Eng.set_options("clock_p2", 0);
			t5Eng.set_options("depth_limit", 1);
			t5Eng.search_clear();
			t5Eng.go(RULE_BOARD_SIZE, G);
			t5Eng.wait_for_search_finished();
			check(!t5Res.empty() && t5Res.front().pv.front() == W && t5Res.front().score == mate_in(0),
				  "R7-P1-03: writable depth=1 search on immediate five must still return mate_in(0)");
			check(t5Eng.save_database(fErr), "save r7_immediate_five.db failed");
			check(t5Eng.close_database(fErr), "close r7_immediate_five.db failed");
			check(t5Eng.load_database(t5Path, fErr), "reload r7_immediate_five.db failed");
			Database::DBRecord gAfter;
			check(!t5Eng.db_query(RULE_BOARD_SIZE, G, gAfter) ||
					  Database::normalize_label(gAfter.label) != Database::LABEL_WIN,
				  "R7-P1-03: writable immediate-five search must never persist inverted LABEL_WIN on parent G");
		}

		// [R7-P2-01] Case-insensitive Engine::set_options() database dispatch:
		// lowercase "databasereadonly", "databasecompress", "databasebackups" must flush, preserve dirty DB on
		// flush error, and synchronize storage config identically to canonical casing.
		{
			const auto ciPath = dir / "r7_ci_options.db";
			Engine ciEng(16ULL * 1024ULL * 1024ULL);
			ciEng.set_on_update_no_moves([](const InfoShort&) {});
			ciEng.set_on_update_full([](const InfoFull&) {});
			ciEng.set_on_iter([](const InfoIteration&) {});
			ciEng.set_on_bestmove([](const std::vector<RootMove>&) {});
			std::string cErr;
			check(ciEng.set_options("databasereadonly", 0), "lowercase databasereadonly=0 failed");
			check(ciEng.load_database(ciPath, cErr), "load r7_ci_options.db failed: " + cErr);
			check(ciEng.set_options("databasecompress", 0), "lowercase databasecompress=0 failed");
			check(!ciEng.get_database()->is_compressed(),
				  "R7-P2-01: lowercase databasecompress=0 must update loaded storage");
			check(ciEng.set_options("databasecompress", 1), "lowercase databasecompress=1 failed");
			check(ciEng.get_database()->is_compressed(),
				  "R7-P2-01: lowercase databasecompress=1 must update loaded storage");
			check(ciEng.set_options("databasebackups", 0), "lowercase databasebackups=0 failed");

			Database::DBRecord ciRec{Database::LABEL_NONE, 444, 0, "ci-flush"};
			ciRec.set_depth_bound(8, BOUND_EXACT);
			check(ciEng.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, ciRec, cErr), "db_put ciRec failed");

			// Block flush with a directory at ciPath -> lowercase databasereadonly=1 must fail and stay writable!
			std::filesystem::create_directory(ciPath, ec);
			check(!ciEng.set_options("databasereadonly", 1),
				  "R7-P2-01: lowercase databasereadonly=1 must return false when flush fails");
			check(ciEng.get_options()["DatabaseReadonly"] == 0 && ciEng.get_database()->is_dirty(),
				  "R7-P2-01: failed lowercase databasereadonly=1 must keep writable mode and dirty DB intact");
			std::filesystem::remove(ciPath, ec);

			// Unblock -> lowercase databasereadonly=1 must flush to disk so close + reload preserves ciRec!
			check(ciEng.set_options("databasereadonly", 1), "lowercase databasereadonly=1 retry failed");
			check(!ciEng.get_database()->is_dirty(),
				  "R7-P2-01: lowercase databasereadonly=1 must flush pending writes");
			check(ciEng.close_database(cErr), "close r7_ci_options.db failed");
			Database::YXDBStorage reloaded;
			check(reloaded.open(ciPath, true, 0, false, cErr), "reopen r7_ci_options.db failed: " + cErr);
			Database::DBRecord gotCi;
			check(reloaded.get(Database::construct_key(make_pos({Square(7, 7)})), gotCi) && gotCi.value == 444 &&
					  gotCi.text == "ci-flush",
				  "R7-P2-01: record flushed via lowercase databasereadonly=1 must survive close and reload");
		}

		// [R7-P2-02 & T12-03] Callsite Policy-LMR guard (`should_apply_policy_lmr`) + real deep NonPV
		// `collect_db_fallback_moves()` integration probe in BOTH classical and real synthetic Mix9SVQ NNUE modes.
		{
			check(!should_apply_policy_lmr(/*moveFromPicker=*/false, /*mpHasPolicyScore=*/true, /*depth=*/12,
										   /*moveCount=*/91, /*rootNode=*/false, /*opT5=*/0, /*newDepth=*/10),
				  "non-picker move sources must disable Policy-LMR");
			check(should_apply_policy_lmr(/*moveFromPicker=*/true, /*mpHasPolicyScore=*/true, /*depth=*/12,
										  /*moveCount=*/91, /*rootNode=*/false, /*opT5=*/0, /*newDepth=*/10),
				  "normal MovePicker late moves must keep Policy-LMR enabled");
			SearchParams sp{};
			const Depth rNeg = compute_lmr_reduction(12, 91, 2, false, -1000, false, true, false, false, sp);
			const Depth rZero = compute_lmr_reduction(12, 91, 2, false, 0, false, true, false, false, sp);
			const Depth rPos = compute_lmr_reduction(12, 91, 2, false, 2000, false, true, false, false, sp);
			check(rNeg == 2 && rZero == 2 && rPos == 2,
				  "R7-P2-02: applyPolicyLmr=false must keep baseReduction=2 independent of stale moveScore");

			// Classical depth=12 NonPV probe on seqB: all 90 wide replies = x, non-local (0,0) = LABEL_LOSE ->
			// enters moves_loop, checks all 90 wide candidates, then falls back to (0,0) as move #91 cleanly.
			const auto deepNlPath = dir / "t8_deep_nonpv_extra.db";
			Engine deepEng(16ULL * 1024ULL * 1024ULL);
			deepEng.set_on_update_no_moves([](const InfoShort&) {});
			deepEng.set_on_update_full([](const InfoFull&) {});
			deepEng.set_on_iter([](const InfoIteration&) {});
			deepEng.set_on_bestmove([](const std::vector<RootMove>&) {});
			std::string dErr;
			check(deepEng.load_database(deepNlPath, dErr), "load t8_deep_nonpv_extra.db failed: " + dErr);
			check(deepEng.set_options("DatabaseReadonly", 1), "set readonly=1 for NonPV fallback probe failed");
			const Position posSeqB = make_pos(seqB);
			const auto seqBWide = genRootMove(posSeqB);
			for (Square sq : seqBWide) {
				std::vector<Square> blk = seqB;
				blk.push_back(sq);
				check(deepEng.db_put(RULE_BOARD_SIZE, blk, blockRec, dErr), "put deepEng wide block failed");
			}
			// [T13-03] First verify exact all-blocked NonPV propagation BEFORE adding any non-local fallback reply:
			// must expand all wide replies once each and return exact -VALUE_BLOCKED with dbBlockSkipped==true.
			{
				Position allBlkPos = posSeqB;
				bool allBlkSkipped = false;
				uint64_t allBlkNodes = 0;
				const Value allBlkVal =
					EngineTestAccess::run_nonpv_probe(deepEng, allBlkPos, /*depth=*/12, /*alpha=*/0, /*beta=*/1,
													  /*cutNode=*/true, allBlkSkipped, &allBlkNodes);
				check(allBlkVal == -VALUE_BLOCKED && allBlkSkipped && allBlkNodes == seqBWide.size(),
					  "T13-03: classical depth=12 NonPV with all wide moves blocked and no non-local reply must "
					  "propagate exact -VALUE_BLOCKED with nodes==seqBWide.size()");
			}
			std::vector<Square> seqBDeepNl = seqB;
			seqBDeepNl.emplace_back(0, 0);
			Database::DBRecord deepNlLose{Database::LABEL_LOSE, 29992, 0, "deep-nonpv-nl"};
			deepNlLose.set_depth_bound(6, BOUND_EXACT);
			check(deepEng.db_put(RULE_BOARD_SIZE, seqBDeepNl, deepNlLose, dErr), "put seqBDeepNl failed");
			Position probePos = posSeqB;
			bool deepBlockSkipped = false;
			uint64_t deepNodes = 0;
			const Value deepNonPvVal =
				EngineTestAccess::run_nonpv_probe(deepEng, probePos, /*depth=*/12, /*alpha=*/0, /*beta=*/1,
												  /*cutNode=*/true, deepBlockSkipped, &deepNodes);
			check(is_loss(deepNonPvVal) && deepBlockSkipped && deepNodes > seqBWide.size(),
				  "classical depth=12 NonPV search on all-wide-blocked seqB must expand all wide moves and enter "
				  "non-local DB fallback (0,0) cleanly");

			// [T12-03] Real NNUE Policy-LMR callsite integration test (`Nnue::enabled() == true`,
			// `mp.hasPolicyScore() == true`, `depth = 12`, `moveCount = 91`, `moveFromPicker = false`):
			{
				Nnue::ScopedState nnueGuard;
				const auto synthWeightPath = dir / "t9_synth_mix9svq.bin.lz4";
				{
					constexpr uint32_t ArchHash = Momoku::NNUE::ArchHashBase ^
												  ((Momoku::NNUE::FeatDWConvDim / 8) << 20) ^
												  ((Momoku::NNUE::ValueDim / 8) << 14) ^
												  ((Momoku::NNUE::PolicyDim / 8) << 8) ^ (Momoku::NNUE::FeatureDim / 8);
					constexpr uint32_t WeightMagic = 0xacd8cc6a;
					constexpr uint32_t BoardSize15Bit = 1u << 14;
					constexpr size_t PackedBytes = sizeof(Momoku::NNUE::Weight::codebook) / sizeof(int16_t) * 10 / 8;
					constexpr size_t PayloadBytes = PackedBytes + sizeof(Momoku::NNUE::Weight::mapping_index) +
													sizeof(Momoku::NNUE::Weight::feature_dwconv_weight) +
													sizeof(Momoku::NNUE::Weight::feature_dwconv_bias) +
													sizeof(Momoku::NNUE::Weight::buckets);
					const std::array<uint32_t, 5> hdr{WeightMagic, ArchHash, 0x1u, BoardSize15Bit, 0u};
					std::vector<char> raw(sizeof(hdr) + PayloadBytes, 0);
					std::memcpy(raw.data(), hdr.data(), sizeof(hdr));
					const size_t maxDst = LZ4F_compressFrameBound(raw.size(), nullptr);
					std::vector<char> compressed(maxDst);
					const size_t compSize =
						LZ4F_compressFrame(compressed.data(), compressed.size(), raw.data(), raw.size(), nullptr);
					check(!LZ4F_isError(compSize), "T12-03: LZ4F_compressFrame failed for synthetic Mix9SVQ weight");
					std::ofstream wf(synthWeightPath, std::ios::binary);
					wf.write(compressed.data(), static_cast<std::streamsize>(compSize));
					check(wf.good(), "T12-03: failed writing synthetic Mix9SVQ weight");
				}
				std::string nErr;
				check(Nnue::load(synthWeightPath.string(), nErr, Rule::Freestyle) && Nnue::enabled(),
					  "T12-03: failed loading synthetic Mix9SVQ weight: " + nErr);
				{
					MainHistory mh{};
					CounterMoveHistory cmh{};
					ContinuationHistory c1{}, c2{};
					MovePicker polMp(P_main, posSeqB, &mh, &cmh, Square::NONE, &sp, /*depth=*/12, &c1, &c2,
									 /*wideRange=*/false);
					check(polMp.nextMove() != Square::NONE && polMp.hasPolicyScore(),
						  "T12-03 precondition: MovePicker at depth=12 with NNUE loaded must enable Policy scores");
					const Depth rNoPol = compute_lmr_reduction(12, 91, 2, false, 0, false, true, false, false, sp);
					const Depth rWithPol = compute_lmr_reduction(12, 91, 2, true, 0, false, true, false, false, sp);
					check(
						10 - rNoPol == 8 && std::max<Depth>(1, 10 - rWithPol) <= 6,
						"T12-03 precondition: Policy-LMR off (lmrDepth=8) vs on (lmrDepth<=6) must straddle dbDepth=6");
				}
				const auto nnueNlPath = dir / "t9_nnue_policy_nonpv_extra.db";
				Engine nnueEng(16ULL * 1024ULL * 1024ULL);
				nnueEng.set_on_update_no_moves([](const InfoShort&) {});
				nnueEng.set_on_update_full([](const InfoFull&) {});
				nnueEng.set_on_iter([](const InfoIteration&) {});
				nnueEng.set_on_bestmove([](const std::vector<RootMove>&) {});
				std::string nnDbErr;
				check(nnueEng.load_database(nnueNlPath, nnDbErr), "load t9_nnue_policy_nonpv_extra.db failed");
				check(nnueEng.set_options("DatabaseReadonly", 1), "set readonly=1 for T12-03 failed");
				for (Square sq : seqBWide) {
					std::vector<Square> blk = seqB;
					blk.push_back(sq);
					check(nnueEng.db_put(RULE_BOARD_SIZE, blk, blockRec, nnDbErr), "put T12-03 wide block failed");
				}
				Database::DBRecord depthGateRec{Database::LABEL_NONE, 500, 0, "depth6-gate"};
				depthGateRec.set_depth_bound(3, BOUND_LOWER); // db_ply_to_depth(3) == 6
				check(nnueEng.db_put(RULE_BOARD_SIZE, seqBDeepNl, depthGateRec, nnDbErr),
					  "put T12-03 depth6 gate failed");
				Database::DBRecord whiteReplyWin{Database::LABEL_WIN, -29990, 0, "white-reply-win"};
				whiteReplyWin.set_depth_bound(6, BOUND_EXACT);
				for (Square sq : genRootMove(make_pos(seqBDeepNl))) {
					std::vector<Square> replySeq = seqBDeepNl;
					replySeq.push_back(sq);
					check(nnueEng.db_put(RULE_BOARD_SIZE, replySeq, whiteReplyWin, nnDbErr),
						  "put T12-03 white reply win failed");
				}
				Position nnueProbePos(RULE_BOARD_SIZE, /*evalEnabled=*/false, Rule::Freestyle);
				for (Square sq : seqB)
					nnueProbePos.make_move(sq);
				bool nnueBlockSkipped = false;
				uint64_t nnueNodes = 0;
				const Value nnueNonPvVal =
					EngineTestAccess::run_nonpv_probe(nnueEng, nnueProbePos, /*depth=*/14, /*alpha=*/0, /*beta=*/1,
													  /*cutNode=*/true, nnueBlockSkipped, &nnueNodes);
				check(
					is_loss(nnueNonPvVal) && nnueBlockSkipped && nnueNodes > seqBWide.size() + 1,
					"T12-03: real NNUE-policy depth=12 NonPV move #91 must bypass Policy-LMR (lmrDepth=8 > dbDepth=6), "
					"expand seqB+(0,0), and return proven loss");
			}
		}

		// [R5-P1-02 & Sec 7.5 & Sec 7.6] Direct multi-worker reconciliation regression + real Threads=2 search.
		{
			Engine mtEngine(16ULL * 1024ULL * 1024ULL);
			std::vector<RootMove> mtResult;
			std::vector<InfoFull> mtPvs;
			mtEngine.set_on_update_no_moves([](const InfoShort&) {});
			mtEngine.set_on_update_full([&](const InfoFull& info) { mtPvs.push_back(info); });
			mtEngine.set_on_iter([](const InfoIteration&) {});
			mtEngine.set_on_bestmove([&](const std::vector<RootMove>& rms) { mtResult = rms; });
			check(mtEngine.set_options("Threads", 2), "set Threads=2 for reconcile_blocked_root_moves test failed");
			mtPvs.clear();
			EngineTestAccess::test_reconcile_blocked_workers(mtEngine, check);
			check(!mtPvs.empty() && mtPvs.back().score == VALUE_DRAW && !mtPvs.back().pv.empty() &&
					  mtPvs.back().pv.front() == Square(7, 7),
				  "Sec 7.6: same-move score-only reconciliation republish must emit VALUE_DRAW for (7,7)");

			const auto mtAllBlkPath = dir / "r6_mt_all_blocked.db";
			std::string mtErr;
			check(mtEngine.load_database(mtAllBlkPath, mtErr), "load r6_mt_all_blocked.db failed: " + mtErr);
			check(mtEngine.set_options("DatabaseReadonly", 1), "set readonly=1 for mt all-blocked test failed");
			check(mtEngine.set_options("swap1", 0), "set swap1=0 for mt all-blocked test failed");
			for (Square sq : genRootMove(make_pos({Square(7, 7)}))) {
				check(mtEngine.db_put(RULE_BOARD_SIZE, {Square(7, 7), sq}, blockRec, mtErr),
					  "put center child block failed");
			}
			// Consistent recursively all-blocked (7,7) at depth=6 (past IIRReduction=2): all 56 replies are
			// LABEL_BLOCKMOVE, so Threads=2 must normalize all workers to VALUE_DRAW with a 1-move PV.
			mtEngine.set_options("depth_limit", 6);
			mtPvs.clear();
			mtEngine.search_clear();
			mtEngine.go(RULE_BOARD_SIZE, {});
			mtEngine.wait_for_search_finished();
			check(!mtResult.empty() && mtResult.front().pv.size() == 1 && mtResult.front().pv.front() == Square(7, 7) &&
					  mtResult.front().score == VALUE_DRAW,
				  "real Threads=2 search on recursively all-blocked center root must finish with VALUE_DRAW and 1-move "
				  "PV");
			check(!mtPvs.empty() && mtPvs.back().score == VALUE_DRAW && mtPvs.back().pv.size() == 1 &&
					  mtPvs.back().pv.front() == Square(7, 7),
				  "real Threads=2 all-blocked search must publish final VALUE_DRAW 1-move PV");
		}

		// [R3-P1-01] Exact two-phase cross-mode TT contamination test (readonly -> writable WITHOUT ucinewgame):
		//   P = {7,7}, C = {7,7, 8,9}, L = {7,7, 8,9, 7,6} (LABEL_LOSE), A = {7,7, 7,6} (LABEL_DRAW),
		//   all other root moves of C = LABEL_BLOCKMOVE. Search C in readonly at depth 1, flip readonly->writable,
		//   search P at depth 1, save/close/reload -> P must NOT persist a fake determined label!
		const auto crossModePath = dir / "r3_cross_mode_tt.db";
		check(engine.save_database(err), "save r2_search.db before cross-mode test failed");
		check(engine.set_database_readonly(true, err), "set readonly=true failed");
		check(engine.load_database(crossModePath, err), "load r3_cross_mode_tt.db failed: " + err);
		const std::vector<Square> cmP{Square(7, 7)};
		const std::vector<Square> cmC{Square(7, 7), Square(8, 9)};
		const std::vector<Square> cmL{Square(7, 7), Square(8, 9), Square(7, 6)};
		const std::vector<Square> cmA{Square(7, 7), Square(7, 6)};
		check(engine.db_put(RULE_BOARD_SIZE, cmA, existingDraw, err), "db_put cmA draw failed");
		check(engine.db_put(RULE_BOARD_SIZE, cmL, loseA, err), "db_put cmL lose failed");
		for (Square sq : genRootMove(make_pos(cmC))) {
			if (sq == Square(7, 6))
				continue;
			std::vector<Square> cmBlk = cmC;
			cmBlk.push_back(sq);
			check(engine.db_put(RULE_BOARD_SIZE, cmBlk, blockRec, err), "db_put cmC block failed");
		}
		engine.set_options("depth_limit", 1);
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, cmC);
		engine.wait_for_search_finished();
		// Flip directly from readonly -> writable WITHOUT ucinewgame or db edits, then search P.
		check(engine.set_database_readonly(false, err), "flip readonly -> writable failed: " + err);
		engine.set_options("depth_limit", 1);
		engine.go(RULE_BOARD_SIZE, cmP);
		engine.wait_for_search_finished();
		check(engine.save_database(err), "save r3_cross_mode_tt.db failed: " + err);
		check(engine.close_database(err), "close r3_cross_mode_tt.db failed");
		Database::YXDBStorage reloadCross;
		check(reloadCross.open(crossModePath, true, 0, false, err), "reload r3_cross_mode_tt.db failed");
		Database::DBRecord reloadedP;
		check(!reloadCross.get(Database::construct_key(make_pos(cmP)), reloadedP) ||
				  !Database::is_determined_label(reloadedP.label),
			  "readonly block-skipped TT entry must never cross into writable search and persist fake mate on P");

		// [R3-P2-02] Direct analysis of a LABEL_BLOCKMOVE (x) or LABEL_FORCEMOVE (!) root in writable mode
		// must NOT overwrite the user's manual control label even when a child is LABEL_WIN!
		const auto manualProtPath = dir / "r3_manual_label_prot.db";
		check(engine.set_database_readonly(false, err), "set readonly=false for manual prot failed");
		check(engine.load_database(manualProtPath, err), "load r3_manual_label_prot.db failed");
		const std::vector<Square> mpR{Square(7, 7), Square(8, 9)};
		const std::vector<Square> mpWinChild{Square(7, 7), Square(8, 9), Square(7, 6)};
		Database::DBRecord mpWin{Database::LABEL_WIN, -29990, 0, "win-child"};
		mpWin.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, mpWinChild, mpWin, err), "db_put mpWinChild failed");
		for (Database::DBLabel manualLbl : {Database::LABEL_BLOCKMOVE, Database::LABEL_FORCEMOVE}) {
			Database::DBRecord mRec{manualLbl, 0, 0, "manual-keep"};
			mRec.set_depth_bound(4, BOUND_EXACT);
			check(engine.db_put(RULE_BOARD_SIZE, mpR, mRec, err), "db_put manual label failed");
			engine.set_options("depth_limit", 1);
			engine.search_clear();
			engine.go(RULE_BOARD_SIZE, mpR);
			engine.wait_for_search_finished();
			check(engine.save_database(err), "save manual prot DB failed");
			Database::YXDBStorage reloadManual;
			check(reloadManual.open(manualProtPath, true, 0, false, err), "reload manual prot DB failed");
			Database::DBRecord gotManual;
			check(reloadManual.get(Database::construct_key(make_pos(mpR)), gotManual) &&
					  Database::normalize_label(gotManual.label) == manualLbl,
				  "writable search at root must never overwrite user manual LABEL_BLOCKMOVE/LABEL_FORCEMOVE");
		}
		check(engine.close_database(err), "close r3_manual_label_prot.db failed");
		check(engine.load_database(r2Path, err), "reattach r2_search.db for rw switch test failed");

		// [R2-P2-05] Switching DatabaseReadonly 0 -> 1 must flush dirty edits to disk (not silently drop them),
		// and a flush failure on 0 -> 1 must keep DatabaseReadonly == 0.
		const auto rwSwitchPath = dir / "rw_switch.db";
		check(engine.save_database(err), "save r2_search.db failed");
		check(engine.set_options("DatabaseReadonly", 0), "ensure readonly=0 failed");
		check(engine.load_database(rwSwitchPath, err), "load rw_switch.db failed: " + err);
		Database::DBRecord autoRec{Database::LABEL_NONE, 321, 0, "auto-flush-check"};
		autoRec.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, autoRec, err), "db_put autoRec failed");
		check(engine.get_database()->is_dirty(), "rw_switch.db must be dirty before readonly switch");
		check(engine.set_database_readonly(true, err), "0 -> 1 readonly transition flush failed: " + err);
		check(!engine.get_database()->is_dirty() && std::filesystem::exists(rwSwitchPath),
			  "0 -> 1 readonly transition must flush dirty DB to disk");
		check(engine.close_database(err), "close rw_switch.db failed");
		Database::YXDBStorage verifySwitched;
		check(verifySwitched.open(rwSwitchPath, true, 0, false, err), "reopen rw_switch.db failed");
		Database::DBRecord verifyRec;
		check(verifySwitched.get(Database::construct_key(make_pos({Square(7, 7)})), verifyRec) &&
				  verifyRec.value == 321,
			  "flushed record on 0 -> 1 readonly switch must persist after reload");

		// Failed flush on 0 -> 1 transition must return false and retain writable mode (DatabaseReadonly == 0).
		const auto blockedSwitchPath = dir / "blocked_switch.db";
		check(engine.set_database_readonly(false, err), "set readonly=false failed");
		check(engine.load_database(blockedSwitchPath, err), "load blocked_switch.db failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, autoRec, err), "db_put blocked_switch failed");
		std::filesystem::create_directory(blockedSwitchPath, ec);
		check(!engine.set_database_readonly(true, err) && !err.empty(),
			  "0 -> 1 transition must fail when target path cannot be flushed");
		check(engine.get_options()["DatabaseReadonly"] == 0,
			  "failed 0 -> 1 flush must keep DatabaseReadonly == 0 so data is not lost");
		std::filesystem::remove(blockedSwitchPath, ec);
		check(engine.set_database_readonly(true, err), "retry 0 -> 1 transition must succeed after unblocking");
		check(engine.close_database(err), "close blocked_switch.db failed");

		// [R2-P1-04] Shallow dbWinMove (depth 3) must beat DatabaseBookMinDepth=16 normal LABEL_NONE child (depth 20).
		const auto bookWinPath = dir / "book_vs_win.db";
		check(engine.load_database(bookWinPath, err), "load book_vs_win.db failed: " + err);
		const std::vector<Square> bwRoot{Square(7, 7), Square(8, 8)};
		Database::DBRecord bwRootRec{Database::LABEL_NONE, 100, 0, "root"};
		bwRootRec.set_depth_bound(20, BOUND_EXACT);
		Database::DBRecord normalBookChild{Database::LABEL_NONE, -100, 0, "normal-book"};
		normalBookChild.set_depth_bound(20, BOUND_EXACT);
		Database::DBRecord shallowWinChild{Database::LABEL_WIN, -29990, 0, "shallow-win"};
		shallowWinChild.set_depth_bound(3, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, bwRoot, bwRootRec, err), "db_put bwRootRec failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(7, 6)}, normalBookChild, err),
			  "db_put normalBookChild failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, shallowWinChild, err),
			  "db_put shallowWinChild failed");
		check(engine.set_options("DatabaseBookMinDepth", 16), "set bookMinDepth=16 failed");
		engine.set_options("depth_limit", 4);
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, bwRoot);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == Square(2, 2) && is_win(lastResult.front().score),
			  "instant DatabaseBookMinDepth return must not override already-identified shallow dbWinMove (2,2)");
		check(engine.set_options("DatabaseBookMinDepth", 0), "restore bookMinDepth=0 failed");
		check(engine.close_database(err), "close book_vs_win.db failed");
	}

	std::filesystem::remove_all(dir, ec);
}

void test_multirule_swap1_and_zero_overhead() {
	std::error_code ec;
	const auto dir = unique_temp_dir("multirule");

	// 1. Multi-rule isolation, per-rule max_stones(), and [P3-01 / T07] max_stones drop on del().
	{
		const auto multiPath = dir / "multi_rule.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([](const InfoFull&) {});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		std::string err;
		check(engine.load_database(multiPath, err), "load multi_rule.db failed: " + err);

		Database::DBRecord fsRec{Database::LABEL_NONE, -300, 0, "fs"};
		fsRec.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord fsDeep{Database::LABEL_FORCEMOVE, -50, 0, "fs-force"};
		fsDeep.set_depth_bound(8, BOUND_EXACT);
		Database::DBRecord stdRec{Database::LABEL_NONE, -120, 0, "std"};
		stdRec.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord rjRec{Database::LABEL_NONE, -40, 0, "renju"};
		rjRec.set_depth_bound(14, BOUND_EXACT);

		check(engine.set_rule(Rule::Freestyle, err), "set Freestyle failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, fsRec, err), "db_put fsRec failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, fsDeep, err),
			  "db_put fsDeep failed");

		check(engine.set_rule(Rule::Standard, err), "set Standard failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, stdRec, err), "db_put stdRec failed");

		check(engine.set_rule(Rule::Renju, err), "set Renju failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, rjRec, err), "db_put rjRec failed");

		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 3, "Freestyle max_stones must be 3");
		check(engine.get_database()->max_stones(Database::Rule::STANDARD) == 1, "Standard max_stones must be 1");
		check(engine.get_database()->max_stones(Database::Rule::RENJU) == 1, "Renju max_stones must be 1");

		check(engine.save_database(err), "save multi_rule.db failed: " + err);
		check(engine.close_database(err), "close multi_rule.db failed: " + err);
		check(engine.load_database(multiPath, err), "reload multi_rule.db failed: " + err);
		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 3,
			  "reloaded Freestyle max_stones must be 3");
		check(engine.get_database()->max_stones(Database::Rule::STANDARD) == 1,
			  "reloaded Standard max_stones must be 1");
		check(engine.get_database()->max_stones(Database::Rule::RENJU) == 1, "reloaded Renju max_stones must be 1");

		// [P3-01 / T07] Deleting the deepest Freestyle record must drop Freestyle max_stones 3 -> 1
		// and deleting the last Standard record must drop Standard max_stones 1 -> 0.
		bool existed = false;
		check(engine.set_rule(Rule::Freestyle, err), "switch Freestyle for del failed");
		check(engine.db_del(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, existed, err) && existed,
			  "db_del fsDeep failed");
		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 1 &&
				  engine.get_database()->max_stones() == 1,
			  "deleting deepest Freestyle record must recompute per-rule and global max_stones to 1");
		// Restore fsDeep for cross-rule isolation check below.
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, fsDeep, err),
			  "restore fsDeep failed");

		Database::DBRecord out;
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == -300 && out.text == "fs",
			  "Freestyle record mismatch after reload");
		check(engine.set_rule(Rule::Standard, err), "switch Standard failed");
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == -120 && out.text == "std",
			  "Standard record mismatch after reload");
		// Standard search at {7,7, 8,8} must NOT see Freestyle's LABEL_FORCEMOVE at (2,2).
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(2, 2),
			  "Standard search must not observe Freestyle LABEL_FORCEMOVE");
		check(engine.db_del(RULE_BOARD_SIZE, {Square(7, 7)}, existed, err) && existed, "db_del stdRec failed");
		check(engine.get_database()->max_stones(Database::Rule::STANDARD) == 0,
			  "deleting all Standard records must drop Standard max_stones to 0");

		check(engine.set_rule(Rule::Renju, err), "switch Renju failed");
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == -40 && out.text == "renju",
			  "Renju record mismatch after reload");

		// 2. [T06] Renju forbidden-move safety across ALL THREE DB root paths:
		//    (a) LABEL_FORCEMOVE, (b) LABEL_WIN, and (c) DatabaseBookMinDepth instant book.
		const std::vector<Square> renjuOverlineSeq{
			Square(5, 7), Square(7, 5),	 Square(6, 7),	Square(0, 1),  Square(7, 7), Square(0, 3),
			Square(9, 7), Square(14, 0), Square(10, 7), Square(14, 2), Square(7, 6), Square(14, 4),
			Square(7, 8), Square(0, 6),	 Square(7, 9),	Square(0, 8),
		};
		std::vector<Square> illegalForce = renjuOverlineSeq;
		illegalForce.emplace_back(8, 7); // Overline (6-in-a-row): forbidden for Renju Black
		Database::DBRecord badForce{Database::LABEL_FORCEMOVE, -500, 0, "illegal-overline"};
		badForce.set_depth_bound(20, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, illegalForce, badForce, err), "db_put Renju forbidden force failed");
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, renjuOverlineSeq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == Square(7, 10),
			  "Renju Black must reject forbidden DB LABEL_FORCEMOVE (8,7) and play exact-5 (7,10)");

		// Non-T5 Renju position where (8,7) is forbidden overline: test LABEL_FORCEMOVE, LABEL_WIN, and bookMinDepth.
		const std::vector<Square> renjuNoT5Seq{Square(5, 7), Square(0, 0), Square(6, 7),  Square(0, 1),	 Square(7, 7),
											   Square(0, 2), Square(9, 7), Square(14, 0), Square(10, 7), Square(14, 1)};
		std::vector<Square> illegalNoT5 = renjuNoT5Seq;
		illegalNoT5.emplace_back(8, 7);

		// (a) LABEL_FORCEMOVE on forbidden square
		check(engine.db_put(RULE_BOARD_SIZE, illegalNoT5, badForce, err), "db_put Renju no-T5 forbidden force failed");
		engine.go(RULE_BOARD_SIZE, renjuNoT5Seq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(8, 7),
			  "Renju Black must never play forbidden DB LABEL_FORCEMOVE (8,7)");

		// (b) LABEL_WIN on forbidden square
		Database::DBRecord badWin{Database::LABEL_WIN, -29990, 0, "illegal-win"};
		badWin.set_depth_bound(20, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, illegalNoT5, badWin, err), "db_put Renju forbidden win failed");
		engine.go(RULE_BOARD_SIZE, renjuNoT5Seq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(8, 7),
			  "Renju Black must never promote forbidden DB LABEL_WIN (8,7)");

		// (c) Deep exact DatabaseBookMinDepth instant book pointing to forbidden square
		Database::DBRecord rootBook{Database::LABEL_NONE, 400, 0, ""};
		rootBook.set_depth_bound(20, BOUND_EXACT);
		Database::DBRecord badBookChild{Database::LABEL_NONE, -400, 0, ""};
		badBookChild.set_depth_bound(20, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, renjuNoT5Seq, rootBook, err), "db_put Renju rootBook failed");
		check(engine.db_put(RULE_BOARD_SIZE, illegalNoT5, badBookChild, err), "db_put Renju badBookChild failed");
		check(engine.set_options("DatabaseBookMinDepth", 16), "set bookMinDepth=16 failed");
		engine.go(RULE_BOARD_SIZE, renjuNoT5Seq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(8, 7),
			  "Renju Black must never play forbidden square via DatabaseBookMinDepth instant book");
		check(engine.set_options("DatabaseBookMinDepth", 0), "restore bookMinDepth=0 failed");

		check(engine.close_database(err), "close multi_rule.db failed");
	}

	// 3. Zero-overhead post-max_stones NFC + ply-1 `go swapable` direct DB evaluation.
	{
		const auto swapDbPath = dir / "swap1_only.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([](const InfoFull&) {});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		const std::vector<Square> midSeq{Square(7, 7), Square(8, 8), Square(6, 7)};
		engine.set_options("depth_limit", 6);
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, midSeq);
		engine.wait_for_search_finished();
		const uint64_t baseNodes = engine.nodes_searched();
		const Square baseMove = lastResult.front().pv.front();
		const Value baseScore = lastResult.front().score;

		std::string err;
		check(engine.load_database(swapDbPath, err), "load swap1_only.db failed: " + err);
		Database::DBRecord ply1Neg{Database::LABEL_NONE, -250, 0, "black-adv"};
		ply1Neg.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord ply1Pos{Database::LABEL_NONE, 250, 0, "white-adv"};
		ply1Pos.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord ply1LowerNeg{Database::LABEL_NONE, -250, 0, "lower-neg"};
		ply1LowerNeg.set_depth_bound(14, BOUND_LOWER);
		Database::DBRecord ply1Win{Database::LABEL_WIN, -29990, 0, "black-win"};
		ply1Win.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, ply1Neg, err), "db_put ply1Neg failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, ply1Pos, err), "db_put ply1Pos failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(6, 6)}, ply1LowerNeg, err), "db_put ply1LowerNeg failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(5, 5)}, ply1Win, err), "db_put ply1Win failed");
		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 1, "1-ply DB must have max_stones == 1");
		check(engine.set_options("DatabaseReadonly", 1), "set readonly=1 failed");

		// Search at ply 3 (> max_stones == 1): must be bit-identical to unloaded engine.
		engine.search_clear();
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, midSeq);
		engine.wait_for_search_finished();
		check(engine.nodes_searched() == baseNodes && lastResult.front().pv.front() == baseMove &&
				  lastResult.front().score == baseScore,
			  "readonly search past max_stones(rule) must be bit-identical to unloaded search");

		// 4. Ply-1 `go swapable` direct DB evaluation.
		engine.set_options("swapable", 1);
		engine.set_options("depth_limit", 4);

		// 4a. Exact negative DB record -> instant swap with 0 search nodes.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().swap && engine.nodes_searched() == 0 &&
				  lastResult.front().score == -250,
			  "exact negative ply-1 DB record must trigger instant bestmove swap at 0 nodes");

		// 4b. LABEL_WIN on ply-1 position -> instant swap with 0 search nodes.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(5, 5)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().swap && engine.nodes_searched() == 0,
			  "LABEL_WIN ply-1 DB record must trigger instant bestmove swap at 0 nodes");

		// 4c. BOUND_LOWER negative record does NOT prove White < 0 -> must NOT instant-swap at 0 nodes.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(6, 6)});
		engine.wait_for_search_finished();
		check(engine.nodes_searched() > 0, "BOUND_LOWER negative ply-1 record must not instant-swap without search");

		// 4d. Exact positive DB record -> White keeps (no swap) and searches for 2nd move.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(0, 0)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && !lastResult.front().swap && lastResult.front().pv.front() != Square::NONE &&
				  engine.nodes_searched() > 0,
			  "exact positive 1-ply DB record must keep and search for best 2nd move");

		// 4e. Deep positive DB record overrides shallower negative search score (dbKeepSwap1).
		Database::DBRecord deepPosOnCenter{Database::LABEL_NONE, 25, 0, "deep-keep"};
		deepPosOnCenter.set_depth_bound(16, BOUND_EXACT); // 32 half-ply > depth_limit=2
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, deepPosOnCenter, err), "db_put deepPosOnCenter failed");
		engine.search_clear();
		engine.set_options("depth_limit", 2);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && !lastResult.front().swap,
			  "deeper positive DB record must prevent shallower negative search from wrongly swapping");

		// 4f. 2-ply Swap1 DB with DatabaseBookMinDepth > 0 plays verified refutation immediately without swapping.
		Database::DBRecord refutationChild{Database::LABEL_NONE, -250, 0, "refute-0,0"};
		refutationChild.set_depth_bound(14, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(0, 0), Square(7, 7)}, refutationChild, err),
			  "db_put refutationChild failed");
		check(engine.set_options("DatabaseBookMinDepth", 10), "set DatabaseBookMinDepth=10 failed");
		engine.search_clear();
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, {Square(0, 0)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && !lastResult.front().swap && lastResult.front().pv.front() == Square(7, 7) &&
				  engine.nodes_searched() == 0,
			  "2-ply Swap1 DB with DatabaseBookMinDepth must immediately play verified refutation without swapping");

		check(engine.set_options("DatabaseBookMinDepth", 0), "restore DatabaseBookMinDepth=0 failed");
		check(engine.set_options("swapable", 0), "restore swapable=0 failed");
		check(engine.close_database(err), "close swap1_only.db failed");
	}

	std::filesystem::remove_all(dir, ec);
}

void run_test(const char* name, const std::function<void()>& fn) {
	std::cout << "[ RUN      ] " << name << '\n';
	fn();
	std::cout << "[       OK ] " << name << '\n';
}

} // namespace

int main() {
	try {
		run_test("d4_symmetry_and_move_order_canonicalization", test_d4_symmetry_and_move_order_canonicalization);
		run_test("value_depth_and_overwrite_contracts", test_value_depth_and_overwrite_contracts);
		run_test("yxdb_roundtrip_raw_and_lz4_and_backups", test_yxdb_roundtrip_raw_and_lz4_and_backups);
		run_test("engine_search_integration_and_autorecord", test_engine_search_integration_and_autorecord);
		run_test("pr45_review_regressions", test_pr45_review_regressions);
		run_test("multirule_swap1_and_zero_overhead", test_multirule_swap1_and_zero_overhead);
	} catch (const std::exception& e) {
		std::cerr << "[  FAILED  ] " << e.what() << '\n';
		return 1;
	}
	std::cout << "[  PASSED  ] database verification\n";
	return 0;
}
