// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.
//
// Momoku is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3 of the License.
//
// Momoku is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Momoku. If not, see <https://www.gnu.org/licenses/>.

#ifndef SEARCH
#define SEARCH

#include "common.h"
#include "database.h"
#include "history.h"
#include "move.h"
#include "position.h"
#include "search_params.h"
#include "time_management.h"

#include <array>
#include <atomic>
#include <climits>
#include <functional>
#include <map>

enum NType { NonPV, PV, Root };

class TranspositionTable;
struct TTWriter;
class ThreadPool;
class Options;

struct DBProbeState {
	Database::DBSearchRecord record{};
	Value value = VALUE_NONE;
	Bound bound = BOUND_NONE;
	Bound labelBound = BOUND_NONE;
	bool hit = false;
};

constexpr int threadNum = 1;

// Keep per-ply search state compact (24 B vs 1,032 B previously) by storing
// per-ply PV buffers in a separate caller-owned table (`pvTable`). Keeping
// `ss - 2 .. ss + 1` within two cache lines avoids cache thrashing across deep
// forced-four chains and regular alpha-beta recursion.
struct Stack {
	Square* pv = nullptr;
	Value staticEval;
	Square excludedMove = Square::NONE;
	int16_t ply;
	int16_t dbValueDepth = INT16_MIN;
	FType moveFT[2];
	bool ttPv;
	uint8_t dbFlags = 0; // bit 0: child DB written, bit 1: LABEL_BLOCKMOVE skipped, bit 2: DB-derived mate

	static constexpr uint8_t DB_FLAG_CHILD_WRITTEN = 1u << 0;
	static constexpr uint8_t DB_FLAG_BLOCK_SKIPPED = 1u << 1;
	static constexpr uint8_t DB_FLAG_SYNTHETIC_MATE = 1u << 2;

	bool db_child_written() const {
		return (dbFlags & DB_FLAG_CHILD_WRITTEN) != 0;
	}
	void set_db_child_written(bool v) {
		dbFlags = v ? static_cast<uint8_t>(dbFlags | DB_FLAG_CHILD_WRITTEN)
					: static_cast<uint8_t>(dbFlags & ~DB_FLAG_CHILD_WRITTEN);
	}
	bool db_block_skipped() const {
		return (dbFlags & DB_FLAG_BLOCK_SKIPPED) != 0;
	}
	void set_db_block_skipped(bool v) {
		dbFlags = v ? static_cast<uint8_t>(dbFlags | DB_FLAG_BLOCK_SKIPPED)
					: static_cast<uint8_t>(dbFlags & ~DB_FLAG_BLOCK_SKIPPED);
	}
	bool db_synthetic_mate() const {
		return (dbFlags & DB_FLAG_SYNTHETIC_MATE) != 0;
	}
	void set_db_synthetic_mate(bool v) {
		dbFlags = v ? static_cast<uint8_t>(dbFlags | DB_FLAG_SYNTHETIC_MATE)
					: static_cast<uint8_t>(dbFlags & ~DB_FLAG_SYNTHETIC_MATE);
	}
};
static_assert(sizeof(Stack) <= 24, "Keep Stack compact so adjacent search plies share cache lines");

// RootMove struct is used for moves at the root of the tree. For each root move
// we store a score and a PV (really a refutation in the case of moves which
// fail low). Score is normally set at -VALUE_INFINITE for all non-pv moves.
struct RootMove {
	uint64_t effort = 0;
	Value score = -VALUE_INFINITE;
	Value previousScore = -VALUE_INFINITE;
	Value averageScore = -VALUE_INFINITE;
	int64_t meanSquaredScore = -int64_t(VALUE_INFINITE) * VALUE_INFINITE;
	Value uciScore = -VALUE_INFINITE;
	bool scoreLowerbound = false;
	bool scoreUpperbound = false;
	bool swap = false;
	bool dbBlocked = false;
	bool dbVisited = false;
	bool dbCompleted = false;
	bool dbWinRefuted = false;
	bool dbSyntheticScore = false;
	uint8_t dbTier = 1; // 3 = LABEL_WIN, 2 = evaluated/draw, 1 = unknown (default), 0 = LABEL_LOSE
	int selDepth = 0;
	std::vector<Square> pv;

	explicit RootMove(Square sq) : pv(1, sq) {}
	bool operator==(const Square& m) const {
		return pv[0] == m;
	}
	// Sort unblocked moves ahead of DB-blocked moves, then descending by score / previousScore.
	bool operator<(const RootMove& m) const {
		if (dbBlocked != m.dbBlocked)
			return !dbBlocked;
		return m.score != score ? m.score < score : m.previousScore < previousScore;
	}
};

// LimitsType struct stores information sent by the caller about the analysis required.
struct LimitsType {
	std::vector<Square> searchmoves;
	TimePoint time[2], inc[2], startTime, movetime;
	size_t nodes;
	int depth;
	bool swap1;
	bool swapable;

	// Initialize every counter explicitly.
	LimitsType() {
		startTime = time[P1] = time[P2] = inc[P1] = inc[P2] = movetime = TimePoint(0);
		nodes = 0;
		depth = 0;
		swap1 = false;
		swapable = false;
	}

	bool use_time_management() const {
		return time[P1] || time[P2];
	}
};

struct SharedState {
	const Options& options;
	ThreadPool& threads;
	TranspositionTable& tt;
	Database::YXDBStorage* db = nullptr;

	SharedState(const Options& options, ThreadPool& threads, TranspositionTable& tt,
				Database::YXDBStorage* db = nullptr)
		: options(options), threads(threads), tt(tt), db(db) {}
};

struct InfoShort {
	int depth;
	Value score;
};

struct InfoFull : InfoShort {
	int selDepth;
	size_t multiPV;
	std::string_view bound;
	size_t timeMs;
	size_t nodes;
	size_t nps;
	std::vector<Square> pv;
};

struct InfoIteration {
	int depth;
	Square currmove;
	size_t currmovenumber;
};

class Worker;

class ISearchManager {
  public:
	virtual ~ISearchManager() {}
	virtual void check_time(Worker&) = 0;
};

// SearchManager manages the search from the main thread. It is responsible for
// keeping track of the time, and storing data strictly related to the main thread.
class SearchManager final : public ISearchManager {
  public:
	using UpdateShort = std::function<void(const InfoShort&)>;
	using UpdateFull = std::function<void(const InfoFull&)>;
	using UpdateIter = std::function<void(const InfoIteration&)>;
	using UpdateBestmove = std::function<void(const std::vector<RootMove>&)>;

	struct UpdateContext {
		UpdateShort onUpdateNoMoves;
		UpdateFull onUpdateFull;
		UpdateIter onIter;
		UpdateBestmove onBestmove;
	};

	TimeManagement tm;
	int callsCnt;

	Value bestPreviousScore;
	Value bestPreviousAverageScore;
	Piece bestPreviousSide = Empty;
	double previousTimeReduction = 1.0;
	std::vector<Square> previousRootMoves;

	size_t id;

	const UpdateContext& updates;

	SearchManager(const UpdateContext& updateContext) : updates(updateContext) {}

	void check_time(Worker& worker) override;

	void pv(const Worker& worker, const ThreadPool& threads, const TranspositionTable& tt, Depth depth,
			size_t maxMultiPV = 0) const;
};

class NullSearchManager : public ISearchManager {
  public:
	void check_time(Worker&) override {}
};

class Worker {

	Depth pick_next_depth(int lastDepth);

	void iterative_deepening();

	// This is the main search function, for both PV and non-PV nodes
	Value search(NType, Position&, Stack*, Value, Value, Depth, bool cutNode);

	// Out-of-line database helpers so the hot search() frame stays small and trivial when no DB is active.
	bool probe_database_qsearch(NType NT, Position& pos, Stack* ss, Value alpha, Value beta, Value& outValue);
	bool probe_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Value alpha, Value beta, Depth depth,
							 Depth ttDepth, Key posKey, TTWriter& ttWriter, DBProbeState& db, Value& cutValue);
	void collect_db_fallback_moves(const Position& pos, Square ttMove, Square excludedMove,
								   std::vector<Square>& out) const;
	void write_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Depth depth, Value bestValue,
							 Bound bound, Square excludedMove, bool partialSearch, const DBProbeState& db);
	void adjust_pv_database_value(bool PvNode, Value alpha, Value beta, Depth depth, Square bestMove, Stack* ss,
								  const DBProbeState& db, Value& bestValue, Bound& bound) const;

	// This is the qsearch function, which is called by the main search
	Value qsearch(NType, Position&, Stack*, Value, Value);

	// Pointer to the search manager, only allowed to be called by the main thread
	SearchManager* main_manager() const {
		assert(threadIdx == 0);
		return static_cast<SearchManager*>(manager.get());
	}

	TimePoint elapsed_time() const;

	LimitsType limits;

	size_t pvIdx = 0, pvLast = 0;
	std::atomic<uint64_t> nodes, bestMoveChanges;
	uint64_t qnodes = 0;
	int selDepth;

	SearchParams params;
	Position rootPos;
	std::vector<RootMove> rootMoves;
	Depth rootDepth = 0;
	std::atomic<Depth> completedDepth{0};
	Value completedRootScore = VALUE_NONE;
	bool rolledBackBestPv = false;
	bool iterSingularRoot = false;
	bool rootAllBlockedByDb = false;
	bool rootFilteredByDb = false;
	bool rootHasDbFallbackMoves = false;
	bool dbSearchActive = false;
	uint16_t dbMaxStones = 0;
	size_t activeMultiPV = 0;
	Value rootDelta;

	size_t threadIdx;

	// Reductions lookup table initialized at startup
	// std::array<int, MAX_PLY + 10> reductions;  // [depth or moveNumber]

	// The main thread has a SearchManager, the others have a NullSearchManager
	std::unique_ptr<ISearchManager> manager;

	const Options& options;
	ThreadPool& threads;
	TranspositionTable& tt;

	friend class ThreadPool;
	friend class SearchManager;
	friend class EngineTestAccess;
	friend void reconcile_blocked_root_moves(const std::vector<Worker*>& workers);

  public:
	Worker(SharedState&, std::unique_ptr<ISearchManager>, size_t);

	// Called at instantiation to initialize reductions tables.
	// Reset histories, usually before a new game.
	void clear();

	// Called when the program receives the UCI 'go' command.
	// It searches from the root position and outputs the "bestmove".
	void start_searching();

	bool is_mainthread() const {
		return threadIdx == 0;
	}

	MainHistory mainHistory;
	CounterMoveHistory counterMoveHistory;
	ContinuationHistory cont1History;
	ContinuationHistory cont2History;
	Database::DBClient dbClient;
	Database::SearchConfig dbConfig;
};

Depth compute_lmr_reduction(Depth depth, int moveCount, Depth baseReduction, bool applyPolicyLmr, int moveScore,
							bool ttPv, bool cutNode, bool improving, bool givesThreat, const SearchParams& params);

bool should_apply_policy_lmr(bool moveFromPicker, bool mpHasPolicyScore, Depth depth, int moveCount, bool rootNode,
							 int opT5, Depth newDepth);

Depth compute_lmr_research_depth(Depth newDepth, Value value, Value bestValue);

struct SingularDecision {
	Depth extension = 0;
	bool multiCut = false;
};

SingularDecision compute_singular_decision(Value singularValue, Value singularBeta, Value ttValue, Value beta,
										   bool pvNode, bool allowDoubleExt);

int compute_rfp_margin(Depth depth, bool improving, bool hasTtMove, int nnuePruning, int futilityScale,
					   const SearchParams& params);

struct PreviousSearchContext {
	Value previousScore = VALUE_INFINITE;
	Value previousAverageScore = VALUE_INFINITE;
	double previousTimeReduction = 1.0;
};

PreviousSearchContext resolve_previous_search_context(const Position& currentPos,
													  const std::vector<Square>& previousMoves, Piece previousSide,
													  Value previousScore, Value previousAverageScore,
													  double previousTimeReduction);

bool can_tt_cutoff(bool pvNode, Depth ttDepth, Depth depth, Value ttValue, Value beta, Bound ttBound);

Square select_search_tt_move(bool rootNode, Depth completedDepth, size_t pvIdx, size_t pvLast, bool ttHit,
							 Square probedTtMove, const std::vector<RootMove>& rootMoves);

bool should_stop_singular_root(bool clockOnlyMode, size_t multiPV, size_t rootMoveCount, Depth doneDepth,
							   Depth firstSingularDepth, Value bestScore);

void complete_pv_from_tt(const Position& rootPos, const TranspositionTable& tt, std::vector<Square>& pv);

struct CompletedBestRootState {
	std::vector<Square> pv{Square::NONE};
	Value score = -VALUE_INFINITE;
	Value uciScore = -VALUE_INFINITE;
	Value averageScore = -VALUE_INFINITE;
	int selDepth = 0;
	bool scoreLowerbound = false;
	bool scoreUpperbound = false;
	bool dbSyntheticScore = false;
};

bool reconcile_iteration_best_pv(std::vector<RootMove>& rootMoves, bool abortedSearch, bool searchStopped,
								 int rootDepth, CompletedBestRootState& lastBest, int& lastBestMoveDepth);

void reconcile_blocked_root_moves(const std::vector<Worker*>& workers);

bool should_republish_reconciled_root_pv(bool isMainBestThread, Square preBest, Value preScore, size_t preMultiPV,
										 const std::vector<RootMove>& postRootMoves, size_t postMultiPV);

#endif
