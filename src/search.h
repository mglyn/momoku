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

struct Stack {
	int ply;
	// Each search ply owns its PV buffer; recursive callers may safely read a
	// child's line after the child search returns.
	std::array<Square, MAX_PLY + 1> pvStorage{};
	Square* pv = nullptr;
	Value staticEval;
	bool ttPv;
	Square excludedMove = Square::NONE;
	bool dbChildWritten = false;
	int dbValueDepth = INT16_MIN;
	FType moveFT[2];
};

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
	int selDepth = 0;
	std::vector<Square> pv;

	explicit RootMove(Square sq) : pv(1, sq) {}
	bool operator==(const Square& m) const {
		return pv[0] == m;
	}
	// Sort in descending order
	bool operator<(const RootMove& m) const {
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

	size_t id;

	const UpdateContext& updates;

	SearchManager(const UpdateContext& updateContext) : updates(updateContext) {}

	void check_time(Worker& worker) override;

	void pv(const Worker& worker, const ThreadPool& threads, const TranspositionTable& tt, Depth depth) const;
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

	// Out-of-line database helpers so the hot search() frame stays small and trivial when no DB is attached.
	bool probe_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Value alpha, Value beta, Depth depth,
							 Key posKey, TTWriter& ttWriter, DBProbeState& db, Value& cutValue);
	void write_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Depth depth, Value bestValue,
							 Bound bound, Square excludedMove, const DBProbeState& db);
	void adjust_pv_database_value(Value alpha, Value beta, Depth depth, Square bestMove, Stack* ss,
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

	size_t pvIdx, pvLast;
	std::atomic<uint64_t> nodes, bestMoveChanges;
	uint64_t qnodes = 0;
	int selDepth;

	SearchParams params;
	Position rootPos;
	std::vector<RootMove> rootMoves;
	Depth rootDepth, completedDepth;
	Value completedRootScore = VALUE_NONE;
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
	Database::DBClient dbClient;
	Database::SearchConfig dbConfig;
};

Depth compute_lmr_reduction(Depth depth, int moveCount, Depth baseReduction, bool applyPolicyLmr, int moveScore,
							bool ttPv, bool cutNode, bool improving, bool givesThreat, const SearchParams& params);

Depth compute_lmr_research_depth(Depth newDepth, Value value, Value bestValue);

struct SingularDecision {
	Depth extension = 0;
	bool multiCut = false;
};

SingularDecision compute_singular_decision(Value singularValue, Value singularBeta, Value ttValue, Value beta,
										   bool pvNode, bool allowDoubleExt);

int compute_rfp_margin(Depth depth, bool improving, bool hasTtMove, int nnuePruning, int futilityScale,
					   const SearchParams& params);

bool can_tt_cutoff(bool pvNode, Depth ttDepth, Depth depth, Value ttValue, Value beta, Bound ttBound);

#endif
