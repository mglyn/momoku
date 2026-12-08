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

#include "search.h"
#include "engine.h"
#include "nnue.h"
#include "opening.h"
#include "threads.h"
#include "tt.h"

#include <cmath>

static constexpr int checkMate(const Stack* ss, const Position& pos) {
	Piece us = pos.side_to_move(), op = ~us;
	const StateInfo& st = pos.st();

	if ((ss - 1)->moveFT[op] == T5)
		return mated_in(ss->ply - 1);

	if (st.cntT[T5][us])
		return mate_in(ss->ply);

	int op5 = st.cntT[T5][op];
	if (op5)
		return op5 > 1 ? mated_in(ss->ply + 1) : 0;

	if (st.cntT[TH4][us])
		return mate_in(ss->ply + 2);

	// Each square counts only under its strongest threat type.
	if ((st.cntT[TDH3][us] || st.cntT[T4H3][us]) && !st.cntT[T4][op] && !st.cntT[T4H3][op] && !st.cntT[TH4][op]) {
		return mate_in(ss->ply + 4);
	}

	return VALUE_ZERO;
}

static int staticEval(const Position& pos, const SearchParams& params) {
	if (Nnue::enabled())
		return std::clamp(int(Nnue::evaluate(pos) * params.nnueValueScale / 100), -VALUE_MATE_IN_MAX_PLY + 1,
						  VALUE_MATE_IN_MAX_PLY - 1);
	Piece us = pos.side_to_move();
	const StateInfo& st = pos.st();
	const int evalP1 = (st.valueP1 + pos.prevst().valueP1) / 2;

	if (evalP1 == 0)
		return 1;
	return us == P1 ? evalP1 : -evalP1;
}

static constexpr int statBonus(Depth d, const SearchParams& params) {
	return std::clamp(params.historyBonusQuad * d * d + params.historyBonusLin * d - params.historyBonusBias, 0, 9000);
}

namespace {

const std::array<float, 256>& lmr_log_table() {
	static const std::array<float, 256> table = [] {
		std::array<float, 256> t{};
		for (int i = 1; i < 256; ++i)
			t[i] = std::log(static_cast<float>(i));
		return t;
	}();
	return table;
}

} // namespace

Depth compute_lmr_reduction(Depth depth, int moveCount, Depth baseReduction, bool applyPolicyLmr, int moveScore,
							bool ttPv, bool cutNode, bool improving, bool givesThreat, const SearchParams& params) {
	if (!applyPolicyLmr || params.policyLmrMax <= 0)
		return baseReduction;
	const auto& logTbl = lmr_log_table();
	const float logD = std::max(0.0f, logTbl[std::clamp<int>(depth, 1, 255)] - 0.69314718f);
	const float logM = logTbl[std::clamp(moveCount, 1, 255)];
	const float r2d = 0.45f * logD * logM;

	const float scaledScore =
		static_cast<float>(moveScore) * (0.1f / static_cast<float>(std::max(1, params.nnuePolicyWeight)));
	const float baseBias = params.policyLmrBias * 0.01f - 1.44f;
	const float maxPly = params.policyLmrMax * 0.01f + 0.35f * r2d;
	const float rPly = std::clamp(baseBias + r2d - params.policyLmrScale * 0.01f * scaledScore, 0.0f, maxPly);

	Depth policyReduction = static_cast<Depth>(std::lround(2.0f * rPly));
	if (ttPv)
		policyReduction -= 2;
	if (cutNode)
		policyReduction += 2;
	if (!improving)
		policyReduction += 1;
	if (givesThreat)
		policyReduction -= 2;
	policyReduction = std::max<Depth>(0, policyReduction);
	return baseReduction + policyReduction;
}

Depth compute_lmr_research_depth(Depth newDepth, Value value, Value bestValue) {
	if (!is_valid(bestValue) || is_decisive(bestValue) || is_decisive(value))
		return newDepth;
	const bool doDeeper = value > bestValue + 45 + 2 * newDepth;
	const bool doShallower = value < bestValue + newDepth;
	const Depth researchDepth = newDepth + (doDeeper ? 2 : 0) - (doShallower ? 2 : 0);
	return std::clamp<Depth>(researchDepth, 1, MAX_PLY - 1);
}

SingularDecision compute_singular_decision(Value singularValue, Value singularBeta, Value ttValue, Value beta,
										   bool pvNode, bool allowDoubleExt) {
	if (singularValue < singularBeta) {
		Depth ext = 2;
		if (!pvNode && allowDoubleExt && singularValue < singularBeta - 50)
			ext = 4;
		return {ext, false};
	}
	if (singularBeta >= beta)
		return {0, true};
	if (ttValue >= beta)
		return {-2, false};
	return {0, false};
}

int compute_rfp_margin(Depth depth, bool improving, bool hasTtMove, int nnuePruning, int futilityScale,
					   const SearchParams& params) {
	const int futBase = params.futilityQuad * depth * depth + params.futilityBase;
	const int futMul = nnuePruning == 1 ? 2 : 1;
	int futMargin = futBase * futMul * futilityScale / 100;
	if (improving)
		futMargin = futMargin * 3 / 4;
	if (hasTtMove)
		futMargin += 40;
	return futMargin;
}

bool can_tt_cutoff(bool pvNode, Depth ttDepth, Depth depth, Value ttValue, Value beta, Bound ttBound) {
	return !pvNode && ttDepth >= depth && is_valid(ttValue) &&
		   (ttBound & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER));
}

// Adjusts a mate from "plies to mate from the root" to
// "plies to mate from the current position". Standard scores are unchanged.
// The function is called before storing a value in the transposition table.
Value value_to_tt(Value v, int ply) {
	return is_win(v) ? v + ply : is_loss(v) ? v - ply : v;
}

// Inverse of value_to_tt(): it adjusts a mate score from the transposition
// table (which refers to the plies to mate/be mated from current position) to
// "plies to mate/be mated from the root".
Value value_from_tt(Value v, int ply) {
	return is_valid(v) ? is_win(v) ? v - ply : is_loss(v) ? v + ply : v : VALUE_NONE;
}

void updatePV(Square* pv, Square sq, Square* childPV) {
	for (*pv++ = sq; childPV && *childPV != Square::NONE;)
		*pv++ = *childPV++;
	*pv = Square::NONE;
}

Worker::Worker(SharedState& sharedState, std::unique_ptr<ISearchManager> sm, size_t threadId)
	: // Unpack the SharedState struct into member variables
	  threadIdx(threadId), manager(std::move(sm)), options(sharedState.options), threads(sharedState.threads),
	  tt(sharedState.tt), dbClient(sharedState.db) {
	clear();
}

void Worker::start_searching() {
	auto refreshDbConfig = [&]() {
		dbConfig.readonly = options["DatabaseReadonly"] != 0;
		dbConfig.queryPly = static_cast<int>(options["DatabaseQueryPly"]);
		dbConfig.bookMinDepth = static_cast<int>(options["DatabaseBookMinDepth"]);
		dbConfig.writePly = static_cast<int>(options["DatabaseWritePly"]);
		dbConfig.writeMinDepth = static_cast<int>(options["DatabaseWriteMinDepth"]);
	};
	refreshDbConfig();

	// Non-main threads go directly to iterative_deepening()
	if (!is_mainthread()) {
		iterative_deepening();
		return;
	}

	main_manager()->tm.init(limits, rootPos.side_to_move(), params);
	tt.new_search();

	if (rootPos.cntMove() == 0 && limits.swap1) {
		const Square openingMove = Opening::swap1BalanceMove(rootPos.gameSize());
		rootMoves.assign(1, RootMove(openingMove));
		RootMove& opening = rootMoves.front();
		opening.score = opening.previousScore = opening.averageScore = opening.uciScore = VALUE_ZERO;
		main_manager()->bestPreviousScore = VALUE_ZERO;
		main_manager()->bestPreviousAverageScore = VALUE_ZERO;
		main_manager()->updates.onUpdateFull({1, VALUE_ZERO, 1, 1, {}, 0, 0, 0, opening.pv});
		main_manager()->updates.onBestmove(rootMoves);
		return;
	}

	Square dbWinMove = Square::NONE;
	Value dbWinValue = -VALUE_INFINITE;
	int dbWinDepth = 0;

	if (dbClient.attached() && !rootMoves.empty()) {
		const Piece rootUs = rootPos.side_to_move();
		const Piece rootOp = ~rootUs;
		const bool hasImmediateFive = rootPos.st().cntT[T5][rootUs] || rootPos.st().cntT[T5][rootOp];
		auto allowedBySearchMoves = [&](Square sq) {
			if (rootPos[sq] != Empty)
				return false;
			if (limits.searchmoves.empty())
				return true;
			return std::find(limits.searchmoves.begin(), limits.searchmoves.end(), sq) != limits.searchmoves.end();
		};
		const auto childRecords = dbClient.query_children(rootPos);
		Square forceMove = Square::NONE;
		Value forceValue = -VALUE_INFINITE;

		for (const auto& [sq, rec] : childRecords) {
			const Database::DBLabel lbl = Database::normalize_label(rec.label);
			if (lbl == Database::LABEL_FORCEMOVE && !hasImmediateFive && allowedBySearchMoves(sq)) {
				const Value v = Database::value_from_db(rec.value, 0);
				if (forceMove == Square::NONE || v > forceValue) {
					forceMove = sq;
					forceValue = v;
				}
			} else if (lbl == Database::LABEL_WIN && !hasImmediateFive && allowedBySearchMoves(sq)) {
				// Child LABEL_WIN means the side that moved to reach the child (us) wins.
				const Value childEval = Database::value_from_db(rec.value, 1);
				const Value ourValue = std::max(-childEval, mate_in(MAX_PLY - 1));
				if (dbWinMove == Square::NONE || ourValue > dbWinValue) {
					dbWinMove = sq;
					dbWinValue = ourValue;
					dbWinDepth = std::max(1, Database::db_ply_to_depth(rec.depth()));
				}
			}
		}

		if (forceMove != Square::NONE && !limits.swapable) {
			rootMoves.assign(1, RootMove(forceMove));
			RootMove& forced = rootMoves.front();
			forced.score = forced.previousScore = forced.averageScore = forced.uciScore = forceValue;
			main_manager()->bestPreviousScore = forceValue;
			main_manager()->bestPreviousAverageScore = forceValue;
			main_manager()->updates.onUpdateFull({1, forceValue, 1, 1, {}, 0, 0, 0, forced.pv});
			main_manager()->updates.onBestmove(rootMoves);
			return;
		}

		// Order DB-covered root moves first by their negated child evaluation (higher is better for us)
		// so iterative deepening evaluates strong book continuations immediately.
		std::vector<std::pair<Square, Value>> dbOrder;
		dbOrder.reserve(childRecords.size());
		for (const auto& [sq, rec] : childRecords) {
			const Database::DBLabel lbl = Database::normalize_label(rec.label);
			if (lbl == Database::LABEL_NULL || lbl == Database::LABEL_BLOCKMOVE)
				continue;
			Value ourEst = -Database::value_from_db(rec.value, 1);
			if (lbl == Database::LABEL_WIN)
				ourEst = std::max(ourEst, mate_in(MAX_PLY - 1));
			else if (lbl == Database::LABEL_LOSE)
				ourEst = std::min(ourEst, mated_in(MAX_PLY - 1));
			else if (lbl == Database::LABEL_DRAW)
				ourEst = VALUE_DRAW;
			dbOrder.emplace_back(sq, ourEst);
		}
		if (!dbOrder.empty()) {
			auto dbScoreOf = [&](Square sq) -> std::pair<bool, Value> {
				for (const auto& [dsq, dv] : dbOrder) {
					if (dsq == sq)
						return {true, dv};
				}
				return {false, -VALUE_INFINITE};
			};
			std::stable_sort(rootMoves.begin(), rootMoves.end(), [&](const RootMove& a, const RootMove& b) {
				const auto sa = dbScoreOf(a.pv[0]);
				const auto sb = dbScoreOf(b.pv[0]);
				if (sa.first != sb.first)
					return sa.first;
				return sa.second > sb.second;
			});

			// If both the root position and its best child have deep exact DB evaluations
			// and the best child preserves the root evaluation (within 10 cp), play it
			// directly as a verified opening-book move to save clock and preserve deep opening accuracy.
			Database::DBRecord rootRec;
			if (!hasImmediateFive && dbConfig.readonly && dbConfig.bookMinDepth > 0 && !limits.swapable &&
				int(options["MultiPV"]) == 1 && dbClient.query(rootPos, rootRec) && rootRec.bound() == BOUND_EXACT &&
				!rootRec.is_null() && rootRec.depth() >= dbConfig.bookMinDepth) {
				const Value rootVal = Database::value_from_db(rootRec.value, 0);
				Square bestBookMove = Square::NONE;
				Value bestBookVal = -VALUE_INFINITE;
				int bestBookDepth = 0;
				const int minChildDepth = std::max(1, dbConfig.bookMinDepth - 2);
				for (const auto& [sq, rec] : childRecords) {
					const Database::DBLabel lbl = Database::normalize_label(rec.label);
					if (lbl == Database::LABEL_NULL || lbl == Database::LABEL_BLOCKMOVE || lbl == Database::LABEL_LOSE)
						continue;
					if (rec.bound() != BOUND_EXACT || rec.depth() < minChildDepth)
						continue;
					if (!allowedBySearchMoves(sq))
						continue;
					Value ourVal = -Database::value_from_db(rec.value, 1);
					if (lbl == Database::LABEL_WIN)
						ourVal = std::max(ourVal, mate_in(MAX_PLY - 1));
					if (bestBookMove == Square::NONE || ourVal > bestBookVal) {
						bestBookMove = sq;
						bestBookVal = ourVal;
						bestBookDepth = rec.depth();
					}
				}
				if (bestBookMove != Square::NONE && bestBookVal >= rootVal - 10) {
					rootMoves.assign(1, RootMove(bestBookMove));
					RootMove& bookMove = rootMoves.front();
					bookMove.score = bookMove.previousScore = bookMove.averageScore = bookMove.uciScore = bestBookVal;
					main_manager()->bestPreviousScore = bestBookVal;
					main_manager()->bestPreviousAverageScore = bestBookVal;
					main_manager()->updates.onUpdateFull({std::max(1, Database::db_ply_to_depth(bestBookDepth)),
														  bestBookVal,
														  1,
														  1,
														  {},
														  0,
														  0,
														  0,
														  bookMove.pv});
					main_manager()->updates.onBestmove(rootMoves);
					return;
				}
			}
		}
	}

	if (rootMoves.empty()) {
		rootMoves.emplace_back(Square::NONE);
		// A full board or all-blocked root position is a draw, not a failed tactical search.
		// Keep the terminal result in RootMove too so the final bestmove callback and
		// any protocol consumer see the same score as the short update.
		const Value terminalScore = (rootPos.full() || dbClient.attached()) ? VALUE_DRAW : -VALUE_MATE;
		RootMove& terminalMove = rootMoves.front();
		terminalMove.score = terminalScore;
		terminalMove.previousScore = terminalScore;
		terminalMove.averageScore = terminalScore;
		terminalMove.uciScore = terminalScore;
		main_manager()->updates.onUpdateNoMoves({0, terminalScore});
	} else {
		threads.start_searching(); // start non-main threads
		iterative_deepening();	   // main thread start searching
	}

	// When we reach the maximum depth
	// Stop the threads if not already stopped
	threads.stop = true;

	// Wait until all threads have finished
	threads.wait_for_search_finished();

	Worker* bestThread = this;

	if (int(options["MultiPV"]) == 1 && rootMoves[0].pv[0] != Square::NONE &&
		(!dbClient.attached() || dbConfig.readonly))
		bestThread = threads.get_best_thread()->worker.get();

	bool promotedDbWin = false;
	if (dbWinMove != Square::NONE && !bestThread->rootMoves.empty() &&
		bestThread->rootMoves[0].score < VALUE_MATE_IN_MAX_PLY) {
		auto it = std::find(bestThread->rootMoves.begin(), bestThread->rootMoves.end(), dbWinMove);
		if (it != bestThread->rootMoves.end()) {
			it->score = it->uciScore = dbWinValue;
			it->scoreLowerbound = it->scoreUpperbound = false;
			if (it->pv.empty())
				it->pv.push_back(dbWinMove);
			std::stable_sort(bestThread->rootMoves.begin(), bestThread->rootMoves.end());
		} else {
			RootMove winMove(dbWinMove);
			winMove.score = winMove.previousScore = winMove.averageScore = winMove.uciScore = dbWinValue;
			bestThread->rootMoves.insert(bestThread->rootMoves.begin(), std::move(winMove));
		}
		bestThread->completedDepth = std::max(bestThread->completedDepth, dbWinDepth);
		bestThread->completedRootScore = dbWinValue;
		promotedDbWin = true;
	}

	main_manager()->bestPreviousScore = bestThread->rootMoves[0].score;
	main_manager()->bestPreviousAverageScore = bestThread->rootMoves[0].averageScore;

	// Send again PV info if we have a new best thread or promoted a DB winning move
	if (bestThread != this || promotedDbWin)
		main_manager()->pv(*bestThread, threads, tt, bestThread->completedDepth);

	if (limits.swapable && !bestThread->rootMoves.empty() && bestThread->rootMoves[0].pv[0] != Square::NONE) {
		if (Opening::shouldSwap1(rootPos, bestThread->completedDepth, bestThread->completedRootScore))
			bestThread->rootMoves[0].swap = true;
	}

	main_manager()->updates.onBestmove(bestThread->rootMoves);
}

Depth Worker::pick_next_depth(int lastDepth) {

	if (is_mainthread() || threads.size() < 3)
		return lastDepth + 1;

	for (int nextDepth = lastDepth + 1;; nextDepth++) {
		size_t numThreadsAboveNextDepth = 0;

		for (const auto& th : threads) {
			if (th->id() != threadIdx && th->worker->completedDepth + 1 >= nextDepth)
				numThreadsAboveNextDepth++;
		}

		// If more than half of all threads are already searching depth above
		// the next depth, skip and find another next depth.
		if (numThreadsAboveNextDepth > threads.size() / 2)
			continue;
		else
			return nextDepth;
	}
}

// Main iterative deepening loop. It calls search()
// repeatedly with increasing depth until the allocated thinking time has been
// consumed, the user stops the search, or the maximum search depth is reached.
void Worker::iterative_deepening() {

	SearchManager* mainThread = (is_mainthread() ? main_manager() : nullptr);

	int lastBestScore = -VALUE_INFINITE;
	std::vector<Square> lastBestPV = std::vector{Square::NONE};

	int alpha, beta;
	int bestValue = -VALUE_INFINITE;
	double totBestMoveChanges = 0;
	int delta;

	// Allocate sentinels around the real search stack. Root search reads
	// ss-2 for the improving heuristic, while continuation logic may need a
	// larger negative prefix; ss+2 leaves room for child initialization.
	constexpr int STACK_PREFIX = 7;
	constexpr int STACK_SUFFIX = 2;
	Stack stack[MAX_PLY + STACK_PREFIX + STACK_SUFFIX] = {};
	Stack* ss = stack + STACK_PREFIX;

	const Value rootStaticEval = staticEval(rootPos, params);
	for (int i = 1; i <= 2; ++i)
		(ss - i)->staticEval = rootStaticEval;

	for (int i = 0; i <= MAX_PLY + 1; ++i) {
		(ss + i)->ply = i;
		(ss + i)->pv = (ss + i)->pvStorage.data();
		(ss + i)->excludedMove = Square::NONE;
		(ss + i)->dbValueDepth = INT16_MIN;
	}

	size_t multiPV = size_t(options["MultiPV"]);
	multiPV = std::min(multiPV, rootMoves.size());

	const int maxDepth = limits.depth > 0 ? std::min(limits.depth, 199) : 199;
	// Iterative deepening loop until requested to stop or the target depth is reached
	for (rootDepth = 1; rootDepth <= maxDepth && !threads.stop; rootDepth = pick_next_depth(rootDepth)) {
		// Age out PV variability metric
		if (mainThread)
			totBestMoveChanges /= 2;

		// Save the last iteration's scores before the first PV line is searched and
		// all the move scores except the (new) PV are set to -VAL_INF.
		for (RootMove& rm : rootMoves)
			rm.previousScore = rm.score;

		size_t pvFirst = 0;
		pvLast = rootMoves.size();

		// MultiPV loop. We perform a full root search for each PV line
		for (pvIdx = 0; pvIdx < multiPV; ++pvIdx) {
			// Reset protocol selDepth for each depth and each PV line
			selDepth = 0;

			// Use a full window for shallow depths or until a real score exists;
			// then enable aspiration windows around the running average score.
			if (rootDepth < params.aspirationMinDepth || rootMoves[pvIdx].averageScore == -VALUE_INFINITE) {
				delta = VALUE_INFINITE;
				alpha = -VALUE_INFINITE;
				beta = VALUE_INFINITE;
			} else {
				const int64_t spread = std::abs(rootMoves[pvIdx].meanSquaredScore);
				const int div = std::max(1, params.aspirationDeltaDiv);
				delta = params.aspirationDeltaBase + static_cast<int>(spread / div);
				int avg = rootMoves[pvIdx].averageScore;
				alpha = std::max(avg - delta, -VALUE_INFINITE);
				beta = std::min(avg + delta, VALUE_INFINITE);
			}

			// Start with a small aspiration window and, in the case of a fail
			// high/low, re-search with a bigger window until we don't fail
			// high/low anymore.
			int failedHighCnt = 0;
			while (true) {
				// Adjust the effective depth searched, but ensure at least one
				// effective increment for every four searchAgain steps (see issue #2717).
				int adjustedDepth = std::max(1, rootDepth - failedHighCnt / 4);
				rootDelta = beta - alpha;

				bestValue = search(Root, rootPos, ss, alpha, beta, adjustedDepth, false);
				// Bring the best move to the front. It is critical that sorting
				// is done with a stable algorithm because all the values but the
				// first and eventually the new best one is set to -VAL_INF
				// and we want to keep the same order for all the moves except the
				// new PV that goes to the front. Note that in the case of MultiPV
				// search the already searched PV lines are preserved.
				std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast);

				// If search has been stopped, we break immediately. Sorting is
				// safe because RootMoves is still valid, although it refers to
				// the previous iteration.
				if (threads.stop)
					break;

				// When failing high/low give some update before a re-search.
				if (mainThread && multiPV == 1 && (bestValue <= alpha || bestValue >= beta))
					main_manager()->pv(*this, threads, tt, rootDepth);

				// In case of failing low/high increase aspiration window and re-search,
				// otherwise exit the loop.
				if (bestValue <= alpha) {
					beta = (alpha + beta) / 2;
					alpha = std::max(bestValue - delta, -VALUE_INFINITE);

					failedHighCnt = 0;
				} else if (bestValue >= beta) {
					beta = std::min(bestValue + delta, VALUE_INFINITE);
					++failedHighCnt;
				} else {
					break;
				}

				delta = std::min(delta + delta / 3, VALUE_INFINITE);

				assert(alpha >= -VALUE_INFINITE && beta <= VALUE_INFINITE);
			}

			// Sort the PV lines searched so far and publish a protocol update
			std::stable_sort(rootMoves.begin() + pvFirst, rootMoves.begin() + pvIdx + 1);

			if (mainThread &&
				(threads.stop || pvIdx + 1 == multiPV)
				// A thread that aborted search can have mated-in PV and
				// score that cannot be trusted, i.e. it can be delayed or refuted
				// if we would have had time to fully search other root-moves. Thus
				// we suppress this output and below pick a proven score/PV for this
				// thread (from the previous iteration).
				&& !(threads.abortedSearch && is_loss(rootMoves[0].uciScore)))
				main_manager()->pv(*this, threads, tt, rootDepth);

			if (threads.stop)
				break;
		}

		if (!threads.stop) {
			completedDepth = rootDepth;
			if (!rootMoves.empty())
				completedRootScore = rootMoves[0].score;
		}

		// We make sure not to pick an unproven mated-in score,
		// in case this thread prematurely stopped search (aborted-search).
		if (threads.abortedSearch && rootMoves[0].score != -VALUE_INFINITE && is_loss(rootMoves[0].score)) {

			// Bring the last best move to the front for best thread selection.
			auto it = std::find_if(rootMoves.begin(), rootMoves.end(),
								   [pv = lastBestPV[0]](const auto& rm) { return rm == pv; });
			if (it != rootMoves.end()) {
				std::rotate(rootMoves.begin(), it, it + 1);
			}

			rootMoves[0].pv = lastBestPV;
			rootMoves[0].score = rootMoves[0].uciScore = lastBestScore;
		} else if (rootMoves[0].pv[0] != lastBestPV[0]) {
			lastBestPV = rootMoves[0].pv;
			lastBestScore = rootMoves[0].score;
		}

		if (!mainThread)
			continue;

		// Use part of the gained time from a previous stable move for the current move
		for (auto&& th : threads) {
			totBestMoveChanges += th->worker->bestMoveChanges;
			th->worker->bestMoveChanges = 0;
		}

		// Do we have time for the next iteration? Can we stop searching now?
		if (!threads.stop) {
			const bool singleForcedMove = multiPV == 1 && rootMoves.size() == 1 && completedDepth >= 1;
			const bool provenWin =
				multiPV == 1 && is_win(rootMoves[0].score) && rootDepth >= VALUE_MATE - rootMoves[0].score;
			const bool softTimeUp = limits.use_time_management() &&
									elapsed_time() > main_manager()->tm.optimum() * params.timeIterStopPct / 100;
			if (singleForcedMove || provenWin || softTimeUp || (limits.movetime && elapsed_time() > limits.movetime) ||
				(limits.nodes && threads.nodes_searched() >= limits.nodes))
				threads.stop = true;
		}
	}
}

// Reset histories, usually before a new game
void Worker::clear() {
	for (auto& i : mainHistory) {
		for (auto& j : i) {
			for (auto& k : j) {
				k = 0;
			}
		}
	}
	for (auto& i : counterMoveHistory) {
		for (auto& j : i) {
			j = {Square::NONE, TNone};
		}
	}
}

// template............
#if defined(__GNUC__) || defined(__clang__)
#define MOMOKU_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define MOMOKU_NOINLINE __declspec(noinline)
#else
#define MOMOKU_NOINLINE
#endif

MOMOKU_NOINLINE bool Worker::probe_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Value alpha,
												 Value beta, Depth depth, Key posKey, TTWriter& ttWriter,
												 DBProbeState& db, Value& cutValue) {
	const int queryInc = rootDepth / std::max(1, PvNode ? dbConfig.queryPvIterPerPly : dbConfig.queryNonPvIterPerPly);
	const int maxQueryPly = dbConfig.queryPly + queryInc;
	if (ss->ply > maxQueryPly || !dbClient.query_search(pos, db.record))
		return false;

	db.hit = true;
	db.value = Database::value_from_db(db.record.value, ss->ply);
	db.bound = db.record.bound();
	db.labelBound = BOUND_NONE;
	bool tryCut = true;

	switch (Database::normalize_label(db.record.label)) {
	case Database::LABEL_NULL:
		tryCut = false;
		break;
	case Database::LABEL_BLOCKMOVE:
		if (!rootNode) {
			cutValue = -VALUE_BLOCKED;
			return true;
		}
		tryCut = false;
		break;
	case Database::LABEL_WIN: // Opponent (who played to reach this position) wins -> side-to-move loses
		db.value = std::min(db.value, mated_in(MAX_PLY - 1));
		if (db.bound != BOUND_EXACT)
			db.bound = BOUND_UPPER;
		db.labelBound = BOUND_UPPER;
		break;
	case Database::LABEL_LOSE: // Opponent loses -> side-to-move wins
		db.value = std::max(db.value, mate_in(MAX_PLY - 1));
		if (db.bound != BOUND_EXACT)
			db.bound = BOUND_LOWER;
		db.labelBound = BOUND_LOWER;
		break;
	case Database::LABEL_DRAW:
		db.value = VALUE_DRAW;
		db.bound = BOUND_EXACT;
		db.labelBound = BOUND_EXACT;
		break;
	default:
		break;
	}

	if (tryCut && !rootNode) {
		const Depth dbDepth = Database::db_ply_to_depth(db.record.depth());
		const bool dbCut = dbDepth >= depth && (db.value >= beta ? (db.bound & BOUND_LOWER) : (db.bound & BOUND_UPPER));
		if ((!PvNode && dbCut) || (db.labelBound == BOUND_LOWER && db.value >= beta) ||
			(db.labelBound == BOUND_UPPER && db.value <= alpha) || db.labelBound == BOUND_EXACT) {
			static_assert(MAX_PLY - 1 < DEPTH_ENTRY_OFFSET + 256, "MAX_PLY must fit in TTEntry depth");
			ttWriter.write(posKey, value_to_tt(db.value, ss->ply), ss->ttPv, db.bound,
						   db.labelBound == BOUND_EXACT ? MAX_PLY - 1 : std::min<Depth>(dbDepth, MAX_PLY - 1),
						   Square::NONE, VALUE_NONE, tt.generation());
			cutValue = db.value;
			return true;
		}
	}
	return false;
}

MOMOKU_NOINLINE void Worker::write_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Depth depth,
												 Value bestValue, Bound bound, Square excludedMove,
												 const DBProbeState& db) {
	if (excludedMove != Square::NONE) {
		if (ss->dbChildWritten && !db.hit) {
			Database::DBRecord nullRec{};
			nullRec.label = Database::LABEL_NULL;
			if (dbClient.save(pos, nullRec, dbConfig.overwriteRule) && ss->ply > 0 && dbConfig.mandatoryParentWrite)
				(ss - 1)->dbChildWritten = true;
		}
		return;
	}

	const bool exact = PvNode && bound == BOUND_EXACT;
	const bool isWin = is_win(bestValue) && (bound & BOUND_LOWER);
	const bool isLoss = is_loss(bestValue) && (bound & BOUND_UPPER);
	bool shouldWrite = ss->dbChildWritten;

	if (!shouldWrite && (isWin || isLoss)) {
		const int mateStep =
			isWin ? std::max(0, VALUE_MATE - bestValue - ss->ply) : std::max(0, VALUE_MATE + bestValue - ss->ply);
		if ((ss->ply <= dbConfig.mateWritePly && mateStep >= dbConfig.mateWriteMinStep) || db.hit)
			shouldWrite = true;
	} else if (!shouldWrite) {
		if ((rootNode && depth >= dbConfig.writeMinDepth) ||
			(ss->ply <= dbConfig.writePly && depth >= dbConfig.writeMinDepth &&
			 std::abs(bestValue) <= dbConfig.writeValueRange &&
			 (exact || bound == BOUND_UPPER || bound == BOUND_LOWER))) {
			shouldWrite = true;
		}
	}

	if (shouldWrite) {
		Database::DBRecord newRec;
		newRec.label = isWin														 ? Database::LABEL_LOSE
					   : isLoss														 ? Database::LABEL_WIN
					   : (db.hit && !Database::is_determined_label(db.record.label)) ? db.record.label
																					 : Database::LABEL_NONE;
		newRec.value = Database::value_to_db(bestValue, ss->ply);
		newRec.set_depth_bound(Database::depth_to_db_ply(depth), bound);
		if (dbClient.save(pos, newRec, dbConfig.overwriteRule) && ss->ply > 0 && dbConfig.mandatoryParentWrite)
			(ss - 1)->dbChildWritten = true;
	}
}

MOMOKU_NOINLINE void Worker::adjust_pv_database_value(Value alpha, Value beta, Depth depth, Square bestMove, Stack* ss,
													  const DBProbeState& db, Value& bestValue, Bound& bound) const {
	if (db.labelBound == BOUND_LOWER) {
		bestValue = std::max(bestValue, db.value);
	} else if (db.labelBound == BOUND_UPPER) {
		bestValue = std::min(bestValue, db.value);
	} else if (bestMove != Square::NONE && !is_decisive(bestValue)) {
		const int dbFullPly = db.record.depth();
		const int curFullPly = (int(depth) + 1) / 2;
		if ((db.bound == BOUND_EXACT || (db.bound == BOUND_LOWER && db.value >= beta) ||
			 (db.bound == BOUND_UPPER && db.value <= alpha)) &&
			dbFullPly > std::max(curFullPly, ss->dbValueDepth) &&
			db.value > bestValue - (dbFullPly - curFullPly) * 10) {
			bestValue = db.value;
			bound = db.bound;
			ss->dbValueDepth = dbFullPly;
		}
	}
}

int Worker::search(NType NT, Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cutNode) {

	bool PvNode = NT != NonPV;
	bool rootNode = NT == Root;
	// qsearch if depth <= 0
	if (depth <= 0) {
		return qsearch(NT, pos, ss, alpha, beta);
	}

	assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
	assert(PvNode || (alpha == beta - 1));
	assert(0 < depth && depth < MAX_PLY);
	assert(!(PvNode && cutNode));

	const StateInfo& st = pos.st();
	;

	Key posKey;
	Square move, bestMove;
	const Square excludedMove = ss->excludedMove;
	Depth newDepth;
	Value bestValue, value, eval; // maxValue, probCutBeta;
	int opT5, opT;

	// Step 1. Initialize node
	Worker* thisThread = this;
	Piece us = pos.side_to_move(), op = ~us;
	opT5 = st.cntT[T5][op];
	opT = opT5 + st.cntT[TH4][op];
	bestValue = -VALUE_INFINITE;
	const bool dbAttached = dbClient.attached();
	DBProbeState db{};
	if (dbAttached)
		ss->dbChildWritten = false;
	// A null-window probe can return before visiting children. Never retain a
	// previous sibling's PV in this reusable stack frame.
	if (excludedMove == Square::NONE)
		ss->pv[0] = Square::NONE;

	ValueList<Square, 32> threatsSearched;
	ValueList<Square, 32> quietsSearched;

	// Check for the available remaining time
	if (is_mainthread())
		main_manager()->check_time(*thisThread);

	// Used to send selDepth info to protocol clients (selDepth counts from 1, ply from 0)
	if (PvNode && thisThread->selDepth < ss->ply + 1)
		thisThread->selDepth = ss->ply + 1;

	// Step 2. Check for end of game and aborted search
	if (!rootNode) {

		// 检查赢/输棋
		if (value = checkMate(ss, pos); value != VALUE_ZERO)
			return value;

		// 检查平局
		if (pos.full())
			return VALUE_DRAW;

		if (threads.stop.load(std::memory_order_relaxed) || ss->ply >= MAX_PLY)
			return VALUE_DRAW;

		// Step 3. Mate distance pruning. Even if we mate at the next move our score
		// would be at best mate_in(ss->ply + 1), but if alpha is already bigger because
		// a shorter mate was found upward in the tree then there is no need to search
		// because we will never beat the current alpha. Same logic but with reversed
		// signs apply also in the opsite condition of being mated instead of giving
		// mate. In this case, return a fail-high score.
		alpha = std::max(mated_in(ss->ply), alpha);
		beta = std::min(mate_in(ss->ply + 1), beta);
		if (alpha >= beta) {
			return alpha;
		}
	}

	assert(0 <= ss->ply && ss->ply < MAX_PLY);

	bestMove = Square::NONE;

	// Step 4. Transposition table lookup
	const bool useNnue = Nnue::enabled();
	const int nnuePruning = useNnue ? params.nnuePruning : 0;
	const int razorScale = useNnue ? params.nnueRazorScale : 100;
	const int futilityScale = useNnue ? params.nnueFutilityScale : 100;
	const int moveCountScale = useNnue ? params.nnueMoveCountScale : 100;

	posKey = pos.key();
	auto [ttHit, ttData, ttWriter] = tt.probe(posKey);
	// Need further processing of the saved data
	ttData.move = rootNode ? thisThread->rootMoves[thisThread->pvIdx].pv[0] : ttHit ? ttData.move : Square::NONE;
	ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply) : VALUE_NONE;
	if (excludedMove != Square::NONE) {
		ttHit = false;
		ttData.move = Square::NONE;
		ttData.value = VALUE_NONE;
		ttData.eval = VALUE_NONE;
		ttData.depth = DEPTH_UNSEARCHED;
		ttData.bound = BOUND_NONE;
		eval = ss->staticEval;
		goto moves_loop;
	}
	ss->ttPv = PvNode || (ttHit && ttData.is_pv);

	// At this point, if excluded, skip straight to step 5, static eval. However,
	// to save indentation, we list the condition in all code between here and there.

	// At non-PV nodes we check for an early TT cutoff
	if (can_tt_cutoff(PvNode, ttData.depth, depth, ttData.value, beta, ttData.bound)) {

		// Update move heuristics for ttMove
		// Validate ttMove first
		if (ttData.move.is_ok() && pos[ttData.move] == Empty && !opT && pos.type(us, ttData.move) < TH3) {

			int bonus = statBonus(depth, params);

			// Bonus for a quiet ttMove that fails high
			if (ttData.value >= beta)
				mainHistory[us][ttData.move][HIST_QUIET] << bonus;
			// Penalty for a quiet ttMove that fails low
			else
				mainHistory[us][ttData.move][HIST_QUIET] << -bonus;
		}

		return ttData.value;
	}

	// Step 4b. Database lookup at shallow plies (cold no-op when no database is loaded)
	if (dbAttached) {
		Value dbCutValue;
		if (probe_database_node(PvNode, rootNode, pos, ss, alpha, beta, depth, posKey, ttWriter, db, dbCutValue))
			return dbCutValue;
	}

	// Step 5. Static evaluation of the position
	if (opT) {
		// Skip early pruning when in check
		ss->staticEval = eval = -(ss - 1)->staticEval;
		if (opT5)
			goto moves_loop;
	} else if (ttHit) {
		// Never assume anything about values stored in TT
		ss->staticEval = eval = is_valid(ttData.eval) ? ttData.eval : staticEval(pos, params);
		// ttValue can be used as a better position evaluation
		if (is_valid(ttData.value) && (ttData.bound & (ttData.value > eval ? BOUND_LOWER : BOUND_UPPER)))
			eval = ttData.value;
	} else {
		ss->staticEval = eval = staticEval(pos, params);
		// Static evaluation is saved as it was before adjustment by correction history
		ttWriter.write(posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_UNSEARCHED, Square::NONE, eval, tt.generation());
	}

	// Step 6. Razoring
	// If eval is really low, skip search entirely and return the qsearch value.
	// For PvNodes, we must have a guard against mates being returned.
	{
		const int maxRazorDepth = nnuePruning == 1 ? std::min(params.razorMaxDepth, 8) : params.razorMaxDepth;
		const int razorMargin =
			(params.razorQuad * depth * depth + params.razorBase) * (nnuePruning == 1 ? 2 : 1) * razorScale / 100;
		if (nnuePruning != 2 && (nnuePruning == 0 || !opT) && !PvNode && depth < maxRazorDepth &&
			(!is_win(alpha) || !ttHit) && eval + razorMargin < alpha) {
			value = qsearch(NonPV, pos, ss, alpha, alpha + 1);
			if (nnuePruning == 0 || value <= alpha || threads.stop.load(std::memory_order_relaxed))
				return value;
		}
	}

	// Step 7. Reverse futility pruning (static null move pruning)
	// Allow pruning even when a TT move exists, tightening the margin when improving
	// and adding a safety buffer when a TT move is present.
	{
		const bool improving = !opT && ss->staticEval > (ss - 2)->staticEval;
		const int maxFutDepth = nnuePruning == 1 ? std::min(params.futilityMaxDepth, 8) : params.futilityMaxDepth;
		const int futMargin =
			compute_rfp_margin(depth, improving, ttData.move != Square::NONE, nnuePruning, futilityScale, params);
		if (nnuePruning != 2 && !PvNode && !opT && !ss->ttPv && depth < maxFutDepth && !is_loss(beta) &&
			!is_win(eval) && eval - futMargin >= beta) {
			return (eval + beta) / 2;
		}
	}

	// Step 9. Internal iterative reductions
	// For PV nodes without a ttMove as well as for deep enough cutNodes, we decrease depth.
	if (nnuePruning != 2 && params.iirReduction > 0 && (PvNode || (cutNode && depth >= params.iirCutDepth)) &&
		!ttData.move) {
		depth -= params.iirReduction;
		// Use qsearch if depth <= 0
		if (depth <= 0)
			return qsearch(PvNode ? PV : NonPV, pos, ss, alpha, beta);
	}

moves_loop:
	MovePicker mp(P_main, pos, &mainHistory, &counterMoveHistory, ttData.move, &params, depth);

	value = bestValue;

	int moveCount = 0;
	const bool singleThread = threads.size() == 1;

	// Step 12. Loop through all pseudo-legal moves until no moves remain
	// or a beta cutoff occurs.
	while ((move = mp.nextMove()) != Square::NONE) {

		if (move == excludedMove)
			continue;

		// At root obey the "searchmoves" option and skip moves not listed in Root Move List.
		// In MultiPV mode we also skip PV moves that have been already searched.
		if (rootNode && !std::count(thisThread->rootMoves.begin() + thisThread->pvIdx,
									thisThread->rootMoves.begin() + thisThread->pvLast, move))
			continue;

		moveCount++;

		if (rootNode && is_mainthread()) {
			main_manager()->updates.onIter({(int)depth, move, moveCount + thisThread->pvIdx});
		}

		ss->moveFT[P1] = pos.type(P1, move);
		ss->moveFT[P2] = pos.type(P2, move);

		bool trivialMove = ss->moveFT[P1] == TNone && ss->moveFT[P2] == TNone;

		int disop = st.move != Square::NONE ? Square::distance(st.move, move) : 0;
		int disus = pos.prevst().move != Square::NONE ? Square::distance(pos.prevst().move, move) : 0;
		bool dispersed = disus > params.dispersedDistance && disop > params.dispersedDistance;
		bool improving = ss->staticEval - (ss - 2)->staticEval > 0;

		// pruning at shallow depth
		if (!rootNode && !is_loss(bestValue) && nnuePruning != 2) {

			// Once over the limit, later moves only increase moveCount. Stop before
			// filtering individual moves so the picker need not rank the rest.
			const float lmpMul = nnuePruning == 1 ? 2.0f : 1.0f;
			const float lmpBaseLimit = (params.lmpDepthCoeff * 0.1f * depth + params.lmpBase) * lmpMul;
			if (moveCount > lmpBaseLimit / (2 - improving) * (moveCountScale / 100.0f))
				break;

			// Prune distracted defence move which is likely to delay a winning line
			if (dispersed && opT && ss->moveFT[op] < T4 && depth <= params.dispersedPruneDepth) {
				continue;
			}

			// Skip trivial moves at lower depth (continue instead of break so later tactical moves are never skipped)
			if (trivialMove && depth <= params.trivialPruneDepth)
				continue;
		}

		newDepth = depth - (opT5 ? 0 : (opT ? 1 : 2));

		// Step 14. Singular extensions & multi-cut pruning
		if (!rootNode && depth >= 10 && move == ttData.move && excludedMove == Square::NONE && !opT5 && ttHit &&
			is_valid(ttData.value) && !is_decisive(ttData.value) && (ttData.bound & BOUND_LOWER) &&
			ttData.depth >= depth - 6 && ss->ply < thisThread->rootDepth * 2) {
			const Value singularBeta = std::max<Value>(ttData.value - depth * 3 / 2, VALUE_MATED_IN_MAX_PLY + 1);
			const Depth singularDepth = std::max<Depth>(1, (depth - 2) / 2);
			const bool savedTtPv = ss->ttPv;
			const FType savedFT0 = ss->moveFT[P1];
			const FType savedFT1 = ss->moveFT[P2];

			ss->excludedMove = move;
			value = search(NonPV, pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
			ss->excludedMove = Square::NONE;
			ss->ttPv = savedTtPv;
			ss->moveFT[P1] = savedFT0;
			ss->moveFT[P2] = savedFT1;

			if (threads.stop.load(std::memory_order_relaxed))
				return VALUE_ZERO;

			const SingularDecision decision = compute_singular_decision(value, singularBeta, ttData.value, beta, PvNode,
																		ss->ply < thisThread->rootDepth);
			if (decision.multiCut)
				return singularBeta;
			if (decision.extension != 0)
				newDepth = std::clamp<Depth>(newDepth + decision.extension, 1, MAX_PLY - 1);
		}

		// Step 15. Make the move
		if (limits.nodes) {
			const uint64_t searched =
				singleThread ? thisThread->nodes.load(std::memory_order_relaxed) : threads.nodes_searched();
			if (searched >= limits.nodes) {
				threads.stop = threads.abortedSearch = true;
				return VALUE_ZERO;
			}
		}
		pos.make_move(move);
		thisThread->nodes.fetch_add(1, std::memory_order_relaxed);
		uint64_t nodeCount = rootNode ? uint64_t(nodes) : 0;

		if (!PvNode || bestValue > -VALUE_INFINITE) {
			// Probe late alternatives at reduced depth; if the probe beats alpha, adjust the
			// re-search depth from the margin over bestValue and re-search only if deeper.
			const Depth baseReduction = (cutNode && !opT && trivialMove && depth >= 8 && moveCount >= 4) ? 2 : 0;
			const bool applyPolicyLmr =
				mp.hasPolicyScore() && depth >= 4 && moveCount > 1 + rootNode && !opT5 && newDepth > 1;
			const bool givesThreat = ss->moveFT[us] >= TH3;
			const Depth reduction =
				compute_lmr_reduction(depth, moveCount, baseReduction, applyPolicyLmr, mp.curMoveScore(), ss->ttPv,
									  cutNode, improving || opT, givesThreat, params);
			const Depth lmrDepth = reduction > 0 ? std::max(newDepth - reduction, 1) : newDepth;
			value = -search(NonPV, pos, ss + 1, -alpha - 1, -alpha, lmrDepth, true);
			if (lmrDepth < newDepth && value > alpha && !threads.stop.load(std::memory_order_relaxed)) {
				const Depth researchDepth = compute_lmr_research_depth(newDepth, value, bestValue);
				if (researchDepth > lmrDepth)
					value = -search(NonPV, pos, ss + 1, -alpha - 1, -alpha, researchDepth, !cutNode);
			}
		}

		if (PvNode && (bestValue == -VALUE_INFINITE || (value > alpha && (value < beta || rootNode)))) {

			(ss + 1)->pv[0] = Square::NONE;
			if (dbAttached)
				(ss + 1)->dbValueDepth = INT16_MIN;

			// Extend move from transposition table if we are about to dive into qsearch.
			if (move == ttData.move && ss->ply <= thisThread->rootDepth * 2)
				newDepth = std::max(newDepth, 1);

			value = -search(PV, pos, ss + 1, -beta, -alpha, newDepth, false);
		}

		// Step 18. Undo move
		pos.undo();

		// Step 19. Check for a new best move
		// Finished searching the move. If a stop occurred, the return value of
		// the search cannot be trusted, and we return immediately without updating
		// best move, principal variation nor transposition table.
		if (threads.stop.load(std::memory_order_relaxed))
			return VALUE_ZERO;

		// Skip moves explicitly blocked by LABEL_BLOCKMOVE in the database.
		if (dbAttached && value == VALUE_BLOCKED)
			continue;

		if (rootNode) {

			RootMove& rm = *std::find(thisThread->rootMoves.begin(), thisThread->rootMoves.end(), move);

			rm.effort += nodes - nodeCount;

			rm.averageScore = rm.averageScore != -VALUE_INFINITE ? (2 * value + rm.averageScore) / 3 : value;

			const int64_t signedSq = int64_t(value) * std::abs(int64_t(value));
			const int64_t unsetSq = -int64_t(VALUE_INFINITE) * VALUE_INFINITE;
			rm.meanSquaredScore = rm.meanSquaredScore != unsetSq ? (signedSq + rm.meanSquaredScore) / 2 : signedSq;

			if (bestValue == -VALUE_INFINITE || value > alpha) {

				rm.score = rm.uciScore = value;
				rm.selDepth = thisThread->selDepth;
				rm.scoreLowerbound = rm.scoreUpperbound = false;

				if (value >= beta) {
					rm.scoreLowerbound = true;
					rm.uciScore = beta;
				} else if (value <= alpha) {
					rm.scoreUpperbound = true;
					rm.uciScore = alpha;
				}

				rm.pv.resize(1);

				assert((ss + 1)->pv);

				for (Square* m = (ss + 1)->pv; *m != Square::NONE; ++m)
					rm.pv.push_back(*m);

				// We record how often the best move has been changed in each iteration.
				// This information is used for time management. In MultiPV mode,
				// we must take care to only do this for the first PV line.
				if (moveCount > 1 && !thisThread->pvIdx)
					++thisThread->bestMoveChanges;
			} else {
				// All other moves but the PV, are set to the lowest value: this
				// is not a problem when sorting because the sort is stable and the
				// move position in the list is preserved - just the PV is pushed up.
				rm.score = -VALUE_INFINITE;
			}
		}

		if (value > bestValue) {

			bestValue = value;

			if (dbAttached && PvNode)
				ss->dbValueDepth = (ss + 1)->dbValueDepth > INT16_MIN ? (ss + 1)->dbValueDepth + 1 : INT16_MIN;

			if (value > alpha) {

				bestMove = move;

				if (PvNode && !rootNode) // Update pv even in fail-high case
					updatePV(ss->pv, move, (ss + 1)->pv);

				if (value >= beta) {
					break;
				} else {
					alpha = value; // Update alpha! Always alpha < beta
				}
			}
		}

		// If the move is worse than some previously searched move,
		// remember it, to update its stats later.
		if (move != bestMove && moveCount <= 32) {
			if (ss->moveFT[us] >= TH3)
				threatsSearched.push_back(move);
			else if (!opT)
				quietsSearched.push_back(move);
		}
	}

	// If every legal move at this node was blocked by LABEL_BLOCKMOVE, propagate
	// the blocked sentinel upward (or return draw at root) without writing fake mates.
	if (dbAttached && moveCount && bestValue == -VALUE_INFINITE)
		return rootNode ? VALUE_DRAW : -VALUE_BLOCKED;

	// Step 20. Check for mate
	// All legal moves have been searched and if there are no legal moves,
	// it must be a mate.
	if (!moveCount)
		bestValue = excludedMove != Square::NONE ? alpha : mated_in(ss->ply);

	// If there is a move that produces search value greater than alpha,
	// we update the stats of searched moves.
	else if (bestMove) {

		int bonus = statBonus(depth, params);

		if (pos.type(us, bestMove) >= TH3) {

			mainHistory[us][bestMove][HIST_THREAT] << bonus;
		} else if (!opT) {

			mainHistory[us][bestMove][HIST_QUIET] << bonus;
			// Decrease stats for all the other played non-best quiet moves
			for (Square sq : quietsSearched)
				mainHistory[us][sq][HIST_QUIET] << -bonus;
		}

		// Decrease stats for all the other played non-best attack moves
		for (Square sq : threatsSearched)
			mainHistory[us][sq][HIST_THREAT] << -bonus;

		// Update counter move history keyed by opponent's last move
		if (Square lastMove = st.move; lastMove != Square::NONE)
			counterMoveHistory[op][lastMove.moveIndex()] = std::make_pair(bestMove, pos.type(us, bestMove));
	}

	// If no good move is found and the previous position was ttPv, then the previous
	// opponent move is probably good and the new position is added to the search tree.
	if (bestValue <= alpha)
		ss->ttPv = ss->ttPv || ((ss - 1)->ttPv && depth > 3);

	Bound bound = bestValue >= beta ? BOUND_LOWER : (PvNode && bestMove ? BOUND_EXACT : BOUND_UPPER);

	if (dbAttached) {
		if (!dbConfig.readonly && !threads.stop.load(std::memory_order_relaxed) && !(rootNode && thisThread->pvIdx))
			write_database_node(PvNode, rootNode, pos, ss, depth, bestValue, bound, excludedMove, db);
		if (!rootNode && PvNode && db.hit)
			adjust_pv_database_value(alpha, beta, depth, bestMove, ss, db, bestValue, bound);
	}

	// Write gathered information in transposition table. Note that the
	// static evaluation is saved as it was before correction history.
	if (excludedMove == Square::NONE && !(rootNode && thisThread->pvIdx))
		ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, bound, depth, bestMove, ss->staticEval,
					   tt.generation());

	assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);

	return bestValue;
}

int Worker::qsearch(NType NT, Position& pos, Stack* ss, Value alpha, Value beta) {
	this->qnodes++;

	bool PvNode = NT != NonPV;

	assert(alpha >= -VALUE_INFINITE && alpha < beta && beta <= VALUE_INFINITE);
	assert(PvNode || (alpha == beta - 1));

	const StateInfo& st = pos.st();

	Key posKey;
	Square move, bestMove;
	Value bestValue, value;
	bool pvHit;
	int moveCount;
	int opT5;

	// Step 1. Initialize node
	// A null-window probe can return before visiting children. Never retain a
	// previous sibling's PV in this reusable stack frame.
	ss->pv[0] = Square::NONE;

	Worker* thisThread = this;
	Piece us = pos.side_to_move(), op = ~us;
	opT5 = st.cntT[T5][op];
	bestValue = -VALUE_INFINITE;
	bestMove = Square::NONE;
	moveCount = 0;

	// Used to send selDepth info to protocol clients (selDepth counts from 1, ply from 0)
	if (PvNode && thisThread->selDepth < ss->ply + 1)
		thisThread->selDepth = ss->ply + 1;

	// 检查赢/输棋
	if (value = checkMate(ss, pos); value != VALUE_ZERO)
		return value;

	// 检查平局
	if (pos.full())
		return VALUE_DRAW;

	// max ply
	if (ss->ply >= MAX_PLY)
		return staticEval(pos, params);

	// mate distance pruning
	alpha = std::max(mated_in(ss->ply), alpha);
	beta = std::min(mate_in(ss->ply + 1), beta);
	if (alpha >= beta)
		return alpha;

	// Step 3. Transposition table lookup
	posKey = pos.key();
	auto [ttHit, ttData, ttWriter] = tt.probe(posKey);
	// Need further processing of the saved data
	ttData.move = ttHit ? ttData.move : Square::NONE;
	ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply) : VALUE_NONE;
	pvHit = ttHit && ttData.is_pv;

	// At non-PV nodes we check for an early TT cutoff
	if (!PvNode && ttData.depth >= DEPTH_QS &&
		is_valid(ttData.value) // Can happen when !ttHit or when access race in probe()
		&& (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER))) {
		return ttData.value;
	}

	// Step 4. Static evaluation of the position

	if (opT5) {
		// A forced reply has no stand pat. Preserve any cached evaluation for the TT.
		ss->staticEval = ttHit ? ttData.eval : VALUE_NONE;
		bestValue = -VALUE_INFINITE;
	} else {
		if (ttHit) {
			// Never assume anything about values stored in TT
			ss->staticEval = bestValue = is_valid(ttData.eval) ? ttData.eval : staticEval(pos, params);

			// ttValue can be used as a better position evaluation (~7 Elo)
			if (is_valid(ttData.value) && (ttData.bound & (ttData.value > bestValue ? BOUND_LOWER : BOUND_UPPER)))
				bestValue = ttData.value;
		} else {
			ss->staticEval = bestValue = staticEval(pos, params);
		}

		// Stand pat. Return immediately if static value is at least beta
		if (bestValue >= beta) {
			if (!ttHit)
				ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), false, BOUND_LOWER, DEPTH_UNSEARCHED,
							   Square::NONE, ss->staticEval, tt.generation());
			return bestValue;
		}

		if (bestValue > alpha)
			alpha = bestValue;
	}

	const bool disableQsQuietPrune = Nnue::enabled() && params.nnuePruning == 2;
	const bool singleThread = threads.size() == 1;
	MovePicker mp(P_VCF, pos, &mainHistory, nullptr, ttData.move, &params, 0);
	while ((move = mp.nextMove()) != Square::NONE) {

		moveCount++;

		ss->moveFT[P1] = pos.type(P1, move);
		ss->moveFT[P2] = pos.type(P2, move);

		// Futility pruning and moveCount pruning
		if (!is_loss(bestValue) && ss->moveFT[us] < T4) {
			if (!disableQsQuietPrune && moveCount > params.qsearchQuietLimit)
				continue;
		}

		if (limits.nodes) {
			const uint64_t searched =
				singleThread ? thisThread->nodes.load(std::memory_order_relaxed) : threads.nodes_searched();
			if (searched >= limits.nodes) {
				threads.stop = threads.abortedSearch = true;
				return VALUE_ZERO;
			}
		}
		pos.make_move(move);
		thisThread->nodes.fetch_add(1, std::memory_order_relaxed);

		value = -qsearch(NT, pos, ss + 1, -beta, -alpha);

		pos.undo();
		if (threads.stop.load(std::memory_order_relaxed))
			return VALUE_ZERO;

		if (value > bestValue) {

			bestValue = value;

			if (value > alpha) {

				bestMove = move;

				if (PvNode) // Update pv even in fail-high case
					updatePV(ss->pv, move, (ss + 1)->pv);

				if (value < beta) // Update alpha
					alpha = value;
				else {
					break;
				}
			}
		}
	}

	// Save gathered info in transposition table.
	ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), pvHit, bestValue >= beta ? BOUND_LOWER : BOUND_UPPER,
				   DEPTH_QS, bestMove, ss->staticEval, tt.generation());

	assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);

	return bestValue;
}

TimePoint Worker::elapsed_time() const {
	return main_manager()->tm.elapsed_time();
}

// Used to print debug info and, more importantly, to detect
// when we are out of available time and thus stop the search.
void SearchManager::check_time(Worker& worker) {

	if (--callsCnt > 0)
		return;

	callsCnt = 512;

	TimePoint elapsed = tm.elapsed_time() + 5;

	const bool nodeLimitReached = worker.limits.nodes && worker.threads.nodes_searched() >= worker.limits.nodes;

	if (
		// Later we rely on the fact that we can at least use the mainthread previous
		// root-search score and PV in a multithreaded environment to prove mated-in scores.
		(nodeLimitReached ||
		 (worker.completedDepth >= 1 && ((worker.limits.use_time_management() && (elapsed > tm.maximum())) ||
										 (worker.limits.movetime && elapsed >= worker.limits.movetime))))) {
		worker.threads.stop = worker.threads.abortedSearch = true;
	}
}

void SearchManager::pv(const Worker& worker, const ThreadPool& threads, const TranspositionTable&, Depth depth) const {

	const auto nodes = threads.nodes_searched();
	const auto& rootMoves = worker.rootMoves;
	size_t pvIdx = worker.pvIdx;
	size_t multiPV = std::min(size_t(worker.options["MultiPV"]), rootMoves.size());

	for (size_t i = 0; i < multiPV; ++i) {

		bool updated = rootMoves[i].score != -VALUE_INFINITE;

		if (depth == 1 && !updated && i > 0)
			continue;

		Depth d = updated ? depth : std::max(1, depth - 1);
		Value v = updated ? rootMoves[i].uciScore : rootMoves[i].previousScore;

		if (v == -VALUE_INFINITE)
			v = VALUE_ZERO;

		auto bound = rootMoves[i].scoreLowerbound ? "lowerbound" : (rootMoves[i].scoreUpperbound ? "upperbound" : "");

		InfoFull info;

		info.depth = d;
		info.selDepth = rootMoves[i].selDepth;
		info.multiPV = i + 1;
		info.score = v;

		if (i == pvIdx && updated) // previous-scores are exact
			info.bound = bound;

		TimePoint time = std::max(TimePoint(1), tm.elapsed_time());
		info.timeMs = time;
		info.nodes = nodes;
		info.nps = nodes * 1000 / time;
		info.pv = rootMoves[i].pv;

		updates.onUpdateFull(info);
	}
}
