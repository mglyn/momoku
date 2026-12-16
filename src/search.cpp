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
#include "rules/renju.h"
#include "threads.h"
#include "tt.h"

#include <bitset>
#include <cmath>

static int checkMate(const Stack* ss, const Position& pos) {
	const Piece us = pos.side_to_move(), op = ~us;
	if ((ss - 1)->moveFT[op] == T5)
		return mated_in(ss->ply - 1);

	if (pos.rule() == Rule::Renju)
		return RenjuRule::checkMate(pos, ss->ply);

	const StateInfo& st = pos.st();
	if (st.cntT[T5][us])
		return mate_in(ss->ply);

	const int op5 = st.cntT[T5][op];
	if (op5)
		return op5 > 1 ? mated_in(ss->ply + 1) : VALUE_ZERO;

	if (st.cntT[TH4][us])
		return mate_in(ss->ply + 2);

	// Each square counts only under its strongest threat type.
	if ((st.cntT[TDH3][us] || st.cntT[T4H3][us]) && !st.cntT[T4][op] && !st.cntT[T4H3][op] && !st.cntT[TH4][op])
		return mate_in(ss->ply + 4);

	return VALUE_ZERO;
}

// Evaluate immediate terminal or forced-mate status after playing `sq` from `pos`,
// following any single forced T5 reply chain (matching search() Step 2 priority without
// copying Position). Sets `*outUnresolvedT5 = true` if the chain hits its ply cap while
// a forced T5 reply still remains; returns VALUE_NONE when not immediately decided.
static Value immediate_child_terminal_score(Position& pos, Square sq, bool* outUnresolvedT5 = nullptr) {
	if (outUnresolvedT5)
		*outUnresolvedT5 = false;
	if (!pos.isLegalMove(sq))
		return VALUE_NONE;
	const Piece us = pos.side_to_move();
	const FType moveFT = pos.type(us, sq);
	if (moveFT == T5)
		return mate_in(0);

	constexpr int MAX_FORCED_T5_PLIES = 16;
	Stack miniStack[MAX_FORCED_T5_PLIES + 2] = {};
	miniStack[0].ply = 0;
	miniStack[0].moveFT[us] = moveFT;

	int madeMoves = 0;
	pos.make_move(sq);
	++madeMoves;

	Value result = VALUE_NONE;
	for (int ply = 1; ply <= MAX_FORCED_T5_PLIES; ++ply) {
		if (pos.full()) {
			result = VALUE_DRAW;
			break;
		}
		miniStack[ply].ply = static_cast<int16_t>(ply);
		const Value childMate = checkMate(&miniStack[ply], pos);
		if (childMate != VALUE_ZERO) {
			result = (ply & 1) ? -childMate : childMate;
			break;
		}
		const StateInfo& cst = pos.st();
		const Piece cUs = pos.side_to_move();
		const Piece cOp = ~cUs;
		if (cst.cntT[T5][cOp] != 1)
			break;
		if (ply == MAX_FORCED_T5_PLIES) {
			if (outUnresolvedT5)
				*outUnresolvedT5 = true;
			break;
		}
		Square defSq = Square::NONE;
		if (!pos.notin(cst.T5Square) && pos[cst.T5Square] == Empty && pos.type(cOp, cst.T5Square) == T5) {
			defSq = cst.T5Square;
		} else {
			for (int x = cst.range.x1; x <= cst.range.x2 && defSq == Square::NONE; ++x) {
				for (int y = cst.range.y1; y <= cst.range.y2; ++y) {
					if (Square s(x, y); pos[s] == Empty && pos.type(cOp, s) == T5) {
						defSq = s;
						break;
					}
				}
			}
		}
		if (defSq == Square::NONE || !pos.isLegalMove(defSq))
			break;
		miniStack[ply].moveFT[cUs] = pos.type(cUs, defSq);
		pos.make_move(defSq);
		++madeMoves;
	}

	while (madeMoves-- > 0)
		pos.undo();
	return result;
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

// Exact half-away-from-zero rounding for small non-negative floats (matching
// `std::lround`) without a `lroundf@plt` libm call in the inner LMR loop.
// Note: `int(x + 0.5f)` is NOT equivalent at `x = 0.5f - ulp` (rounds up to 1.0f),
// whereas checking `x - floor(x) >= 0.5f` preserves exact IEEE-754 tie behavior.
inline int roundNonNegativeToInt(float value) {
	assert(value >= 0.0f);
	const int floored = static_cast<int>(value);
	return floored + (value - static_cast<float>(floored) >= 0.5f);
}

// Compute the per-node Late Move Pruning threshold once before entering the move loop.
inline float computeLmpLimit(Depth depth, bool improving, int nnuePruning, int moveCountScale,
							 const SearchParams& params) {
	const float lmpMul = nnuePruning == 1 ? 2.0f : 1.0f;
	const float lmpBaseLimit = (params.lmpDepthCoeff * 0.1f * depth + params.lmpBase) * lmpMul;
	return lmpBaseLimit / (2 - improving) * (moveCountScale / 100.0f);
}

bool should_apply_policy_lmr(bool moveFromPicker, bool mpHasPolicyScore, Depth depth, int moveCount, bool rootNode,
							 int opT5, Depth newDepth) {
	return moveFromPicker && mpHasPolicyScore && depth >= 4 && moveCount > 1 + rootNode && !opT5 && newDepth > 1;
}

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

	Depth policyReduction = static_cast<Depth>(roundNonNegativeToInt(2.0f * rPly));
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
	const int perHalfPly = hasTtMove ? params.futilityTtSlope : params.futilitySlope;
	const int effDepth = std::max<int>(0, depth - 2 - (improving ? 1 : 0));
	const int futBase = params.futilityBase + perHalfPly * effDepth;
	const int futMul = nnuePruning == 1 ? 2 : 1;
	return futBase * futMul * futilityScale / 100;
}

PreviousSearchContext resolve_previous_search_context(const Position& currentPos,
													  const std::vector<Square>& previousMoves, Piece previousSide,
													  Value previousScore, Value previousAverageScore,
													  double previousTimeReduction) {
	if (previousSide != P1 && previousSide != P2)
		return {};

	const int prevCount = static_cast<int>(previousMoves.size());
	const int curCount = currentPos.cntMove();
	if (curCount < prevCount || curCount > prevCount + 2)
		return {};

	for (int i = 0; i < prevCount; ++i) {
		if (currentPos.moveAt(i) != previousMoves[i])
			return {};
	}

	if (currentPos.side_to_move() == previousSide)
		return {previousScore, previousAverageScore, previousTimeReduction};

	auto flipScore = [](Value v) -> Value {
		return (v == VALUE_INFINITE || v == -VALUE_INFINITE) ? VALUE_INFINITE : -v;
	};
	return {flipScore(previousScore), flipScore(previousAverageScore), 1.0};
}

bool can_tt_cutoff(bool pvNode, Depth ttDepth, Depth depth, Value ttValue, Value beta, Bound ttBound) {
	return !pvNode && ttDepth >= depth && is_valid(ttValue) &&
		   (ttBound & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER));
}

Square select_search_tt_move(bool rootNode, Depth completedDepth, size_t pvIdx, size_t pvLast, bool ttHit,
							 Square probedTtMove, const std::vector<RootMove>& rootMoves) {
	if (!rootNode)
		return ttHit ? probedTtMove : Square::NONE;
	const size_t clampedLast = std::min(pvLast, rootMoves.size());
	if (pvIdx >= clampedLast)
		return Square::NONE;
	if (completedDepth > 0) {
		if (rootMoves[pvIdx].dbBlocked || rootMoves[pvIdx].pv.empty())
			return Square::NONE;
		return rootMoves[pvIdx].pv[0];
	}
	if (rootMoves[pvIdx].dbTier >= 2 && !rootMoves[pvIdx].dbBlocked && !rootMoves[pvIdx].pv.empty())
		return rootMoves[pvIdx].pv[0];
	if (pvIdx == 0 && ttHit && probedTtMove != Square::NONE) {
		const auto begin = rootMoves.begin() + static_cast<std::ptrdiff_t>(pvIdx);
		const auto end = rootMoves.begin() + static_cast<std::ptrdiff_t>(clampedLast);
		uint8_t bestUnblockedTier = 0;
		for (auto scan = begin; scan != end; ++scan) {
			if (!scan->dbBlocked && scan->dbTier > bestUnblockedTier)
				bestUnblockedTier = scan->dbTier;
		}
		if (auto it = std::find(begin, end, probedTtMove);
			it != end && !it->dbBlocked && it->dbTier >= bestUnblockedTier)
			return probedTtMove;
	}
	return Square::NONE;
}

bool should_stop_singular_root(bool clockOnlyMode, size_t multiPV, size_t rootMoveCount, Depth doneDepth,
							   Depth firstSingularDepth, Value bestScore) {
	constexpr Depth SINGULAR_ROOT_MIN_DEPTH = 8;
	constexpr Depth SINGULAR_ROOT_CONFIRM_ITERS = 6;
	return clockOnlyMode && multiPV == 1 && rootMoveCount > 1 && firstSingularDepth > 0 &&
		   doneDepth >= SINGULAR_ROOT_MIN_DEPTH && doneDepth - firstSingularDepth >= SINGULAR_ROOT_CONFIRM_ITERS &&
		   is_valid(bestScore) && !is_loss(bestScore);
}

bool reconcile_iteration_best_pv(std::vector<RootMove>& rootMoves, bool abortedSearch, bool searchStopped,
								 int rootDepth, CompletedBestRootState& lastBest, int& lastBestMoveDepth) {
	if (rootMoves.empty())
		return false;
	const bool incompleteIteration = abortedSearch || searchStopped;
	if (incompleteIteration && rootMoves[0].score != -VALUE_INFINITE && is_loss(rootMoves[0].score)) {
		if (lastBest.pv.empty() || lastBest.pv[0] == Square::NONE) {
			rootMoves[0].score = -VALUE_INFINITE;
			rootMoves[0].uciScore = -VALUE_INFINITE;
			rootMoves[0].averageScore = -VALUE_INFINITE;
			rootMoves[0].selDepth = 0;
			rootMoves[0].scoreLowerbound = false;
			rootMoves[0].scoreUpperbound = false;
			if (!rootMoves[0].pv.empty())
				rootMoves[0].pv.resize(1);
			return true;
		}
		auto it = std::find_if(rootMoves.begin(), rootMoves.end(),
							   [pv = lastBest.pv[0]](const auto& rm) { return rm == pv; });
		if (it != rootMoves.end() && it->dbBlocked) {
			// Never roll back to a candidate now known to be recursively blocked by DB.
			return false;
		}
		if (it != rootMoves.end())
			std::rotate(rootMoves.begin(), it, it + 1);
		rootMoves[0].pv = lastBest.pv;
		rootMoves[0].score = lastBest.score;
		rootMoves[0].uciScore = lastBest.uciScore;
		rootMoves[0].averageScore = lastBest.averageScore;
		rootMoves[0].selDepth = lastBest.selDepth;
		rootMoves[0].scoreLowerbound = lastBest.scoreLowerbound;
		rootMoves[0].scoreUpperbound = lastBest.scoreUpperbound;
		rootMoves[0].dbSyntheticScore = lastBest.dbSyntheticScore;
		return true;
	}
	if (!incompleteIteration && !rootMoves[0].pv.empty() && rootMoves[0].pv[0] != Square::NONE) {
		if (lastBest.pv.empty() || rootMoves[0].pv[0] != lastBest.pv[0])
			lastBestMoveDepth = rootDepth;
		lastBest.pv = rootMoves[0].pv;
		lastBest.score = rootMoves[0].score;
		lastBest.uciScore = rootMoves[0].uciScore;
		lastBest.averageScore = rootMoves[0].averageScore;
		lastBest.selDepth = rootMoves[0].selDepth;
		lastBest.scoreLowerbound = rootMoves[0].scoreLowerbound;
		lastBest.scoreUpperbound = rootMoves[0].scoreUpperbound;
		lastBest.dbSyntheticScore = rootMoves[0].dbSyntheticScore;
	}
	return false;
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

void complete_pv_from_tt(const Position& rootPos, const TranspositionTable& tt, std::vector<Square>& pv) {
	if (pv.empty() || !pv.front().is_ok())
		return;

	constexpr size_t MAX_COMPLETE_PV_LEN = 64;
	Position pos(rootPos);

	bool inForcedMateTail = false;
	size_t validLen = 0;
	for (Square sq : pv) {
		if (!sq.is_ok() || !pos.isLegalMove(sq) || pos.full())
			return;
		const Piece us = pos.side_to_move();
		const Piece op = ~us;
		const StateInfo& st = pos.st();
		const FType ft = pos.type(us, sq);
		const bool winsNow = ft == T5;
		if (!winsNow) {
			if (st.cntT[T5][op] > 1)
				inForcedMateTail = true;
			else if (st.cntT[T5][op] == 0 &&
					 (pos.hasEffectiveTH4(us, sq) || (us == P2 && RenjuRule::isWhiteForbiddenPointKill(pos, sq)) ||
					  ((ft == T4H3 || ft == TDH3) && !st.cntT[T4][op] && !st.cntT[T4H3][op] && !st.cntT[TH4][op] &&
					   RenjuRule::allowsFourThreeMateShortcut(pos, us))))
				inForcedMateTail = true;
		}
		pos.make_move(sq);
		++validLen;
		if (winsNow) {
			pv.resize(validLen);
			return;
		}
	}

	auto findSquareOfType = [&](Piece side, FType target) -> Square {
		const int sz = pos.gameSize();
		for (int x = 0; x < sz; ++x) {
			for (int y = 0; y < sz; ++y) {
				const Square sq(x, y);
				if (pos.isLegalMove(sq) && pos.type(side, sq) == target)
					return sq;
			}
		}
		return Square::NONE;
	};

	auto findEffectiveTH4 = [&](Piece side) -> Square {
		const int sz = pos.gameSize();
		for (int x = 0; x < sz; ++x) {
			for (int y = 0; y < sz; ++y) {
				const Square sq(x, y);
				if (pos.isLegalMove(sq) && pos.hasEffectiveTH4(side, sq))
					return sq;
			}
		}
		return Square::NONE;
	};

	auto isLegalTtMove = [&](Square sq) -> bool {
		if (!sq.is_ok() || !pos.isLegalMove(sq))
			return false;
		const Piece us = pos.side_to_move();
		const Piece op = ~us;
		const StateInfo& st = pos.st();
		if (st.cntT[T5][us])
			return pos.type(us, sq) == T5;
		if (st.cntT[T5][op])
			return pos.type(op, sq) == T5;
		if (pos.effectiveTH4Count(us) > 0)
			return pos.hasEffectiveTH4(us, sq);
		if (pos.effectiveTH4Count(op) > 0)
			return pos.hasLegalFourOrHigherThreat(us, sq) || pos.hasFourOrHigherThreat(op, sq) ||
				   RenjuRule::isWhiteMaskedTH4Defence(pos, sq);
		return true;
	};

	while (!pos.full() && pv.size() < MAX_COMPLETE_PV_LEN) {
		const Piece us = pos.side_to_move();
		const Piece op = ~us;
		const StateInfo& st = pos.st();
		Square next = Square::NONE;

		if (st.cntT[T5][us] > 0) {
			next = findSquareOfType(us, T5);
		} else if (st.cntT[T5][op] > 0) {
			const auto [ttHit, ttData] = tt.probe_readonly(pos.key());
			if (ttHit && isLegalTtMove(ttData.move))
				next = ttData.move;
			else if (st.cntT[T5][op] == 1 && st.move != Square::NONE && pos.isLegalMove(st.T5Square) &&
					 pos.type(op, st.T5Square) == T5)
				next = st.T5Square;
			else
				next = findSquareOfType(op, T5);
			if (st.cntT[T5][op] > 1)
				inForcedMateTail = true;
		} else if (const Square zugzwangWin = RenjuRule::findWhiteZugzwangWin(pos); zugzwangWin != Square::NONE) {
			next = zugzwangWin;
			inForcedMateTail = true;
		} else if (pos.effectiveTH4Count(us) > 0) {
			next = findEffectiveTH4(us);
			inForcedMateTail = true;
		} else if (const Square forbidWin = (us == P2) ? RenjuRule::findWhiteForbiddenPointWin(pos) : Square::NONE;
				   forbidWin != Square::NONE) {
			next = forbidWin;
			inForcedMateTail = true;
		} else if ((st.cntT[T4H3][us] > 0 || st.cntT[TDH3][us] > 0) && !st.cntT[T4][op] && !st.cntT[T4H3][op] &&
				   !st.cntT[TH4][op] && RenjuRule::allowsFourThreeMateShortcut(pos, us)) {
			next = st.cntT[T4H3][us] > 0 ? findSquareOfType(us, T4H3) : findSquareOfType(us, TDH3);
			inForcedMateTail = true;
		} else {
			const auto [ttHit, ttData] = tt.probe_readonly(pos.key());
			if (ttHit && isLegalTtMove(ttData.move)) {
				next = ttData.move;
			} else if (const int opTH4 = pos.effectiveTH4Count(op);
					   opTH4 > 0 &&
					   (inForcedMateTail || (opTH4 >= 3 && !st.cntT[T4][us] && !st.cntT[T4H3][us] &&
											 !st.cntT[TH4][us] && RenjuRule::canAssumeNoOwnForcing(pos, us)))) {
				next = findEffectiveTH4(op);
				inForcedMateTail = true;
			}
		}

		if (!next.is_ok() || !pos.isLegalMove(next))
			break;
		const bool winsNow = pos.type(us, next) == T5;
		pv.push_back(next);
		pos.make_move(next);
		if (winsNow)
			break;
	}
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
	const Database::Rule rootDbRule = Database::from_rule(rootPos.rule());
	dbMaxStones = dbClient.attached() ? dbClient.get_storage()->max_stones(rootDbRule) : 0;
	// In readonly mode, pos.cntMove() only increases down the search tree, so once
	// rootPos.cntMove() reaches or exceeds the DB's deepest stored position for this rule,
	// no descendant node can hit and search() cannot cut, adjust PV, or write.
	dbSearchActive = dbClient.attached() && (!dbConfig.readonly || rootPos.cntMove() < static_cast<int>(dbMaxStones));

	// Non-main threads go directly to iterative_deepening()
	if (!is_mainthread()) {
		iterative_deepening();
		return;
	}

	main_manager()->tm.init(limits, rootPos.side_to_move(), params, rootPos.cntMove());
	{
		const PreviousSearchContext prevCtx = resolve_previous_search_context(
			rootPos, main_manager()->previousRootMoves, main_manager()->bestPreviousSide,
			main_manager()->bestPreviousScore, main_manager()->bestPreviousAverageScore,
			main_manager()->previousTimeReduction);
		main_manager()->bestPreviousScore = prevCtx.previousScore;
		main_manager()->bestPreviousAverageScore = prevCtx.previousAverageScore;
		main_manager()->previousTimeReduction = prevCtx.previousTimeReduction;
	}
	tt.new_search();

	auto recordRootContext = [&]() {
		main_manager()->bestPreviousSide = rootPos.side_to_move();
		main_manager()->previousRootMoves.resize(rootPos.cntMove());
		for (int i = 0; i < rootPos.cntMove(); ++i)
			main_manager()->previousRootMoves[i] = rootPos.moveAt(i);
	};

	if (rootPos.cntMove() == 0 && limits.swap1) {
		const Square openingMove = Opening::swap1BalanceMove(rootPos.gameSize());
		rootMoves.assign(1, RootMove(openingMove));
		RootMove& opening = rootMoves.front();
		opening.score = opening.previousScore = opening.averageScore = opening.uciScore = VALUE_ZERO;
		main_manager()->bestPreviousScore = VALUE_ZERO;
		main_manager()->bestPreviousAverageScore = VALUE_ZERO;
		main_manager()->previousTimeReduction = 1.0;
		recordRootContext();
		main_manager()->updates.onUpdateFull({1, VALUE_ZERO, 1, 1, {}, 0, 0, 0, opening.pv});
		main_manager()->updates.onBestmove(rootMoves);
		return;
	}

	bool dbKeepSwap1 = false;
	Depth dbSwapDepth = 0;
	if (dbClient.attached() && !rootMoves.empty() && rootPos.cntMove() == 1 && limits.swapable && dbConfig.readonly &&
		int(options["MultiPV"]) == 1 && rootPos.cntMove() <= static_cast<int>(dbMaxStones)) {
		Database::DBRecord rootRec;
		if (dbClient.query(rootPos, rootRec) && !rootRec.is_null()) {
			const Database::DBLabel rootLbl = Database::normalize_label(rootRec.label);
			if (rootLbl != Database::LABEL_BLOCKMOVE) {
				const int minSwapDepth = std::max(1, dbConfig.bookMinDepth);
				const Bound rootBound = rootRec.bound();
				Value rootVal = Database::value_from_db(rootRec.value, 0);
				bool shouldInstantSwap = false;
				bool provesKeep = false;
				if (rootLbl == Database::LABEL_WIN) {
					// Move 1 (Black) wins -> White must swap immediately.
					rootVal = std::min(rootVal, mated_in(MAX_PLY - 1));
					shouldInstantSwap = true;
				} else if (rootLbl == Database::LABEL_LOSE) {
					// Move 1 (Black) loses -> White keeps and refutes.
					rootVal = std::max(rootVal, mate_in(MAX_PLY - 1));
					provesKeep = true;
				} else if (rootLbl == Database::LABEL_DRAW) {
					rootVal = VALUE_DRAW;
					provesKeep = true;
				} else if (rootRec.depth() >= minSwapDepth) {
					if (rootVal < VALUE_ZERO && (rootBound == BOUND_EXACT || rootBound == BOUND_UPPER))
						shouldInstantSwap = true;
					else if (rootVal >= VALUE_ZERO && (rootBound == BOUND_EXACT || rootBound == BOUND_LOWER))
						provesKeep = true;
				}

				if (shouldInstantSwap) {
					RootMove& swapMove = rootMoves.front();
					swapMove.score = swapMove.previousScore = swapMove.averageScore = swapMove.uciScore = rootVal;
					swapMove.swap = true;
					const Depth infoDepth = std::max<Depth>(1, Database::db_ply_to_depth(rootRec.depth()));
					completedDepth.store(infoDepth, std::memory_order_relaxed);
					completedRootScore = rootVal;
					main_manager()->bestPreviousScore = rootVal;
					main_manager()->bestPreviousAverageScore = rootVal;
					main_manager()->previousTimeReduction = 1.0;
					recordRootContext();
					main_manager()->updates.onUpdateFull({infoDepth, rootVal, 1, 1, {}, 0, 0, 0, swapMove.pv});
					main_manager()->updates.onBestmove(rootMoves);
					return;
				}
				if (provesKeep) {
					dbKeepSwap1 = true;
					dbSwapDepth = Database::is_determined_label(rootLbl)
									  ? MAX_PLY
									  : std::max<Depth>(1, Database::db_ply_to_depth(rootRec.depth()));
				}
			}
		}
	}

	Square dbWinMove = Square::NONE;
	Value dbWinValue = -VALUE_INFINITE;
	Depth dbWinDepth = 0;

	if (dbClient.attached() && !rootMoves.empty() && rootPos.cntMove() + 1 <= static_cast<int>(dbMaxStones)) {
		const Piece rootUs = rootPos.side_to_move();
		const Piece rootOp = ~rootUs;
		const bool hasImmediateFive = rootPos.st().cntT[T5][rootUs] || rootPos.st().cntT[T5][rootOp];
		auto allowedBySearchMoves = [&](Square sq) {
			if (!rootPos.isLegalMove(sq))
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
				// Child record values are from the child's side-to-move perspective (opponent of root).
				const Value term = immediate_child_terminal_score(rootPos, sq);
				const Value v = term != VALUE_NONE ? term : -Database::value_from_db(rec.value, 1);
				if (forceMove == Square::NONE || v > forceValue) {
					forceMove = sq;
					forceValue = v;
				}
			} else if (lbl == Database::LABEL_WIN && !hasImmediateFive && allowedBySearchMoves(sq) &&
					   std::find(rootMoves.begin(), rootMoves.end(), sq) != rootMoves.end()) {
				// Reject stale LABEL_WIN children contradicted by immediate terminal draw or tactical loss.
				const Value term = immediate_child_terminal_score(rootPos, sq);
				if (term != VALUE_NONE && !is_win(term))
					continue;
				// Child LABEL_WIN means the side that moved to reach the child (us) wins.
				const Value childEval = Database::value_from_db(rec.value, 1);
				const Value ourValue = term != VALUE_NONE ? term : std::max(-childEval, mate_in(MAX_PLY - 1));
				if (dbWinMove == Square::NONE || ourValue > dbWinValue) {
					dbWinMove = sq;
					dbWinValue = ourValue;
					dbWinDepth = std::max<Depth>(1, Database::db_ply_to_depth(rec.depth()));
				}
			}
		}

		if (forceMove != Square::NONE && (!limits.swapable || dbKeepSwap1)) {
			rootMoves.assign(1, RootMove(forceMove));
			RootMove& forced = rootMoves.front();
			forced.score = forced.previousScore = forced.averageScore = forced.uciScore = forceValue;
			completedDepth.store(1, std::memory_order_relaxed);
			completedRootScore = forceValue;
			main_manager()->bestPreviousScore = forceValue;
			main_manager()->bestPreviousAverageScore = forceValue;
			main_manager()->previousTimeReduction = 1.0;
			recordRootContext();
			main_manager()->updates.onUpdateFull({1, forceValue, 1, 1, {}, 0, 0, 0, forced.pv});
			main_manager()->updates.onBestmove(rootMoves);
			return;
		}

		// Order root moves into 4 tiers so proven wins and normal DB lines are searched first,
		// unknown moves stay ahead of proven losses, and proven LABEL_LOSE children go last:
		//   3 = LABEL_WIN, 2 = evaluated DB move / draw, 1 = unknown, 0 = LABEL_LOSE.
		struct DbMoveRank {
			Square sq;
			int tier;
			Value score;
		};
		std::vector<DbMoveRank> dbOrder;
		dbOrder.reserve(childRecords.size());
		for (const auto& [sq, rec] : childRecords) {
			const Database::DBLabel lbl = Database::normalize_label(rec.label);
			if (lbl == Database::LABEL_NULL || lbl == Database::LABEL_BLOCKMOVE || !rootPos.isLegalMove(sq))
				continue;
			int tier = 2;
			Value ourEst = -Database::value_from_db(rec.value, 1);
			if (lbl == Database::LABEL_WIN) {
				const Value term = immediate_child_terminal_score(rootPos, sq);
				if (term != VALUE_NONE && !is_win(term)) {
					tier = is_loss(term) ? 0 : 2;
					ourEst = term;
				} else {
					tier = 3;
					ourEst = term != VALUE_NONE ? term : std::max(ourEst, mate_in(MAX_PLY - 1));
				}
			} else if (lbl == Database::LABEL_LOSE) {
				tier = 0;
				ourEst = std::min(ourEst, mated_in(MAX_PLY - 1));
			} else if (lbl == Database::LABEL_DRAW) {
				ourEst = VALUE_DRAW;
			}
			dbOrder.push_back({sq, tier, ourEst});
		}
		if (!dbOrder.empty()) {
			auto dbRankOf = [&](Square sq) -> std::pair<int, Value> {
				for (const auto& entry : dbOrder) {
					if (entry.sq == sq)
						return {entry.tier, entry.score};
				}
				return {1, VALUE_ZERO};
			};
			std::stable_sort(rootMoves.begin(), rootMoves.end(), [&](const RootMove& a, const RootMove& b) {
				const auto ra = dbRankOf(a.pv[0]);
				const auto rb = dbRankOf(b.pv[0]);
				if (ra.first != rb.first)
					return ra.first > rb.first;
				return ra.second > rb.second;
			});
			for (RootMove& rm : rootMoves)
				rm.dbTier = !rm.pv.empty() ? static_cast<uint8_t>(dbRankOf(rm.pv[0]).first) : uint8_t(1);
			// Align dbWinMove with rootMoves[0] on equal-score ties so dbWinMove is always
			// searched first at iteration 1 and gets full verification before any promotion.
			if (dbWinMove != Square::NONE && !rootMoves.empty() && rootMoves[0].dbTier == 3 &&
				rootMoves[0].pv[0] != dbWinMove) {
				const Square topWinSq = rootMoves[0].pv[0];
				for (const auto& [sq, rec] : childRecords) {
					if (sq == topWinSq && Database::normalize_label(rec.label) == Database::LABEL_WIN) {
						const Value term = immediate_child_terminal_score(rootPos, sq);
						const Value childEval = Database::value_from_db(rec.value, 1);
						dbWinMove = sq;
						dbWinValue = term != VALUE_NONE ? term : std::max(-childEval, mate_in(MAX_PLY - 1));
						dbWinDepth = std::max<Depth>(1, Database::db_ply_to_depth(rec.depth()));
						break;
					}
				}
			}
			// Mirror DB-ordered rootMoves (including dbTier tags) to sleeping helper workers
			// before threads.start_searching() wakes them.
			for (auto& th : threads) {
				if (th->worker.get() != this)
					th->worker->rootMoves = rootMoves;
			}

			// If both the root position and its best child have deep exact DB evaluations
			// and the best child preserves the root evaluation (within 10 cp), play it
			// directly as a verified opening-book move to save clock and preserve deep opening accuracy.
			Database::DBRecord rootRec;
			if (!hasImmediateFive && dbWinMove == Square::NONE && dbConfig.readonly && dbConfig.bookMinDepth > 0 &&
				(!limits.swapable || dbKeepSwap1) && int(options["MultiPV"]) == 1 && dbClient.query(rootPos, rootRec) &&
				rootRec.bound() == BOUND_EXACT && !rootRec.is_null() && rootRec.depth() >= dbConfig.bookMinDepth) {
				const Database::DBLabel rootLbl = Database::normalize_label(rootRec.label);
				Value rootVal = Database::value_from_db(rootRec.value, 0);
				if (rootLbl == Database::LABEL_DRAW)
					rootVal = VALUE_DRAW;
				else if (rootLbl == Database::LABEL_LOSE)
					rootVal = std::max(rootVal, mate_in(MAX_PLY - 1));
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
					if (!allowedBySearchMoves(sq) ||
						std::find(rootMoves.begin(), rootMoves.end(), sq) == rootMoves.end())
						continue;
					const Value term = immediate_child_terminal_score(rootPos, sq);
					if (lbl == Database::LABEL_WIN && term != VALUE_NONE && !is_win(term))
						continue;
					Value ourVal = -Database::value_from_db(rec.value, 1);
					if (term != VALUE_NONE)
						ourVal = term;
					else if (lbl == Database::LABEL_WIN)
						ourVal = std::max(ourVal, mate_in(MAX_PLY - 1));
					else if (lbl == Database::LABEL_DRAW)
						ourVal = VALUE_DRAW;
					if (bestBookMove == Square::NONE || ourVal > bestBookVal) {
						bestBookMove = sq;
						bestBookVal = ourVal;
						bestBookDepth = rec.depth();
					}
				}
				const Value minBookVal = limits.swapable ? std::max<Value>(VALUE_ZERO, rootVal - 10) : rootVal - 10;
				if (bestBookMove != Square::NONE && bestBookVal >= minBookVal) {
					rootMoves.assign(1, RootMove(bestBookMove));
					RootMove& bookMove = rootMoves.front();
					bookMove.score = bookMove.previousScore = bookMove.averageScore = bookMove.uciScore = bestBookVal;
					const Depth infoDepth = std::max<Depth>(1, Database::db_ply_to_depth(bestBookDepth));
					completedDepth.store(infoDepth, std::memory_order_relaxed);
					completedRootScore = bestBookVal;
					main_manager()->bestPreviousScore = bestBookVal;
					main_manager()->bestPreviousAverageScore = bestBookVal;
					main_manager()->previousTimeReduction = 1.0;
					recordRootContext();
					main_manager()->updates.onUpdateFull({infoDepth, bestBookVal, 1, 1, {}, 0, 0, 0, bookMove.pv});
					main_manager()->updates.onBestmove(rootMoves);
					return;
				}
			}
		}
	}

	if (rootMoves.empty()) {
		rootMoves.emplace_back(Square::NONE);
		// A full board or all-DB-blocked root position is a draw, not a failed tactical search.
		// Keep Renju Black's zero-legal-move positions as -VALUE_MATE by checking rootAllBlockedByDb
		// explicitly. Store the terminal result in RootMove so bestmove and protocol consumers match.
		const Value terminalScore = (rootPos.full() || rootAllBlockedByDb) ? VALUE_DRAW : -VALUE_MATE;
		RootMove& terminalMove = rootMoves.front();
		terminalMove.score = terminalScore;
		terminalMove.previousScore = terminalScore;
		terminalMove.averageScore = terminalScore;
		terminalMove.uciScore = terminalScore;
		main_manager()->updates.onUpdateNoMoves({0, terminalScore});
	} else if (limits.use_time_management() && !limits.depth && !limits.nodes && !limits.movetime && !limits.swapable &&
			   int(options["MultiPV"]) == 1 && rootMoves.size() == 1) {
		// In game-clock mode, time carries over to future branch points, so play a single
		// forced move immediately. Probe immediate terminal status and TT for a real score;
		// on a TT miss report VALUE_NONE (score omitted in UCI) rather than a noisy depth-1 eval.
		const Piece us = rootPos.side_to_move();
		RootMove& rm = rootMoves.front();
		const Square forcedMove = rm.pv.front();
		const FType moveFT = rootPos.type(us, forcedMove);
		Value fastScore = VALUE_NONE;
		Depth fastDepth = 0;
		std::string_view fastBound{};

		if (moveFT == T5) {
			fastScore = mate_in(0);
			fastDepth = 1;
		} else {
			rootPos.make_move(forcedMove);
			if (rootPos.full()) {
				fastScore = VALUE_DRAW;
				fastDepth = 1;
			} else {
				Stack miniStack[2] = {};
				miniStack[0].ply = 0;
				miniStack[0].moveFT[us] = moveFT;
				miniStack[1].ply = 1;
				const Value childMate = checkMate(&miniStack[1], rootPos);
				if (childMate != VALUE_ZERO) {
					fastScore = -childMate;
					fastDepth = 1;
				} else {
					const auto [ttHit, ttData, ttWriter] = tt.probe(rootPos.key());
					(void)ttWriter;
					if (ttHit && is_valid(ttData.value)) {
						const Value rootVal = -value_from_tt(ttData.value, 1);
						if (ttData.bound == BOUND_EXACT && (ttData.depth >= 4 || is_decisive(rootVal))) {
							fastScore = rootVal;
							fastDepth = std::max<Depth>(1, ttData.depth);
						} else if (is_win(rootVal) && (ttData.bound & BOUND_UPPER)) {
							fastScore = rootVal;
							fastDepth = std::max<Depth>(1, ttData.depth);
							fastBound = "lowerbound";
						} else if (is_loss(rootVal) && (ttData.bound & BOUND_LOWER)) {
							fastScore = rootVal;
							fastDepth = std::max<Depth>(1, ttData.depth);
							fastBound = "upperbound";
						}
					}
				}
			}
			rootPos.undo();
		}

		if (is_valid(fastScore)) {
			complete_pv_from_tt(rootPos, tt, rm.pv);
			rm.score = fastScore;
			rm.previousScore = fastScore;
			rm.averageScore = fastScore;
			rm.uciScore = fastScore;
			rm.scoreLowerbound = (fastBound == "lowerbound");
			rm.scoreUpperbound = (fastBound == "upperbound");
			completedDepth.store(fastDepth, std::memory_order_relaxed);
			completedRootScore = fastScore;
			if (fastBound.empty()) {
				main_manager()->bestPreviousScore = fastScore;
				main_manager()->bestPreviousAverageScore = fastScore;
				recordRootContext();
			} else {
				main_manager()->bestPreviousScore = VALUE_INFINITE;
				main_manager()->bestPreviousAverageScore = VALUE_INFINITE;
				main_manager()->bestPreviousSide = Empty;
				main_manager()->previousRootMoves.clear();
			}
		} else {
			rm.score = -VALUE_INFINITE;
			rm.uciScore = VALUE_NONE;
			completedDepth.store(0, std::memory_order_relaxed);
			completedRootScore = VALUE_NONE;
			main_manager()->bestPreviousScore = VALUE_INFINITE;
			main_manager()->bestPreviousAverageScore = VALUE_INFINITE;
			main_manager()->bestPreviousSide = Empty;
			main_manager()->previousRootMoves.clear();
		}
		main_manager()->previousTimeReduction = 1.0;
		main_manager()->updates.onUpdateFull({fastDepth, fastScore, 0, 1, fastBound, 1, 0, 0, rm.pv});
		main_manager()->updates.onBestmove(rootMoves);
		return;
	} else {
		threads.start_searching(); // start non-main threads
		iterative_deepening();	   // main thread start searching
	}

	// When we reach the maximum depth
	// Stop the threads if not already stopped
	threads.stop = true;

	// Wait until all threads have finished
	threads.wait_for_search_finished();

	// Propagate any recursively DB-blocked root candidate discovered by any worker thread across
	// all threads so neither get_best_thread(), dbWinMove promotion, nor final bestmove can ever
	// select a blocked candidate (or a stale finite score when every root move is blocked).
	const Square preFilterMainBest =
		(!rootMoves.empty() && !rootMoves[0].pv.empty()) ? rootMoves[0].pv[0] : Square::NONE;
	const Value preFilterMainScore = !rootMoves.empty() ? rootMoves[0].score : -VALUE_INFINITE;
	const size_t preFilterMainMultiPV = activeMultiPV;
	if (dbClient.attached()) {
		std::vector<Worker*> allWorkers;
		allWorkers.reserve(threads.size());
		for (const auto& th : threads)
			allWorkers.push_back(th->worker.get());
		reconcile_blocked_root_moves(allWorkers);
	}

	Worker* bestThread = this;

	if (int(options["MultiPV"]) == 1 && rootMoves[0].pv[0] != Square::NONE &&
		(!dbClient.attached() || dbConfig.readonly))
		bestThread = threads.get_best_thread()->worker.get();

	bool promotedDbWin = false;
	if (dbWinMove != Square::NONE && !bestThread->rootMoves.empty() &&
		bestThread->rootMoves[0].score < VALUE_MATE_IN_MAX_PLY) {
		bool dbWinVisited = false;
		bool dbWinCompleted = false;
		bool dbWinBlocked = false;
		bool dbWinProvedLoss = false;
		for (const auto& th : threads) {
			const auto& rms = th->worker->rootMoves;
			auto thIt = std::find(rms.begin(), rms.end(), dbWinMove);
			if (thIt != rms.end()) {
				if (thIt->dbVisited)
					dbWinVisited = true;
				if (thIt->dbCompleted)
					dbWinCompleted = true;
				if (thIt->dbBlocked) {
					dbWinBlocked = true;
					break;
				}
				if (thIt->dbWinRefuted || (thIt->score != -VALUE_INFINITE && is_loss(thIt->score)))
					dbWinProvedLoss = true;
			}
		}
		bool dbWinUnresolvedT5 = false;
		const Value dbWinTerm = immediate_child_terminal_score(rootPos, dbWinMove, &dbWinUnresolvedT5);
		const bool dbWinTermInvalid = (dbWinTerm != VALUE_NONE && !is_win(dbWinTerm));
		if (!dbWinProvedLoss && !dbWinTermInvalid && rootPos.isLegalMove(dbWinMove)) {
			// Check whether TT already records a proved opponent win (our loss) at rootPos + dbWinMove
			// from an earlier search so short-budget follow-ups never resurrect a refuted DB win.
			rootPos.make_move(dbWinMove);
			const auto [ttHit, ttData] = tt.probe_readonly(rootPos.key());
			rootPos.undo();
			if (ttHit && is_valid(ttData.value)) {
				const Value childVal = value_from_tt(ttData.value, 1);
				if (is_win(childVal) && (ttData.bound & BOUND_LOWER))
					dbWinProvedLoss = true;
			}
		}
		const bool dbWinVerified = dbWinUnresolvedT5 ? dbWinCompleted : dbWinVisited;
		if (dbWinVerified && !dbWinBlocked && !dbWinProvedLoss && !dbWinTermInvalid) {
			auto it = std::find(bestThread->rootMoves.begin(), bestThread->rootMoves.end(), dbWinMove);
			if (it != bestThread->rootMoves.end()) {
				it->score = it->uciScore = dbWinValue;
				it->scoreLowerbound = it->scoreUpperbound = false;
				if (it->pv.empty())
					it->pv.push_back(dbWinMove);
				std::stable_sort(bestThread->rootMoves.begin(), bestThread->rootMoves.end());
				const Depth prevDone = bestThread->completedDepth.load(std::memory_order_relaxed);
				bestThread->completedDepth.store(std::max<Depth>(prevDone, dbWinDepth), std::memory_order_relaxed);
				bestThread->completedRootScore = dbWinValue;
				promotedDbWin = true;
			}
		}
	}

	const bool demotedBlockedBest = should_republish_reconciled_root_pv(
		bestThread == this, preFilterMainBest, preFilterMainScore, preFilterMainMultiPV, rootMoves, activeMultiPV);

	const bool hasScoredRootMove =
		bestThread->rootMoves[0].pv[0] != Square::NONE && bestThread->rootMoves[0].score != -VALUE_INFINITE;
	if (hasScoredRootMove) {
		main_manager()->bestPreviousScore = bestThread->rootMoves[0].score;
		main_manager()->bestPreviousAverageScore = bestThread->rootMoves[0].averageScore != -VALUE_INFINITE
													   ? bestThread->rootMoves[0].averageScore
													   : VALUE_INFINITE;
		recordRootContext();
	} else {
		main_manager()->bestPreviousScore = VALUE_INFINITE;
		main_manager()->bestPreviousAverageScore = VALUE_INFINITE;
		main_manager()->bestPreviousSide = Empty;
		main_manager()->previousRootMoves.clear();
		main_manager()->previousTimeReduction = 1.0;
	}

	// Send again PV info if we have a new best thread, promoted a DB winning move, or rolled back
	// an incomplete iteration's unproven loss to the last completed depth (republish only
	// the restored primary PV line so untouched completed MultiPV lines keep their depth).
	if (bestThread != this || promotedDbWin || demotedBlockedBest)
		main_manager()->pv(*bestThread, threads, tt,
						   std::max<Depth>(1, bestThread->completedDepth.load(std::memory_order_relaxed)));
	else if (rolledBackBestPv && completedDepth.load(std::memory_order_relaxed) > 0 &&
			 rootMoves[0].score != -VALUE_INFINITE)
		main_manager()->pv(*this, threads, tt, completedDepth.load(std::memory_order_relaxed), 1);

	// Complete the winning thread's final PV only after get_best_thread() has already selected
	// bestThread using raw search PV lengths, so final bestmove PV matches the last published info PV.
	if (hasScoredRootMove && !bestThread->rootAllBlockedByDb)
		complete_pv_from_tt(bestThread->rootPos, tt, bestThread->rootMoves[0].pv);

	if (limits.swapable && !bestThread->rootMoves.empty() && bestThread->rootMoves[0].pv[0] != Square::NONE) {
		const Depth finalDoneDepth = bestThread->completedDepth.load(std::memory_order_relaxed);
		const bool keepByDeeperDb = dbKeepSwap1 && finalDoneDepth < dbSwapDepth;
		if (!keepByDeeperDb && Opening::shouldSwap1(rootPos, finalDoneDepth, bestThread->completedRootScore))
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
			if (th->id() != threadIdx && th->worker->completedDepth.load(std::memory_order_relaxed) + 1 >= nextDepth)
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

	CompletedBestRootState lastBest;

	int alpha, beta;
	int bestValue = -VALUE_INFINITE;
	double totBestMoveChanges = 0;
	int lastBestMoveDepth = 0;
	double timeReduction = 1.0;
	int delta;

	// Allocate sentinels around the real search stack. Root search reads
	// ss-2 for the improving heuristic, while continuation logic may need a
	// larger negative prefix; ss+2 leaves room for child initialization.
	constexpr int STACK_PREFIX = 7;
	constexpr int STACK_SUFFIX = 2;
	Stack stack[MAX_PLY + STACK_PREFIX + STACK_SUFFIX] = {};
	// Separate PV buffers keep `Stack` compact (24 B/ply) while giving every ply
	// its own writable line so callers can safely copy `(ss + 1)->pv`.
	std::array<Square, MAX_PLY + 1> pvTable[MAX_PLY + STACK_SUFFIX] = {};
	Stack* ss = stack + STACK_PREFIX;

	Value evalMinus1 = VALUE_NONE;
	Value evalMinus2 = VALUE_NONE;
	if (rootPos.cntMove() >= 1) {
		// Evaluate prior plies on a copy so rootPos keeps any root-level candidate
		// expansion (border openings / Swap1) untouched.
		Position prevPos(rootPos);
		prevPos.undo();
		evalMinus1 = staticEval(prevPos, params);
		if (prevPos.cntMove() >= 1) {
			prevPos.undo();
			evalMinus2 = staticEval(prevPos, params);
		}
	}
	(ss - 1)->staticEval = evalMinus1;
	(ss - 2)->staticEval = evalMinus2;

	for (int i = 0; i <= MAX_PLY + 1; ++i) {
		(ss + i)->ply = static_cast<int16_t>(i);
		(ss + i)->pv = pvTable[i].data();
		(ss + i)->excludedMove = Square::NONE;
		(ss + i)->dbValueDepth = INT16_MIN;
		(ss + i)->dbFlags = 0;
	}

	size_t multiPV = size_t(options["MultiPV"]);
	multiPV = std::min(multiPV, rootMoves.size());
	activeMultiPV = multiPV;

	const int maxDepth = limits.depth > 0 ? std::min(limits.depth, 199) : 199;
	Depth firstSingularDepth = 0;
	Square singularMove = Square::NONE;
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
		bool iterationCompleted = true;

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
			bool remainingBlocked = false;
			while (true) {
				// Adjust the effective depth searched, but ensure at least one
				// effective increment for every four searchAgain steps (see issue #2717).
				int adjustedDepth = std::max(1, rootDepth - failedHighCnt / 4);
				rootDelta = beta - alpha;

				bestValue = search(Root, rootPos, ss, alpha, beta, adjustedDepth, false);
				if (bestValue == -VALUE_BLOCKED) {
					// Every remaining root candidate in [pvIdx, pvLast) is recursively blocked by DB.
					// Never promote a blocked line above valid earlier PVs; truncate MultiPV to [0, pvIdx).
					for (size_t k = pvIdx; k < pvLast; ++k) {
						rootMoves[k].score = rootMoves[k].uciScore = rootMoves[k].previousScore = -VALUE_INFINITE;
						rootMoves[k].scoreLowerbound = rootMoves[k].scoreUpperbound = false;
						rootMoves[k].dbBlocked = true;
						if (!rootMoves[k].pv.empty())
							rootMoves[k].pv.resize(1);
					}
					multiPV = pvIdx;
					activeMultiPV = multiPV;
					remainingBlocked = true;
					break;
				}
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
				if (threads.stop) {
					iterationCompleted = false;
					break;
				}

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

			if (remainingBlocked) {
				if (mainThread && !threads.stop && multiPV > 0)
					main_manager()->pv(*this, threads, tt, rootDepth, multiPV);
				break;
			}

			// Sort the PV lines searched so far and publish a protocol update
			std::stable_sort(rootMoves.begin() + pvFirst, rootMoves.begin() + pvIdx + 1);

			const bool rootMoveIsLoss = (rootMoves[0].score != -VALUE_INFINITE && is_loss(rootMoves[0].score)) ||
										(rootMoves[0].uciScore != -VALUE_INFINITE && is_loss(rootMoves[0].uciScore));
			if (mainThread &&
				(threads.stop || pvIdx + 1 == multiPV)
				// A thread that stopped mid-iteration can have mated-in PV and
				// score that cannot be trusted, i.e. it can be delayed or refuted
				// if we would have had time to fully search other root-moves. Thus
				// we suppress this output and below pick a proven score/PV for this
				// thread (from the previous iteration).
				&& !(!iterationCompleted && rootMoveIsLoss))
				main_manager()->pv(*this, threads, tt, rootDepth);

			if (threads.stop) {
				if (pvIdx + 1 < multiPV)
					iterationCompleted = false;
				break;
			}
		}

		const bool iterationIncomplete = !iterationCompleted;
		if (!iterationIncomplete) {
			completedDepth.store(rootDepth, std::memory_order_relaxed);
			if (!rootMoves.empty())
				completedRootScore = rootMoves[0].score;
			if (multiPV == 1 && rootMoves.size() > 1 && iterSingularRoot && !rootMoves[0].pv.empty() &&
				!is_loss(rootMoves[0].score)) {
				const Square curBest = rootMoves[0].pv[0];
				if (firstSingularDepth == 0 || singularMove != curBest) {
					firstSingularDepth = rootDepth;
					singularMove = curBest;
				}
			} else {
				firstSingularDepth = 0;
				singularMove = Square::NONE;
			}
		}

		// We make sure not to pick an unproven mated-in score,
		// in case this thread stopped before completing the iteration.
		rolledBackBestPv = reconcile_iteration_best_pv(
			rootMoves, iterationIncomplete && threads.abortedSearch.load(std::memory_order_relaxed),
			iterationIncomplete, rootDepth, lastBest, lastBestMoveDepth);

		if (!mainThread)
			continue;

		// Use part of the gained time from a previous stable move for the current move
		for (auto&& th : threads)
			totBestMoveChanges += th->worker->bestMoveChanges.exchange(0, std::memory_order_relaxed);

		// Do we have time for the next iteration? Can we stop searching now?
		if (!threads.stop) {
			const Depth doneDepth = completedDepth.load(std::memory_order_relaxed);
			const bool timedSearch = limits.use_time_management() || limits.movetime > 0;
			const bool provenWin = timedSearch && multiPV == 1 && is_win(rootMoves[0].score) &&
								   !rootMoves[0].dbSyntheticScore && rootDepth >= VALUE_MATE - rootMoves[0].score;
			const bool clockOnlyMode =
				limits.use_time_management() && !limits.depth && !limits.nodes && !limits.movetime && !limits.swapable;
			const bool singularRootStop = should_stop_singular_root(clockOnlyMode, multiPV, rootMoves.size(), doneDepth,
																	firstSingularDepth, rootMoves[0].score);
			bool softTimeUp = false;
			if (limits.use_time_management()) {
				double fallingEval = 1.0;
				const Value curScore = rootMoves[0].score;
				if (mainThread->bestPreviousScore != VALUE_INFINITE && !is_decisive(curScore) &&
					!is_decisive(mainThread->bestPreviousScore)) {
					const double avgPrev = mainThread->bestPreviousAverageScore != VALUE_INFINITE
											   ? double(mainThread->bestPreviousAverageScore)
											   : double(mainThread->bestPreviousScore);
					const double drop = 0.65 * (mainThread->bestPreviousScore - curScore) + 0.35 * (avgPrev - curScore);
					fallingEval = std::clamp(1.0 + drop * 0.006, 0.55, 1.65);
				}
				const int stableDepth = std::max(0, rootDepth - lastBestMoveDepth);
				timeReduction = 1.0 + 0.030 * std::min(stableDepth, 12);
				const double reduction =
					std::clamp(std::sqrt(std::max(1.0, mainThread->previousTimeReduction)) / timeReduction, 0.72, 1.35);
				const double avgChanges = totBestMoveChanges / double(threads.size());
				const double instability = std::clamp(1.0 + 1.5 * avgChanges, 1.0, 2.5);
				double effortScale = 1.0;
				const uint64_t mainNodes = nodes.load(std::memory_order_relaxed);
				if (doneDepth >= 6 && mainNodes > 0 && double(rootMoves[0].effort) > 0.88 * double(mainNodes) &&
					stableDepth >= 4)
					effortScale = 0.85;
				// Center softTarget around 1.20x of the legacy 60% stop threshold (~72% of optimum)
				// so dynamic reallocation uses the full clock instead of leaving ~48% unused.
				const double dynamicFactor = 1.20 * fallingEval * instability * reduction * effortScale;
				const TimePoint softTarget =
					std::clamp<TimePoint>(static_cast<TimePoint>(double(mainThread->tm.optimum()) *
																 (params.timeIterStopPct / 100.0) * dynamicFactor),
										  TimePoint(1), mainThread->tm.maximum());
				softTimeUp = elapsed_time() > softTarget;
			}
			if (provenWin || singularRootStop || softTimeUp || (limits.movetime && elapsed_time() > limits.movetime) ||
				(limits.nodes && threads.nodes_searched() >= limits.nodes))
				threads.stop = true;
		}
	}
	if (mainThread && limits.use_time_management())
		mainThread->previousTimeReduction = timeReduction;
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
	for (auto& sideTbl : cont1History)
		for (auto& row : sideTbl)
			for (auto& entry : row)
				entry = 0;
	for (auto& sideTbl : cont2History)
		for (auto& row : sideTbl)
			for (auto& entry : row)
				entry = 0;
}

// template............
#if defined(__GNUC__) || defined(__clang__)
#define MOMOKU_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define MOMOKU_NOINLINE __declspec(noinline)
#else
#define MOMOKU_NOINLINE
#endif

MOMOKU_NOINLINE bool Worker::probe_database_qsearch(NType NT, Position& pos, Stack* ss, Value alpha, Value beta,
													Value& outValue) {
	// Match depth > 0 Step 2 terminal/mate priority: never let a DB block or stale
	// evaluation override an already-completed 5-in-a-row, immediate forced mate, or full board.
	if (checkMate(ss, pos) != VALUE_ZERO || pos.full())
		return false;

	Database::DBSearchRecord qsRec;
	if (!dbClient.query_search(pos, qsRec))
		return false;
	const Database::DBLabel lbl = Database::normalize_label(qsRec.label);
	if (lbl == Database::LABEL_BLOCKMOVE) {
		outValue = -VALUE_BLOCKED;
		return true;
	}
	if (lbl == Database::LABEL_DRAW) {
		// When facing a single forced T5 reply, run qsearch first so an immediate tactical
		// counter-mate after the forced reply cannot be masked by a stale LABEL_DRAW.
		if (pos.st().cntT[T5][~pos.side_to_move()] > 0) {
			const Value qsVal = qsearch(NT, pos, ss, alpha, beta);
			if (threads.stop.load(std::memory_order_relaxed)) {
				outValue = VALUE_ZERO;
				return true;
			}
			if ((is_win(qsVal) && qsVal > alpha) || (is_loss(qsVal) && qsVal < beta)) {
				outValue = qsVal;
				return true;
			}
		}
		outValue = VALUE_DRAW;
		return true;
	}
	if (lbl != Database::LABEL_WIN && lbl != Database::LABEL_LOSE)
		return false;
	Value qsVal = qsearch(NT, pos, ss, alpha, beta);
	if (threads.stop.load(std::memory_order_relaxed)) {
		outValue = VALUE_ZERO;
		return true;
	}
	if (lbl == Database::LABEL_WIN) {
		// Never overwrite a qsearch-proved tactical win with a stale DB upper-bound loss.
		if (!(is_win(qsVal) && qsVal > alpha)) {
			const Value cap = std::min(Database::value_from_db(qsRec.value, ss->ply), mated_in(MAX_PLY - 1));
			if (cap < qsVal) {
				qsVal = cap;
				ss->set_db_synthetic_mate(true);
			}
		}
	} else {
		// Never overwrite a qsearch-proved tactical loss with a stale DB lower-bound win.
		if (!(is_loss(qsVal) && qsVal < beta)) {
			const Value floor = std::max(Database::value_from_db(qsRec.value, ss->ply), mate_in(MAX_PLY - 1));
			if (floor > qsVal) {
				qsVal = floor;
				ss->set_db_synthetic_mate(true);
			}
		}
	}
	outValue = qsVal;
	return true;
}

MOMOKU_NOINLINE bool Worker::probe_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Value alpha,
												 Value beta, Depth depth, Depth ttDepth, Key posKey, TTWriter& ttWriter,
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

	// When facing a single forced T5 reply (opT5 == 1), skip non-block early DB cutoffs so
	// search executes the forced reply and exposes any immediate counter-mate contradicting a
	// stale DB label (LABEL_BLOCKMOVE already returned -VALUE_BLOCKED above).
	const bool hasForcedT5Reply = pos.st().cntT[T5][~pos.side_to_move()] > 0;
	if (tryCut && !rootNode && !hasForcedT5Reply) {
		const Depth dbDepth = Database::db_ply_to_depth(db.record.depth());
		// For normal (non-determined) DB evaluations, defer to a strictly deeper TT entry so
		// pre-TT database checking never overrides deeper search results, while LABEL_BLOCKMOVE
		// and determined WIN/LOSE/DRAW labels always take precedence over heuristic TT scores.
		const bool dbCut = dbDepth >= depth && dbDepth >= ttDepth &&
						   (db.value >= beta ? (db.bound & BOUND_LOWER) : (db.bound & BOUND_UPPER));
		if ((!PvNode && dbCut) || (db.labelBound == BOUND_LOWER && db.value >= beta) ||
			(db.labelBound == BOUND_UPPER && db.value <= alpha) || db.labelBound == BOUND_EXACT) {
			const bool syntheticMate = is_decisive(db.value);
			if (syntheticMate) {
				ss->set_db_synthetic_mate(true);
			} else {
				static_assert(MAX_PLY - 1 < DEPTH_ENTRY_OFFSET + 256, "MAX_PLY must fit in TTEntry depth");
				ttWriter.write(posKey, value_to_tt(db.value, ss->ply), ss->ttPv, db.bound,
							   db.labelBound == BOUND_EXACT ? MAX_PLY - 1 : std::min<Depth>(dbDepth, MAX_PLY - 1),
							   Square::NONE, VALUE_NONE, tt.generation());
			}
			cutValue = db.value;
			return true;
		}
	}
	return false;
}

MOMOKU_NOINLINE void Worker::collect_db_fallback_moves(const Position& pos, Square ttMove, Square excludedMove,
													   std::vector<Square>& out) const {
	std::bitset<BOARD_SIZE> alreadyTried;
	if (ttMove.is_ok())
		alreadyTried.set(ttMove._sq);
	if (excludedMove.is_ok())
		alreadyTried.set(excludedMove._sq);
	for (Square sq : genRootMove(pos))
		alreadyTried.set(sq._sq);

	const auto childRecords = dbClient.query_children(pos, Database::RECORD_MASK_LVDB);
	for (const auto& [sq, rec] : childRecords) {
		const Database::DBLabel lbl = Database::normalize_label(rec.label);
		if (lbl == Database::LABEL_NULL || lbl == Database::LABEL_BLOCKMOVE)
			continue;
		if (!pos.isLegalMove(sq) || alreadyTried.test(sq._sq))
			continue;
		alreadyTried.set(sq._sq);
		out.push_back(sq);
	}
}

MOMOKU_NOINLINE void Worker::write_database_node(bool PvNode, bool rootNode, Position& pos, Stack* ss, Depth depth,
												 Value bestValue, Bound bound, Square excludedMove, bool partialSearch,
												 const DBProbeState& db) {
	if (excludedMove != Square::NONE || partialSearch) {
		if (ss->db_child_written() && !db.hit) {
			Database::DBRecord nullRec{};
			nullRec.label = Database::LABEL_NULL;
			if (dbClient.save(pos, nullRec, dbConfig.overwriteRule) && ss->ply > 0 && dbConfig.mandatoryParentWrite)
				(ss - 1)->set_db_child_written(true);
		}
		return;
	}

	const bool exact = PvNode && bound == BOUND_EXACT;
	const bool isWin = is_win(bestValue) && (bound & BOUND_LOWER);
	const bool isLoss = is_loss(bestValue) && (bound & BOUND_UPPER);
	// Never persist a newly derived determined win/loss record into an ancestor if the
	// decisive score came from clamping/cutting on a child DB label rather than a full search proof.
	if (ss->db_synthetic_mate() && (isWin || isLoss)) {
		if (ss->db_child_written() && !db.hit) {
			Database::DBRecord nullRec{};
			nullRec.label = Database::LABEL_NULL;
			if (dbClient.save(pos, nullRec, dbConfig.overwriteRule) && ss->ply > 0 && dbConfig.mandatoryParentWrite)
				(ss - 1)->set_db_child_written(true);
		}
		return;
	}
	bool shouldWrite = ss->db_child_written();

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
		// Upgrade LABEL_NULL placeholders to LABEL_NONE when persisting a real evaluation so
		// save_stream() preserves value, depth, and bound instead of writing a 0-byte null record.
		newRec.label = isWin	? Database::LABEL_LOSE
					   : isLoss ? Database::LABEL_WIN
					   : (db.hit && !db.record.is_null() && !Database::is_determined_label(db.record.label))
						   ? db.record.label
						   : Database::LABEL_NONE;
		newRec.value = Database::value_to_db(bestValue, ss->ply);
		newRec.set_depth_bound(Database::depth_to_db_ply(depth), bound);
		if (dbClient.save(pos, newRec, dbConfig.overwriteRule) && ss->ply > 0 && dbConfig.mandatoryParentWrite)
			(ss - 1)->set_db_child_written(true);
	}
}

MOMOKU_NOINLINE void Worker::adjust_pv_database_value(bool PvNode, Value alpha, Value beta, Depth depth,
													  Square bestMove, Stack* ss, const DBProbeState& db,
													  Value& bestValue, Bound& bound) const {
	const bool provedWin = is_win(bestValue) && (bound & BOUND_LOWER);
	const bool provedLoss = is_loss(bestValue) && (bound & BOUND_UPPER);

	if (db.labelBound == BOUND_LOWER) {
		// Never overwrite a search-proved tactical loss with a stale DB lower-bound win.
		if (!provedLoss && db.value > bestValue) {
			bestValue = db.value;
			bound = (bestValue >= beta || db.bound != BOUND_EXACT || !PvNode) ? BOUND_LOWER : BOUND_EXACT;
			ss->set_db_synthetic_mate(true);
		}
	} else if (db.labelBound == BOUND_UPPER) {
		// Never overwrite a search-proved tactical win with a stale DB upper-bound loss.
		if (!provedWin && db.value < bestValue) {
			bestValue = db.value;
			bound = (bestValue <= alpha || db.bound != BOUND_EXACT || !PvNode) ? BOUND_UPPER : BOUND_EXACT;
			ss->set_db_synthetic_mate(true);
		}
	} else if (db.labelBound == BOUND_EXACT) {
		// Preserve a search-proved tactical mate if a forced T5 reply bypassed an early LABEL_DRAW cut.
		if (!provedWin && !provedLoss) {
			bestValue = db.value;
			bound = bestValue >= beta ? BOUND_LOWER : (bestValue <= alpha ? BOUND_UPPER : BOUND_EXACT);
		}
	} else if (PvNode && !db.record.is_null() && bestMove != Square::NONE && !is_decisive(bestValue)) {
		const int dbFullPly = db.record.depth();
		const int curFullPly = (int(depth) + 1) / 2;
		if ((db.bound == BOUND_EXACT || (db.bound == BOUND_LOWER && db.value >= beta) ||
			 (db.bound == BOUND_UPPER && db.value <= alpha)) &&
			dbFullPly > std::max<int>(curFullPly, ss->dbValueDepth) &&
			db.value > bestValue - (dbFullPly - curFullPly) * 10) {
			bestValue = db.value;
			bound = db.bound;
			ss->dbValueDepth = static_cast<int16_t>(std::min<int>(dbFullPly, INT16_MAX));
		}
	}
}

int Worker::search(NType NT, Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cutNode) {

	bool PvNode = NT != NonPV;
	bool rootNode = NT == Root;
	// qsearch if depth <= 0
	if (depth <= 0) {
		if (dbSearchActive) {
			ss->set_db_block_skipped(false);
			ss->set_db_synthetic_mate(false);
			if (!rootNode && (!dbConfig.readonly || pos.cntMove() <= static_cast<int>(dbMaxStones))) {
				Value dbQsValue;
				if (probe_database_qsearch(NT, pos, ss, alpha, beta, dbQsValue))
					return dbQsValue;
			}
		}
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
	opT = opT5 + pos.effectiveTH4Count(op);
	const bool opHasT4H3 = pos.hasAnyT4H3Candidate(op);
	const RenjuRule::SearchGuards ruleGuards = RenjuRule::searchGuards(pos, opT);
	bestValue = -VALUE_INFINITE;
	const bool dbActive = dbSearchActive;
	DBProbeState db{};
	if (dbActive) {
		ss->dbFlags = (rootNode && (thisThread->rootFilteredByDb || !limits.searchmoves.empty()))
						  ? Stack::DB_FLAG_BLOCK_SKIPPED
						  : 0;
	}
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

		// Step 3. Mate distance pruning. checkMate() already handled immediate T5 wins
		// at ss->ply, so normally the fastest remaining win is mate_in(ss->ply + 2).
		// Under Rule::Renju, White can also win in 1 ply by leaving Black with zero
		// legal moves (mated_in(ss->ply + 1) at the child => mate_in(ss->ply + 1)).
		alpha = std::max(mated_in(ss->ply), alpha);
		beta = std::min(mate_in(ss->ply + ruleGuards.minWinOffset), beta);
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
	// Need further processing of the saved data.
	// At the root, only seed ttMove from rootMoves[pvIdx] after at least one completed
	// iteration; on the initial iteration rootMoves is still in raw coordinate order,
	// so keep any eligible probed TT move or fall through to MovePicker policy ordering.
	if (rootNode)
		ttData.move =
			select_search_tt_move(true, thisThread->completedDepth.load(std::memory_order_relaxed), thisThread->pvIdx,
								  thisThread->pvLast, ttHit, ttData.move, thisThread->rootMoves);
	else if (!ttHit)
		ttData.move = Square::NONE;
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

	// Step 4b. Database lookup at shallow plies BEFORE NonPV TT cutoff so LABEL_BLOCKMOVE
	// (and proven determined DB labels) can never be bypassed by pre-existing TT entries,
	// matching depth <= 0 qsearch semantics (zero-cost skip when unloaded or past max_stones).
	if (dbActive && (!dbConfig.readonly || (!rootNode && pos.cntMove() <= static_cast<int>(dbMaxStones)))) {
		Value dbCutValue;
		const Depth ttEffDepth = ttHit ? ttData.depth : DEPTH_UNSEARCHED;
		if (probe_database_node(PvNode, rootNode, pos, ss, alpha, beta, depth, ttEffDepth, posKey, ttWriter, db,
								dbCutValue))
			return dbCutValue;
	}

	// At non-PV nodes we check for an early TT cutoff
	if (can_tt_cutoff(PvNode, ttData.depth, depth, ttData.value, beta, ttData.bound)) {

		// Update move heuristics for ttMove
		// Validate ttMove first
		if (ttData.move.is_ok() && pos[ttData.move] == Empty && !opT5 && pos.type(us, ttData.move) == TNone) {

			int bonus = statBonus(depth, params);

			const int ttDelta = ttData.value >= beta ? bonus : -bonus;
			mainHistory[us][ttData.move][HIST_QUIET] << ttDelta;
			if (st.move != Square::NONE)
				cont1History[us][st.move.moveIndex()][ttData.move.moveIndex()] << ttDelta;
			if (pos.cntMove() >= 2 && pos.prevst().move != Square::NONE)
				cont2History[us][pos.prevst().move.moveIndex()][ttData.move.moveIndex()] << ttDelta;
		}

		return ttData.value;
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
		if (nnuePruning != 2 && !opT && !opHasT4H3 && !ruleGuards.blockStaticPruning && db.labelBound == BOUND_NONE &&
			!PvNode && depth < maxRazorDepth && !is_win(alpha) && eval + razorMargin < alpha) {
			value = qsearch(NonPV, pos, ss, alpha, alpha + 1);
			if (value <= alpha || threads.stop.load(std::memory_order_relaxed))
				return value;
		}
	}

	// Step 7. Reverse futility pruning (static null move pruning)
	// Allow pruning even when a TT move exists, tightening the margin when improving
	// and adding a safety buffer when a TT move is present.
	{
		const bool improving = !opT && is_valid((ss - 2)->staticEval) && ss->staticEval > (ss - 2)->staticEval;
		const int maxFutDepth = nnuePruning == 1 ? std::min(params.futilityMaxDepth, 8) : params.futilityMaxDepth;
		const int futMargin =
			compute_rfp_margin(depth, improving, ttData.move != Square::NONE, nnuePruning, futilityScale, params);
		const bool contB4 = ss->ply >= 4 && (ss - 2)->moveFT[us] >= T4 && (ss - 4)->moveFT[us] >= T4;
		if (nnuePruning != 2 && !PvNode && !opT && !opHasT4H3 && !ruleGuards.blockStaticPruning &&
			db.labelBound == BOUND_NONE && !ss->ttPv && !contB4 && depth < maxFutDepth && !is_loss(beta) &&
			!is_win(eval) && eval - futMargin >= beta) {
			return (eval + beta) / 2;
		}
	}

	// Step 9. Internal iterative reductions
	// For non-root PV nodes without a ttMove as well as for deep enough cutNodes, we decrease depth.
	// Skip IIR on nodes with a determined DB label (matching Razoring/RFP) so shallow PV searches
	// always expand replies to verify recursive LABEL_BLOCKMOVE and counter-mates instead of diving
	// straight into qsearch and returning an unexpanded DB bound.
	if (!rootNode && nnuePruning != 2 && !ruleGuards.blockReductionAndLmp && db.labelBound == BOUND_NONE &&
		params.iirReduction > 0 && (PvNode || (cutNode && depth >= params.iirCutDepth)) && !ttData.move) {
		depth -= params.iirReduction;
		if (depth <= 0)
			return qsearch(PvNode ? PV : NonPV, pos, ss, alpha, beta);
	}

moves_loop:
	// Dual-range candidate policy: use wider SQUARE3_LINE4 at root and deep PV nodes
	// (plus lazy expansion on losing-defense fallback), while keeping compact SQUARE2_LINE3
	// on routine interior nodes to avoid MovePicker/NNUE policy O(N) overhead.
	const bool wideRange = rootNode || (PvNode && depth >= 10);
	MovePicker mp(P_main, pos, &mainHistory, &counterMoveHistory, ttData.move, &params, depth, &cont1History,
				  &cont2History, wideRange);

	value = bestValue;

	int moveCount = 0;
	int unblockedMoveCount = 0;
	int nonMatedCount = 0;
	bool skippedBlockedRootMove = false;
	bool hadBlockedMoveThisNode = false;
	bool bestSyntheticMate = false;
	bool anySyntheticMate = false;
	const bool singleThread = threads.size() == 1;
	if (rootNode)
		thisThread->iterSingularRoot = false;

	// Step 12. Loop through all pseudo-legal moves until no moves remain
	// or a beta cutoff occurs.
	const bool improving = is_valid((ss - 2)->staticEval) && ss->staticEval > (ss - 2)->staticEval;
	const float lmpLimit = computeLmpLimit(depth, improving, nnuePruning, moveCountScale, params);
	const bool canPruneLoop = !rootNode && nnuePruning != 2 && !ruleGuards.blockReductionAndLmp;
	// When DB fallback populated root moves outside MovePicker's default generator (e.g.
	// empty-board non-center candidates, or quiet-board non-local DB fallbacks when every
	// local candidate was blocked), iterate rootMoves directly so every root candidate is
	// guaranteed to be visited by search.
	const bool customDbRootMoves =
		rootNode && !thisThread->rootMoves.empty() &&
		(thisThread->rootHasDbFallbackMoves ||
		 (pos.cntMove() == 0 && (thisThread->rootMoves.size() != 1 ||
								 thisThread->rootMoves[0].pv[0] != Square(pos.gameSize() / 2, pos.gameSize() / 2))));
	bool customRootTtSent = false;
	size_t customRootIdx = thisThread->pvIdx;
	// On iteration 1, enforce 4-tier DB demotion of known LABEL_LOSE (tier 0) root moves
	// behind any unblocked tier >= 1 candidate so MovePicker policy ties cannot pick a known loss first.
	bool deferDbLoseAtRoot = false;
	if (rootNode && dbActive && thisThread->completedDepth.load(std::memory_order_relaxed) == 0 &&
		thisThread->pvIdx < thisThread->pvLast) {
		bool hasHigherTier = false;
		bool hasLoseTier = false;
		const size_t clampedLast = std::min(thisThread->pvLast, thisThread->rootMoves.size());
		for (size_t i = thisThread->pvIdx; i < clampedLast; ++i) {
			const RootMove& rm = thisThread->rootMoves[i];
			if (rm.dbBlocked)
				continue;
			if (rm.dbTier == 0)
				hasLoseTier = true;
			else
				hasHigherTier = true;
			if (hasHigherTier && hasLoseTier) {
				deferDbLoseAtRoot = true;
				break;
			}
		}
	}
	// Shared cold move buffer (mutually exclusive: root tier-0 deferral vs interior DB fallback).
	std::vector<Square> dbSecondaryMoves;
	size_t dbSecondaryIdx = 0;
	bool drainingDeferredDbLose = false;
	bool dbExtraChecked = false;

	while (true) {
		// Pre-picker LMP guard: strictly equivalent to checking `moveCount > lmpLimit`
		// after `moveCount++` because:
		//   - When `moveCount == 0`, `bestValue == -VALUE_INFINITE`, so `!is_loss(bestValue)` is false.
		//   - Once `moveCount >= 1` and `(moveCount + 1) > lmpLimit`, any remaining move would
		//     immediately break after incrementing `moveCount` (or `nextMove()` returns `NONE`).
		// Breaking before `mp.nextMove()` skips full move generation and `Nnue::evaluatePolicy()`
		// at shallow non-improving nodes (`lmpLimit < 2`) right after a non-losing TT move.
		if (canPruneLoop && !is_loss(bestValue) && (moveCount + 1) > lmpLimit)
			break;

		bool moveFromPicker = true;
		if (drainingDeferredDbLose) {
			moveFromPicker = false;
			if (dbSecondaryIdx < dbSecondaryMoves.size())
				move = dbSecondaryMoves[dbSecondaryIdx++];
			else
				break;
		} else if (customDbRootMoves) {
			moveFromPicker = false;
			if (!customRootTtSent && ttData.move != Square::NONE) {
				customRootTtSent = true;
				move = ttData.move;
			} else {
				move = Square::NONE;
				const size_t clampedLast = std::min(thisThread->pvLast, thisThread->rootMoves.size());
				while (customRootIdx < clampedLast) {
					const Square cand = thisThread->rootMoves[customRootIdx++].pv[0];
					if (cand != ttData.move) {
						move = cand;
						break;
					}
				}
				if (move == Square::NONE) {
					if (deferDbLoseAtRoot && !dbSecondaryMoves.empty()) {
						drainingDeferredDbLose = true;
						move = dbSecondaryMoves[dbSecondaryIdx++];
					} else {
						break;
					}
				}
			}
		} else if (dbExtraChecked && dbSecondaryIdx < dbSecondaryMoves.size()) {
			moveFromPicker = false;
			move = dbSecondaryMoves[dbSecondaryIdx++];
		} else {
			move = mp.nextMove();
			if (move == Square::NONE) {
				if (deferDbLoseAtRoot && !dbSecondaryMoves.empty()) {
					drainingDeferredDbLose = true;
					moveFromPicker = false;
					move = dbSecondaryMoves[dbSecondaryIdx++];
				} else {
					const bool allowEmptyExpand = RenjuRule::needsEmptyWideExpand(pos, excludedMove, moveCount);
					const bool allowBlockedExpand = dbActive && ss->db_block_skipped() && bestValue == -VALUE_INFINITE;
					if (!allowEmptyExpand && !allowBlockedExpand &&
						(!is_loss(bestValue) || bestValue == -VALUE_INFINITE))
						break;
					if (mp.tryExpandWide()) {
						move = mp.nextMove();
						if (move == Square::NONE)
							break;
					} else if (allowBlockedExpand && !rootNode && !dbExtraChecked && mp.usedGeneralGeneration() &&
							   pos.cntMove() + 1 <= static_cast<int>(dbMaxStones)) {
						dbExtraChecked = true;
						collect_db_fallback_moves(pos, ttData.move, excludedMove, dbSecondaryMoves);
						if (dbSecondaryIdx < dbSecondaryMoves.size()) {
							moveFromPicker = false;
							move = dbSecondaryMoves[dbSecondaryIdx++];
						} else {
							break;
						}
					} else {
						break;
					}
				}
			}
		}

		if (move == excludedMove)
			continue;

		// At root obey the "searchmoves" option and skip moves not listed in Root Move List.
		// In MultiPV mode we also skip PV moves that have been already searched, as well as
		// any root move already proven recursively DB-blocked in an earlier iteration of this search.
		RootMove* rootMovePtr = nullptr;
		if (rootNode) {
			const auto rmEnd = thisThread->rootMoves.begin() + thisThread->pvLast;
			auto rmIt = std::find(thisThread->rootMoves.begin() + thisThread->pvIdx, rmEnd, move);
			if (rmIt == rmEnd)
				continue;
			if (rmIt->dbBlocked) {
				ss->set_db_block_skipped(true);
				skippedBlockedRootMove = true;
				continue;
			}
			if (deferDbLoseAtRoot && !drainingDeferredDbLose && rmIt->dbTier == 0) {
				dbSecondaryMoves.push_back(move);
				continue;
			}
			rootMovePtr = &(*rmIt);
		}

		moveCount++;

		if (rootNode && is_mainthread()) {
			main_manager()->updates.onIter({(int)depth, move, moveCount + thisThread->pvIdx});
		}

		ss->moveFT[P1] = pos.type(P1, move);
		ss->moveFT[P2] = pos.type(P2, move);

		bool trivialMove = ss->moveFT[P1] == TNone && ss->moveFT[P2] == TNone;

		// pruning at shallow depth
		if (canPruneLoop && !is_loss(bestValue)) {

			// Prune distracted defence move which is likely to delay a winning line
			if (opT && ss->moveFT[op] < T4 && depth <= params.dispersedPruneDepth) {
				int disop = st.move != Square::NONE ? Square::distance(st.move, move) : 0;
				int disus = pos.prevst().move != Square::NONE ? Square::distance(pos.prevst().move, move) : 0;
				if (disus > params.dispersedDistance && disop > params.dispersedDistance)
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
			const uint8_t savedDbFlags = ss->dbFlags;

			ss->excludedMove = move;
			value = search(NonPV, pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
			ss->excludedMove = Square::NONE;
			ss->ttPv = savedTtPv;
			ss->moveFT[P1] = savedFT0;
			ss->moveFT[P2] = savedFT1;
			ss->dbFlags |= savedDbFlags;

			if (threads.stop.load(std::memory_order_relaxed))
				return VALUE_ZERO;

			if (dbActive && value == -VALUE_BLOCKED) {
				// All non-excluded alternatives were blocked by LABEL_BLOCKMOVE; do not treat
				// the blocked sentinel (+32002) as a multi-cut high score.
				ss->set_db_block_skipped(true);
			} else {
				const SingularDecision decision = compute_singular_decision(value, singularBeta, ttData.value, beta,
																			PvNode, ss->ply < thisThread->rootDepth);
				if (decision.multiCut)
					return singularBeta;
				if (decision.extension != 0)
					newDepth = std::clamp<Depth>(newDepth + decision.extension, 1, MAX_PLY - 1);
			}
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
		const uint64_t nodeCount = rootNode ? uint64_t(nodes) : 0;
		if (dbActive && rootMovePtr)
			rootMovePtr->dbVisited = true;

		const bool hadScout = !PvNode || bestValue > -VALUE_INFINITE;
		if (hadScout) {
			// Probe late alternatives at reduced depth; if the probe beats alpha, adjust the
			// re-search depth from the margin over bestValue and re-search only if deeper.
			const Depth baseReduction = (cutNode && !opT && trivialMove && depth >= 8 && moveCount >= 4) ? 2 : 0;
			const bool applyPolicyLmr = should_apply_policy_lmr(moveFromPicker, mp.hasPolicyScore(), depth, moveCount,
																rootNode, opT5, newDepth);
			const bool givesThreat = pos.isThreatType(us, ss->moveFT[us]);
			const Depth reduction =
				compute_lmr_reduction(depth, moveCount, baseReduction, applyPolicyLmr, mp.curMoveScore(), ss->ttPv,
									  cutNode, improving || opT, givesThreat, params);
			const Depth lmrDepth = reduction > 0 ? std::max(newDepth - reduction, 1) : newDepth;
			const bool childCutNode = (lmrDepth < newDepth || PvNode) ? true : !cutNode;
			value = -search(NonPV, pos, ss + 1, -alpha - 1, -alpha, lmrDepth, childCutNode);
			if (lmrDepth < newDepth && value > alpha && !threads.stop.load(std::memory_order_relaxed)) {
				const Depth researchDepth = compute_lmr_research_depth(newDepth, value, bestValue);
				if (researchDepth > lmrDepth)
					value = -search(NonPV, pos, ss + 1, -alpha - 1, -alpha, researchDepth, !cutNode);
			}
		}

		if (PvNode && (bestValue == -VALUE_INFINITE || (value > alpha && (value < beta || rootNode)))) {

			(ss + 1)->pv[0] = Square::NONE;
			if (dbActive)
				(ss + 1)->dbValueDepth = INT16_MIN;

			// Extend move from transposition table if we are about to dive into qsearch.
			// When a DB is active, also extend PV candidates following a blocked sibling or
			// after a decisive NonPV scout so shallow PV searches expand replies to verify
			// recursive LABEL_BLOCKMOVE and counter-mates instead of accepting an unexpanded
			// qsearch DB bound. Never treat unprobed initial `-VALUE_INFINITE` as a scout.
			if ((move == ttData.move ||
				 (dbActive && (hadBlockedMoveThisNode || (hadScout && newDepth <= 0 && is_decisive(value))))) &&
				ss->ply <= thisThread->rootDepth * 2)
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

		// Skip moves explicitly blocked by LABEL_BLOCKMOVE in the database (clearing stale RootMove state).
		if (dbActive) {
			if (value == VALUE_BLOCKED) {
				ss->set_db_block_skipped(true);
				hadBlockedMoveThisNode = true;
				if (rootMovePtr) {
					rootMovePtr->score = rootMovePtr->uciScore = rootMovePtr->previousScore = -VALUE_INFINITE;
					rootMovePtr->scoreLowerbound = rootMovePtr->scoreUpperbound = false;
					rootMovePtr->dbBlocked = true;
					rootMovePtr->dbSyntheticScore = false;
					rootMovePtr->pv.resize(1);
				}
				continue;
			}
			if ((ss + 1)->db_block_skipped())
				ss->set_db_block_skipped(true);
			if ((ss + 1)->db_synthetic_mate())
				anySyntheticMate = true;
		}
		++unblockedMoveCount;

		if (rootNode) {

			if (!is_loss(value))
				++nonMatedCount;

			RootMove& rm = *rootMovePtr;
			if (dbActive) {
				rm.dbCompleted = true;
				if (is_loss(value) && value < beta)
					rm.dbWinRefuted = true;
			}

			rm.effort += nodes - nodeCount;

			rm.averageScore = rm.averageScore != -VALUE_INFINITE ? (2 * value + rm.averageScore) / 3 : value;

			const int64_t signedSq = int64_t(value) * std::abs(int64_t(value));
			const int64_t unsetSq = -int64_t(VALUE_INFINITE) * VALUE_INFINITE;
			rm.meanSquaredScore = rm.meanSquaredScore != unsetSq ? (signedSq + rm.meanSquaredScore) / 2 : signedSq;

			if (bestValue == -VALUE_INFINITE || value > alpha) {

				rm.score = rm.uciScore = value;
				rm.selDepth = thisThread->selDepth;
				rm.scoreLowerbound = rm.scoreUpperbound = false;
				rm.dbSyntheticScore = dbActive && (ss + 1)->db_synthetic_mate();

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
				if (bestValue > -VALUE_INFINITE && !thisThread->pvIdx)
					++thisThread->bestMoveChanges;
			} else {
				// All other moves but the PV, are set to the lowest value: this
				// is not a problem when sorting because the sort is stable and the
				// move position in the list is preserved - just the PV is pushed up.
				rm.score = -VALUE_INFINITE;
				rm.dbSyntheticScore = false;
			}
		}

		if (value > bestValue) {

			bestValue = value;

			if (dbActive) {
				bestSyntheticMate = (ss + 1)->db_synthetic_mate();
				if (PvNode)
					ss->dbValueDepth = (ss + 1)->dbValueDepth > INT16_MIN
										   ? static_cast<int16_t>(std::min<int>((ss + 1)->dbValueDepth + 1, INT16_MAX))
										   : INT16_MIN;
			}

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
			if (pos.isThreatType(us, ss->moveFT[us]))
				threatsSearched.push_back(move);
			else if (!opT5)
				quietsSearched.push_back(move);
		}
	}

	// If every legal move at this node was blocked by LABEL_BLOCKMOVE, propagate
	// the blocked sentinel upward (or synchronize VALUE_DRAW into RootMove[0] when all root
	// moves are blocked) without writing fake mates or promoting a blocked 2nd+ MultiPV line.
	if (dbActive && (moveCount > 0 || skippedBlockedRootMove) && bestValue == -VALUE_INFINITE) {
		if (rootNode && thisThread->pvIdx == 0) {
			RootMove& rm = thisThread->rootMoves[0];
			rm.score = rm.uciScore = rm.averageScore = VALUE_DRAW;
			rm.selDepth = thisThread->selDepth;
			rm.scoreLowerbound = rm.scoreUpperbound = false;
			if (!rm.pv.empty())
				rm.pv.resize(1);
			return VALUE_DRAW;
		}
		return -VALUE_BLOCKED;
	}

	if (rootNode && bestValue < beta && unblockedMoveCount > 1 &&
		moveCount == static_cast<int>(thisThread->rootMoves.size()) && nonMatedCount == 1)
		thisThread->iterSingularRoot = true;

	// Step 20. Check for mate
	// All legal moves have been searched and if there are no legal moves,
	// it must be a mate.
	if (!moveCount)
		bestValue = excludedMove != Square::NONE ? alpha : mated_in(ss->ply);

	// If there is a move that produces search value greater than alpha,
	// we update the stats of searched moves.
	else if (bestMove) {

		int bonus = statBonus(depth, params);

		const int prev1Idx = st.move != Square::NONE ? st.move.moveIndex() : -1;
		const int prev2Idx =
			(pos.cntMove() >= 2 && pos.prevst().move != Square::NONE) ? pos.prevst().move.moveIndex() : -1;
		auto updateCont = [&](Square sq, int delta) {
			const int sqIdx = sq.moveIndex();
			if (prev1Idx >= 0)
				cont1History[us][prev1Idx][sqIdx] << delta;
			if (prev2Idx >= 0)
				cont2History[us][prev2Idx][sqIdx] << delta;
		};
		const FType bestFT = pos.type(us, bestMove);
		if (pos.isThreatType(us, bestFT)) {

			mainHistory[us][bestMove][HIST_THREAT] << bonus;
			updateCont(bestMove, bonus);
		} else if (!opT5) {

			mainHistory[us][bestMove][HIST_QUIET] << bonus;
			updateCont(bestMove, bonus);
			// Decrease stats for all the other played non-best quiet moves
			for (Square sq : quietsSearched) {
				mainHistory[us][sq][HIST_QUIET] << -bonus;
				updateCont(sq, -bonus);
			}
		}

		// Decrease stats for all the other played non-best attack moves
		for (Square sq : threatsSearched) {
			mainHistory[us][sq][HIST_THREAT] << -bonus;
			updateCont(sq, -bonus);
		}

		// Update counter move history keyed by opponent's last move
		if (Square lastMove = st.move; lastMove != Square::NONE)
			counterMoveHistory[op][lastMove.moveIndex()] = std::make_pair(bestMove, pos.type(us, bestMove));
	}

	// If no good move is found and the previous position was ttPv, then the previous
	// opponent move is probably good and the new position is added to the search tree.
	if (bestValue <= alpha)
		ss->ttPv = ss->ttPv || ((ss - 1)->ttPv && depth > 3);

	Bound bound = bestValue >= beta ? BOUND_LOWER : (PvNode && bestMove ? BOUND_EXACT : BOUND_UPPER);

	if (dbActive) {
		if ((is_win(bestValue) && bestSyntheticMate) || (is_loss(bestValue) && anySyntheticMate))
			ss->set_db_synthetic_mate(true);
		if (!dbConfig.readonly && !threads.stop.load(std::memory_order_relaxed) && !(rootNode && thisThread->pvIdx))
			write_database_node(PvNode, rootNode, pos, ss, depth, bestValue, bound, excludedMove,
								ss->db_block_skipped(), db);
		if (!rootNode && db.hit && (PvNode || db.labelBound != BOUND_NONE))
			adjust_pv_database_value(PvNode, alpha, beta, depth, bestMove, ss, db, bestValue, bound);
	}

	// Write gathered information in transposition table. Under opT, ss->staticEval
	// is only a parent-negated proxy rather than a true static evaluation, so never
	// pollute TTEntry.eval (which qsearch may later trust for stand-pat on opTH4).
	// Never cache block-skipped or DB-label-derived synthetic mate subtrees in TT so
	// neither current nor later writable searches can launder an unverified DB bound
	// through a TT cutoff and persist a fake determined label.
	if (excludedMove == Square::NONE && !(rootNode && thisThread->pvIdx) &&
		!(dbActive && (ss->db_block_skipped() || ss->db_synthetic_mate()))) {
		const Value ttEval = opT ? (ttHit ? ttData.eval : VALUE_NONE) : ss->staticEval;
		ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, bound, depth, bestMove, ttEval,
					   tt.generation());
	}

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
	if (is_mainthread())
		main_manager()->check_time(*thisThread);
	if (threads.stop.load(std::memory_order_relaxed))
		return VALUE_ZERO;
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

	// mate distance pruning (checkMate already handled immediate T5 at ss->ply;
	// Renju White can still win in 1 ply by leaving Black with zero legal moves)
	alpha = std::max(mated_in(ss->ply), alpha);
	beta = std::min(mate_in(ss->ply + RenjuRule::minWinOffset(pos)), beta);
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
	auto reachedNodeLimit = [&]() {
		if (!limits.nodes)
			return false;
		const uint64_t searched =
			singleThread ? thisThread->nodes.load(std::memory_order_relaxed) : threads.nodes_searched();
		if (searched >= limits.nodes) {
			threads.stop = threads.abortedSearch = true;
			return true;
		}
		return false;
	};

	// Forced single-reply fast path for opponent four (opT5 == 1, ~26% of qsearch nodes):
	// `checkMate()` already handled `cntT[T5][us] > 0` and `opT5 >= 2`, and `bestValue` is
	// `-VALUE_INFINITE` (so `qsearchQuietLimit` cannot prune the reply). Guarding
	// `st.move != Square::NONE` preserves `genVCFMove()`'s empty-move-list contract on
	// synthetic positions with no prior move. Bypassing `MovePicker` avoids VCF generation
	// and selection overhead for this single legal block.
	const bool hasForcedT5Reply = opT5 == 1 && st.move != Square::NONE && !pos.notin(st.T5Square) &&
								  pos[st.T5Square] == Empty && pos.type(op, st.T5Square) == T5 &&
								  pos.isLegalMove(st.T5Square);
	if (hasForcedT5Reply) {
		move = st.T5Square;
		ss->moveFT[P1] = pos.type(P1, move);
		ss->moveFT[P2] = pos.type(P2, move);
		if (reachedNodeLimit())
			return VALUE_ZERO;

		pos.make_move(move);
		thisThread->nodes.fetch_add(1, std::memory_order_relaxed);
		value = -qsearch(NT, pos, ss + 1, -beta, -alpha);
		pos.undo();
		if (threads.stop.load(std::memory_order_relaxed))
			return VALUE_ZERO;

		bestValue = value;
		if (value > alpha) {
			bestMove = move;
			if (PvNode)
				updatePV(ss->pv, move, (ss + 1)->pv);
		}
		ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), pvHit, bestValue >= beta ? BOUND_LOWER : BOUND_UPPER,
					   DEPTH_QS, bestMove, ss->staticEval, tt.generation());
		assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);
		return bestValue;
	}

	MovePicker mp(P_VCF, pos, &mainHistory, nullptr, ttData.move, &params, 0);
	while ((move = mp.nextMove()) != Square::NONE) {

		moveCount++;

		ss->moveFT[P1] = pos.type(P1, move);
		ss->moveFT[P2] = pos.type(P2, move);

		// Futility pruning and moveCount pruning
		if (!is_loss(bestValue) && !pos.isForcingType(us, ss->moveFT[us])) {
			if (!disableQsQuietPrune && moveCount > params.qsearchQuietLimit)
				continue;
		}

		if (reachedNodeLimit())
			return VALUE_ZERO;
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
		(nodeLimitReached || (worker.completedDepth.load(std::memory_order_relaxed) >= 1 &&
							  ((worker.limits.use_time_management() && (elapsed > tm.maximum())) ||
							   (worker.limits.movetime && elapsed >= worker.limits.movetime))))) {
		worker.threads.stop = worker.threads.abortedSearch = true;
	}
}

void SearchManager::pv(const Worker& worker, const ThreadPool& threads, const TranspositionTable& tt, Depth depth,
					   size_t maxMultiPV) const {

	const auto nodes = threads.nodes_searched();
	const auto& rootMoves = worker.rootMoves;
	size_t pvIdx = worker.pvIdx;
	size_t multiPV = std::min(size_t(worker.options["MultiPV"]), rootMoves.size());
	if (worker.activeMultiPV > 0)
		multiPV = std::min(multiPV, worker.activeMultiPV);
	if (maxMultiPV > 0)
		multiPV = std::min(multiPV, maxMultiPV);

	for (size_t i = 0; i < multiPV; ++i) {

		bool updated = rootMoves[i].score != -VALUE_INFINITE;

		if (!updated && i > 0 && (depth == 1 || rootMoves[i].previousScore == -VALUE_INFINITE))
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
		if (!worker.rootAllBlockedByDb)
			complete_pv_from_tt(worker.rootPos, tt, info.pv);

		updates.onUpdateFull(info);
	}
}

void reconcile_blocked_root_moves(const std::vector<Worker*>& workers) {
	std::vector<Square> blockedRoots;
	for (const Worker* w : workers) {
		if (!w)
			continue;
		for (const RootMove& rm : w->rootMoves) {
			if (rm.dbBlocked && !rm.pv.empty() &&
				std::find(blockedRoots.begin(), blockedRoots.end(), rm.pv[0]) == blockedRoots.end())
				blockedRoots.push_back(rm.pv[0]);
		}
	}
	if (blockedRoots.empty())
		return;

	for (Worker* w : workers) {
		if (!w || w->rootMoves.empty())
			continue;
		auto& rms = w->rootMoves;
		for (RootMove& rm : rms) {
			if (!rm.pv.empty() && std::find(blockedRoots.begin(), blockedRoots.end(), rm.pv[0]) != blockedRoots.end())
				rm.dbBlocked = true;
		}
		const bool hasUnblocked = std::any_of(rms.begin(), rms.end(), [](const RootMove& rm) { return !rm.dbBlocked; });
		if (hasUnblocked) {
			for (RootMove& rm : rms) {
				if (rm.dbBlocked) {
					rm.score = rm.uciScore = rm.previousScore = -VALUE_INFINITE;
					rm.scoreLowerbound = rm.scoreUpperbound = false;
					if (!rm.pv.empty())
						rm.pv.resize(1);
				}
			}
			std::stable_sort(rms.begin(), rms.end());
			const size_t unblockedCnt = static_cast<size_t>(
				std::count_if(rms.begin(), rms.end(), [](const RootMove& rm) { return !rm.dbBlocked; }));
			if (w->activeMultiPV > unblockedCnt)
				w->activeMultiPV = unblockedCnt;
			w->completedRootScore = rms[0].score != -VALUE_INFINITE ? rms[0].score : VALUE_NONE;
		} else {
			for (size_t i = 0; i < rms.size(); ++i) {
				RootMove& rm = rms[i];
				rm.scoreLowerbound = rm.scoreUpperbound = false;
				if (!rm.pv.empty())
					rm.pv.resize(1);
				if (i == 0) {
					rm.score = rm.uciScore = rm.averageScore = rm.previousScore = VALUE_DRAW;
				} else {
					rm.score = rm.uciScore = rm.previousScore = -VALUE_INFINITE;
				}
			}
			w->completedRootScore = VALUE_DRAW;
			w->activeMultiPV = 1;
			w->rootAllBlockedByDb = true;
		}
	}
}

bool should_republish_reconciled_root_pv(bool isMainBestThread, Square preBest, Value preScore, size_t preMultiPV,
										 const std::vector<RootMove>& postRootMoves, size_t postMultiPV) {
	return isMainBestThread && !postRootMoves.empty() && !postRootMoves[0].pv.empty() &&
		   (postRootMoves[0].pv[0] != preBest || postRootMoves[0].score != preScore || postMultiPV != preMultiPV);
}
