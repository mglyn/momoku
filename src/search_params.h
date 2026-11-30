// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include <array>
#include <cstddef>
#include <string_view>

// Flat POD snapshot of all tunable search, pruning, and move-ordering parameters.
// Copied onto each Worker at search start so hot search paths never touch std::map.
struct SearchParams {
	// NNUE evaluation & pruning controls
	int nnueValueScale = 100;
	int nnuePruning = 0;
	int nnueRazorScale = 100;
	int nnueFutilityScale = 100;
	int nnueMoveCountScale = 100;

	// Forward-pruning thresholds
	int razorMaxDepth = 14;
	int razorBase = 48;
	int razorQuad = 10;
	int futilityMaxDepth = 14;
	int futilityBase = 80;
	int futilityQuad = 12;
	int iirCutDepth = 7;
	int iirReduction = 2;
	int lmpDepthCoeff = 16; // tenths: 16 -> 1.6
	int lmpBase = 3;
	int trivialPruneDepth = 4;
	int dispersedPruneDepth = 4;
	int dispersedDistance = 4;
	int qsearchQuietLimit = 3;

	// Aspiration window
	int aspirationMinDepth = 4;
	int aspirationDeltaBase = 10;
	int aspirationDeltaDiv = 44000;

	// Move ordering / selection weights
	int policySelfWeight = 100;
	int policyOppWeight = 100;
	int historyThreatDiv = 128;
	int historyQuietDiv = 256;
	int counterMoveBonus = 20;
	int historyBonusQuad = 25;
	int historyBonusLin = 105;
	int historyBonusBias = 130;
	int nnuePolicyWeight = 0;
	int nnuePolicyMinDepth = 4;
};

struct TuneParamDesc {
	const char* name;
	int defaultValue;
	int minValue;
	int maxValue;
	int step;
	int SearchParams::* field;
	const char* category;
};

inline constexpr std::array<TuneParamDesc, 29> TUNE_PARAM_DESCS{{
	{"NNUEValueScale", 100, 25, 400, 10, &SearchParams::nnueValueScale, "nnue"},
	{"NNUEPruning", 0, 0, 2, 1, &SearchParams::nnuePruning, "nnue"},
	{"NNUERazorScale", 100, 25, 300, 10, &SearchParams::nnueRazorScale, "nnue"},
	{"NNUEFutilityScale", 100, 25, 300, 10, &SearchParams::nnueFutilityScale, "nnue"},
	{"NNUEMoveCountScale", 100, 25, 300, 10, &SearchParams::nnueMoveCountScale, "nnue"},

	{"RazorMaxDepth", 14, 0, 24, 1, &SearchParams::razorMaxDepth, "pruning"},
	{"RazorBase", 48, 0, 500, 12, &SearchParams::razorBase, "pruning"},
	{"RazorQuad", 10, 0, 100, 2, &SearchParams::razorQuad, "pruning"},
	{"FutilityMaxDepth", 14, 0, 24, 1, &SearchParams::futilityMaxDepth, "pruning"},
	{"FutilityBase", 80, 0, 600, 15, &SearchParams::futilityBase, "pruning"},
	{"FutilityQuad", 12, 0, 100, 2, &SearchParams::futilityQuad, "pruning"},
	{"IIRCutDepth", 7, 2, 20, 1, &SearchParams::iirCutDepth, "pruning"},
	{"IIRReduction", 2, 0, 4, 1, &SearchParams::iirReduction, "pruning"},
	{"LMPDepthCoeff", 16, 4, 60, 2, &SearchParams::lmpDepthCoeff, "pruning"},
	{"LMPBase", 3, 1, 20, 1, &SearchParams::lmpBase, "pruning"},
	{"TrivialPruneDepth", 4, 0, 12, 1, &SearchParams::trivialPruneDepth, "pruning"},
	{"DispersedPruneDepth", 4, 0, 12, 1, &SearchParams::dispersedPruneDepth, "pruning"},
	{"DispersedDistance", 4, 2, 10, 1, &SearchParams::dispersedDistance, "pruning"},
	{"QSearchQuietLimit", 3, 0, 16, 1, &SearchParams::qsearchQuietLimit, "pruning"},

	{"AspirationMinDepth", 4, 1, 16, 1, &SearchParams::aspirationMinDepth, "aspiration"},
	{"AspirationDeltaBase", 10, 4, 200, 4, &SearchParams::aspirationDeltaBase, "aspiration"},
	{"AspirationDeltaDiv", 44000, 4000, 200000, 4000, &SearchParams::aspirationDeltaDiv, "aspiration"},

	{"PolicySelfWeight", 100, 0, 400, 10, &SearchParams::policySelfWeight, "ordering"},
	{"PolicyOppWeight", 100, 0, 400, 10, &SearchParams::policyOppWeight, "ordering"},
	{"HistoryThreatDiv", 128, 16, 1024, 16, &SearchParams::historyThreatDiv, "ordering"},
	{"HistoryQuietDiv", 256, 16, 1024, 32, &SearchParams::historyQuietDiv, "ordering"},
	{"CounterMoveBonus", 20, 0, 200, 5, &SearchParams::counterMoveBonus, "ordering"},
	{"HistoryBonusQuad", 25, 0, 100, 5, &SearchParams::historyBonusQuad, "ordering"},
	{"HistoryBonusLin", 105, 0, 400, 15, &SearchParams::historyBonusLin, "ordering"},
}};

// Additional ordering parameters kept alongside for completeness.
inline constexpr std::array<TuneParamDesc, 3> EXTRA_TUNE_PARAM_DESCS{{
	{"HistoryBonusBias", 130, 0, 500, 20, &SearchParams::historyBonusBias, "ordering"},
	{"NNUEPolicyWeight", 0, 0, 500, 20, &SearchParams::nnuePolicyWeight, "ordering"},
	{"NNUEPolicyMinDepth", 4, 1, 24, 1, &SearchParams::nnuePolicyMinDepth, "ordering"},
}};

template <typename Fn> inline void forEachTuneParam(Fn&& fn) {
	for (const auto& desc : TUNE_PARAM_DESCS)
		fn(desc);
	for (const auto& desc : EXTRA_TUNE_PARAM_DESCS)
		fn(desc);
}

inline const TuneParamDesc* findTuneParam(std::string_view name) {
	for (const auto& desc : TUNE_PARAM_DESCS)
		if (name == desc.name)
			return &desc;
	for (const auto& desc : EXTRA_TUNE_PARAM_DESCS)
		if (name == desc.name)
			return &desc;
	return nullptr;
}
