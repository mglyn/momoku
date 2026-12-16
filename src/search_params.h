// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include "rule.h"

#include <array>
#include <cstddef>
#include <optional>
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
	int razorBase = 43;
	int razorQuad = 12;
	int futilityMaxDepth = 24;
	int futilityBase = 35;
	int futilitySlope = 34;
	int futilityTtSlope = 42;
	int iirCutDepth = 7;
	int iirReduction = 2;
	int lmpDepthCoeff = 11; // tenths: 16 -> 1.6
	int lmpBase = 1;
	int trivialPruneDepth = 3;
	int dispersedPruneDepth = 3;
	int dispersedDistance = 2;
	int qsearchQuietLimit = 5;

	// Aspiration window
	int aspirationMinDepth = 5;
	int aspirationDeltaBase = 9;
	int aspirationDeltaDiv = 40483;

	// Move ordering / selection weights
	int policySelfWeight = 83;
	int policyOppWeight = 101;
	int historyThreatDiv = 161;
	int historyQuietDiv = 266;
	int counterMoveBonus = 29;
	int historyBonusQuad = 24;
	int historyBonusLin = 73;
	int historyBonusBias = 107;
	int nnuePolicyWeight = 52;
	int nnuePolicyMinDepth = 1;
	int policyLmrBias = 486;
	int policyLmrScale = 252;
	int policyLmrMax = 500;
	int policyPruneMaxDepth = 16;
	int policyPruneBias = 372;
	int policyPruneSlope = 24;

	// Clock time management (only used for `go btime/wtime/binc/winc`).
	// moveOverhead: ms reserved per move for protocol / OS latency.
	// timeMovesToGo: assumed remaining own moves when splitting the clock.
	// timeOptimumPct / timeMaximumPct: soft per-move target and hard cap (percent of the target).
	// timeIterStopPct: no new iteration once this share of the target is used.
	int moveOverhead = 10;
	int timeMovesToGo = 20;
	int timeOptimumPct = 100;
	int timeMaximumPct = 400;
	int timeIterStopPct = 60;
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

inline constexpr std::array<TuneParamDesc, 30> TUNE_PARAM_DESCS{{
	{"NNUEValueScale", 100, 25, 400, 10, &SearchParams::nnueValueScale, "nnue"},
	{"NNUEPruning", 0, 0, 2, 1, &SearchParams::nnuePruning, "nnue"},
	{"NNUERazorScale", 100, 25, 300, 10, &SearchParams::nnueRazorScale, "nnue"},
	{"NNUEFutilityScale", 100, 25, 300, 10, &SearchParams::nnueFutilityScale, "nnue"},
	{"NNUEMoveCountScale", 100, 25, 300, 10, &SearchParams::nnueMoveCountScale, "nnue"},

	{"RazorMaxDepth", 14, 0, 24, 1, &SearchParams::razorMaxDepth, "pruning"},
	{"RazorBase", 43, 0, 500, 12, &SearchParams::razorBase, "pruning"},
	{"RazorQuad", 12, 0, 100, 2, &SearchParams::razorQuad, "pruning"},
	{"FutilityMaxDepth", 24, 0, 32, 1, &SearchParams::futilityMaxDepth, "pruning"},
	{"FutilityBase", 35, 0, 600, 15, &SearchParams::futilityBase, "pruning"},
	{"FutilitySlope", 34, 0, 100, 4, &SearchParams::futilitySlope, "pruning"},
	{"FutilityTtSlope", 42, 0, 100, 4, &SearchParams::futilityTtSlope, "pruning"},
	{"IIRCutDepth", 7, 2, 20, 1, &SearchParams::iirCutDepth, "pruning"},
	{"IIRReduction", 2, 0, 4, 1, &SearchParams::iirReduction, "pruning"},
	{"LMPDepthCoeff", 11, 4, 60, 2, &SearchParams::lmpDepthCoeff, "pruning"},
	{"LMPBase", 1, 1, 20, 1, &SearchParams::lmpBase, "pruning"},
	{"TrivialPruneDepth", 3, 0, 12, 1, &SearchParams::trivialPruneDepth, "pruning"},
	{"DispersedPruneDepth", 3, 0, 12, 1, &SearchParams::dispersedPruneDepth, "pruning"},
	{"DispersedDistance", 2, 2, 10, 1, &SearchParams::dispersedDistance, "pruning"},
	{"QSearchQuietLimit", 5, 0, 16, 1, &SearchParams::qsearchQuietLimit, "pruning"},

	{"AspirationMinDepth", 5, 1, 16, 1, &SearchParams::aspirationMinDepth, "aspiration"},
	{"AspirationDeltaBase", 9, 4, 200, 4, &SearchParams::aspirationDeltaBase, "aspiration"},
	{"AspirationDeltaDiv", 40483, 4000, 200000, 4000, &SearchParams::aspirationDeltaDiv, "aspiration"},

	{"PolicySelfWeight", 83, 0, 400, 10, &SearchParams::policySelfWeight, "ordering"},
	{"PolicyOppWeight", 101, 0, 400, 10, &SearchParams::policyOppWeight, "ordering"},
	{"HistoryThreatDiv", 161, 16, 1024, 16, &SearchParams::historyThreatDiv, "ordering"},
	{"HistoryQuietDiv", 266, 16, 1024, 32, &SearchParams::historyQuietDiv, "ordering"},
	{"CounterMoveBonus", 29, 0, 200, 5, &SearchParams::counterMoveBonus, "ordering"},
	{"HistoryBonusQuad", 24, 0, 100, 5, &SearchParams::historyBonusQuad, "ordering"},
	{"HistoryBonusLin", 73, 0, 400, 15, &SearchParams::historyBonusLin, "ordering"},
}};

// Additional ordering and policy-LMR/pruning parameters kept alongside for completeness.
inline constexpr std::array<TuneParamDesc, 14> EXTRA_TUNE_PARAM_DESCS{{
	{"HistoryBonusBias", 107, 0, 500, 20, &SearchParams::historyBonusBias, "ordering"},
	{"NNUEPolicyWeight", 52, 0, 500, 8, &SearchParams::nnuePolicyWeight, "ordering"},
	{"NNUEPolicyMinDepth", 1, 1, 24, 1, &SearchParams::nnuePolicyMinDepth, "ordering"},
	{"PolicyLmrBias", 486, 0, 600, 20, &SearchParams::policyLmrBias, "pruning"},
	{"PolicyLmrScale", 252, 0, 1000, 25, &SearchParams::policyLmrScale, "pruning"},
	{"PolicyLmrMax", 500, 0, 1000, 25, &SearchParams::policyLmrMax, "pruning"},
	{"PolicyPruneMaxDepth", 16, 0, 32, 2, &SearchParams::policyPruneMaxDepth, "pruning"},
	{"PolicyPruneBias", 372, 0, 600, 20, &SearchParams::policyPruneBias, "pruning"},
	{"PolicyPruneSlope", 24, 1, 80, 4, &SearchParams::policyPruneSlope, "pruning"},
	{"MoveOverhead", 10, 0, 500, 5, &SearchParams::moveOverhead, "time"},
	{"TimeMovesToGo", 20, 6, 60, 2, &SearchParams::timeMovesToGo, "time"},
	{"TimeOptimumPct", 100, 25, 300, 10, &SearchParams::timeOptimumPct, "time"},
	{"TimeMaximumPct", 400, 100, 1000, 50, &SearchParams::timeMaximumPct, "time"},
	{"TimeIterStopPct", 60, 20, 100, 5, &SearchParams::timeIterStopPct, "time"},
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

// Standard (exact-5, overlines do not win) NNUE-tuned default search parameters.
// Tuned via 29-parameter SPSA strictly on bench/openings/stc_standard_256.json
// (Polyak-Ruppert average of the final 50 iterations; classical-only PolicySelf/OppWeight
// and clock-management parameters remain at Freestyle defaults).
constexpr SearchParams makeStandardDefaultSearchParams() noexcept {
	SearchParams p{};
	p.nnueValueScale = 95;
	p.razorBase = 64;
	p.razorQuad = 14;
	p.futilityMaxDepth = 23;
	p.futilityBase = 1;
	p.futilitySlope = 32;
	p.futilityTtSlope = 53;
	p.iirCutDepth = 8;
	p.lmpDepthCoeff = 12;
	p.aspirationDeltaDiv = 39166;
	p.historyThreatDiv = 159;
	p.historyQuietDiv = 253;
	p.counterMoveBonus = 32;
	p.historyBonusQuad = 23;
	p.historyBonusLin = 75;
	p.historyBonusBias = 122;
	p.nnuePolicyWeight = 60;
	p.policyLmrBias = 465;
	p.policyLmrScale = 233;
	p.policyLmrMax = 540;
	return p;
}

// Per-rule default search parameters, indexed by Rule (Freestyle / Standard / Renju).
// Keeping all rule parameter tables in search_params.h lets rule.h stay a minimal rule-ID
// header and makes cross-rule parameter comparison and tuning self-contained.
inline constexpr std::array<SearchParams, RULE_NB> RULE_DEFAULT_SEARCH_PARAMS{{
	SearchParams{},					   // Rule::Freestyle
	makeStandardDefaultSearchParams(), // Rule::Standard
	SearchParams{},					   // Rule::Renju
}};

constexpr const SearchParams& defaultSearchParams(Rule rule) noexcept {
	const size_t idx = static_cast<size_t>(rule);
	return RULE_DEFAULT_SEARCH_PARAMS[idx < RULE_NB ? idx : 0];
}

// Keep Freestyle defaults and TuneParamDesc::defaultValue strictly synchronized.
static_assert(
	[]() constexpr {
		const SearchParams& defaults = defaultSearchParams(Rule::Freestyle);
		for (const auto& desc : TUNE_PARAM_DESCS) {
			if (defaults.*(desc.field) != desc.defaultValue)
				return false;
		}
		for (const auto& desc : EXTRA_TUNE_PARAM_DESCS) {
			if (defaults.*(desc.field) != desc.defaultValue)
				return false;
		}
		return true;
	}(),
	"Freestyle defaultSearchParams must match TuneParamDesc::defaultValue");

// Ensure every rule's default search parameters stay within declared [minValue, maxValue] bounds.
static_assert(
	[]() constexpr {
		for (Rule rule : ALL_RULES) {
			const SearchParams& defaults = defaultSearchParams(rule);
			for (const auto& desc : TUNE_PARAM_DESCS) {
				const int v = defaults.*(desc.field);
				if (v < desc.minValue || v > desc.maxValue)
					return false;
			}
			for (const auto& desc : EXTRA_TUNE_PARAM_DESCS) {
				const int v = defaults.*(desc.field);
				if (v < desc.minValue || v > desc.maxValue)
					return false;
			}
		}
		return true;
	}(),
	"All per-rule defaultSearchParams must stay within TuneParamDesc [minValue, maxValue]");

// Resolve effective SearchParams from a base defaults snapshot, preserving any explicitly
// overridden parameter while letting all non-overridden fields inherit the defaults.
template <typename LookupOverride>
inline SearchParams resolveSearchParams(const SearchParams& defaults, LookupOverride&& lookupOverride) {
	SearchParams resolved = defaults;
	forEachTuneParam([&](const TuneParamDesc& desc) {
		if (std::optional<int> overridden = lookupOverride(std::string_view(desc.name)))
			resolved.*(desc.field) = *overridden;
	});
	return resolved;
}

template <typename LookupOverride> inline SearchParams resolveSearchParams(Rule rule, LookupOverride&& lookupOverride) {
	return resolveSearchParams(defaultSearchParams(rule), static_cast<LookupOverride&&>(lookupOverride));
}
