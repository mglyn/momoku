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

#pragma once

#include "common.h"
#include "search_params.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

// Game rule variants supported by Momoku's rule architecture.
// Bit indices match Rapfi's NNUE weight header `rule_mask`:
//   bit 0 (0x1) = Freestyle (5 or more in a row wins for both players)
//   bit 1 (0x2) = Standard  (exact 5 in a row wins; overlines do not win)
//   bit 2 (0x4) = Renju     (Black exact 5 wins and has forbidden moves; White 5+ wins)
enum class Rule : uint8_t {
	Freestyle = 0,
	Standard = 1,
	Renju = 2,
};

inline constexpr size_t RULE_NB = 3;

constexpr uint32_t ruleMaskBit(Rule rule) noexcept {
	return 1u << static_cast<uint8_t>(rule);
}

constexpr std::string_view ruleName(Rule rule) noexcept {
	switch (rule) {
	case Rule::Freestyle:
		return "freestyle";
	case Rule::Standard:
		return "standard";
	case Rule::Renju:
		return "renju";
	}
	return "freestyle";
}

inline std::optional<Rule> parseRule(std::string_view text) {
	std::string lowered;
	lowered.reserve(text.size());
	for (unsigned char c : text)
		lowered.push_back(static_cast<char>(std::tolower(c)));
	if (lowered == "freestyle")
		return Rule::Freestyle;
	if (lowered == "standard")
		return Rule::Standard;
	if (lowered == "renju")
		return Rule::Renju;
	return std::nullopt;
}

inline std::string formatRuleMask(uint32_t ruleMask) {
	std::string out;
	auto append = [&](std::string_view name) {
		if (!out.empty())
			out += ", ";
		out += name;
	};
	if (ruleMask & ruleMaskBit(Rule::Freestyle))
		append(ruleName(Rule::Freestyle));
	if (ruleMask & ruleMaskBit(Rule::Standard))
		append(ruleName(Rule::Standard));
	if (ruleMask & ruleMaskBit(Rule::Renju))
		append(ruleName(Rule::Renju));
	if (ruleMask & ~0x7u)
		append("other");
	if (out.empty())
		return "none";
	return out;
}

// Per-rule configuration plugin: owns rule metadata, NNUE weight compatibility,
// TT Zobrist isolation salt, and the rule's tuned default SearchParams.
struct RuleProfile {
	Rule rule = Rule::Freestyle;
	std::string_view name = "freestyle";
	uint32_t nnueRuleBit = ruleMaskBit(Rule::Freestyle);
	bool symmetricWeights = true;
	bool implemented = true;
	// Freestyle keeps salt 0 so its Zobrist keys and bench signature stay bit-identical.
	Key zobristSalt = 0ULL;
	SearchParams defaultParams{};
};

// SPSA-tuned default search/pruning/ordering parameters for 15x15 Standard Gomoku
// (tuned strictly on bench/openings/stc_standard_256.json starting from Freestyle defaults).
constexpr SearchParams makeStandardSearchParams() noexcept {
	SearchParams p{};
	p.nnueValueScale = 94;
	p.razorBase = 63;
	p.razorQuad = 10;
	p.futilityBase = 2;
	p.futilityTtSlope = 53;
	p.policySelfWeight = 79;
	p.policyOppWeight = 92;
	p.nnuePolicyWeight = 57;
	p.policyLmrBias = 484;
	p.policyLmrScale = 236;
	p.policyLmrMax = 534;
	return p;
}

inline constexpr std::array<RuleProfile, RULE_NB> RULE_PROFILES{{
	{
		Rule::Freestyle,
		"freestyle",
		ruleMaskBit(Rule::Freestyle),
		true,
		true,
		0ULL,
		SearchParams{},
	},
	{
		Rule::Standard,
		"standard",
		ruleMaskBit(Rule::Standard),
		true,
		true,
		0x8c7f3b5a1e6d2409ULL,
		makeStandardSearchParams(),
	},
	{
		Rule::Renju,
		"renju",
		ruleMaskBit(Rule::Renju),
		false,
		true,
		0x4a9e6d2c71f853b1ULL,
		SearchParams{},
	},
}};

constexpr const RuleProfile& ruleProfile(Rule rule) noexcept {
	const size_t idx = static_cast<size_t>(rule);
	return RULE_PROFILES[idx < RULE_NB ? idx : 0];
}

// Keep SearchParams member defaults and TuneParamDesc defaultValue strictly synchronized.
static_assert(
	[]() constexpr {
		const SearchParams defaults = ruleProfile(Rule::Freestyle).defaultParams;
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
	"Freestyle RuleProfile defaults must match TuneParamDesc::defaultValue");

// Ensure every RuleProfile's default parameters stay within declared [minValue, maxValue] bounds.
static_assert(
	[]() constexpr {
		for (const auto& profile : RULE_PROFILES) {
			const SearchParams& defaults = profile.defaultParams;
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
	"All RuleProfile defaults must stay within TuneParamDesc [minValue, maxValue]");

// Resolve effective SearchParams for a rule profile, preserving any explicitly
// overridden parameter while letting all non-overridden fields inherit the rule's defaults.
template <typename LookupOverride>
inline SearchParams resolveSearchParams(const RuleProfile& profile, LookupOverride&& lookupOverride) {
	SearchParams resolved = profile.defaultParams;
	forEachTuneParam([&](const TuneParamDesc& desc) {
		if (std::optional<int> overridden = lookupOverride(std::string_view(desc.name)))
			resolved.*(desc.field) = *overridden;
	});
	return resolved;
}
