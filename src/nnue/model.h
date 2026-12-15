// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include "common.h"
#include "mix10/network.h"

#include <memory>
#include <variant>

namespace Momoku::NNUE {

// Existing Mix9sVQ network types live in Momoku::NNUE (network.h) so all
// existing Mix9sVQ backends and SIMD tests stay zero-overhead and unchanged.
struct Weight;

using WeightVariant = std::variant<std::shared_ptr<const Weight>, std::shared_ptr<const mix10::Weight<64>>,
								   std::shared_ptr<const mix10::Weight<96>>>;

struct LoadedModel {
	WeightVariant weight;
	ArchKind archKind = ArchKind::Mix9sVQ;
	uint32_t archHash = 0;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;
};

NetworkHeader inspectNetworkHeader(const char* path);
LoadedModel loadModel(const char* path, uint32_t requiredRuleMask = 0, bool useHugePages = true);
WeightVariant cloneWeightForHugePages(const WeightVariant& weight, bool useHugePages);

inline const void* weightIdentity(const WeightVariant& w) noexcept {
	return std::visit([](const auto& ptr) -> const void* { return ptr.get(); }, w);
}

inline bool isWeightLoaded(const WeightVariant& w) noexcept {
	return weightIdentity(w) != nullptr;
}

} // namespace Momoku::NNUE
