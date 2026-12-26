// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include "common.h"
#include "rule.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

class Position;

namespace Nnue {

enum class HugePageMode {
	Auto,
	On,
	Off,
};

// Load a single shared weight file for both perspectives (symmetric rules such as
// Freestyle/Standard). Passing "<internal>" or "default" unloads NNUE.
bool load(const std::string& path, std::string& error, Rule rule = Rule::Freestyle);
// Load or clear one perspective slot (P1 = Black-to-move, P2 = White-to-move).
// NNUE becomes active once both slots hold weights compatible with the active rule.
bool loadSide(Piece side, const std::string& path, std::string& error, Rule rule = Rule::Freestyle);
// Atomically load a Black/White weight pair (asymmetric rules such as Renju).
// Passing identical paths shares a single Weight allocation; passing "<internal>" / "default"
// for both unloads NNUE.
bool loadPair(const std::string& blackPath, const std::string& whitePath, std::string& error,
			  Rule rule = Rule::Freestyle);
// Load or clear an optional per-position scalar policy gauge sidecar JSON bound by
// SHA-256 to the currently loaded NNUE weight(s). Passing "<none>", "<internal>", or ""
// clears the active gauge. Automatically cleared if weights are unloaded or switched
// to a different SHA-256.
bool loadPolicyGauge(const std::string& path, std::string& error);
void clearPolicyGauge();
bool hasPolicyGauge();
void unload();
// Unload any loaded or staged weights that do not support `rule`.
bool unloadIfIncompatible(Rule rule);
// RAII guard that snapshots the active global NNUE weights, rule masks, thread
// count, and huge-page setting on construction and restores them on destruction
// (e.g. isolating `bench` from the parent UCI session even on load failures).
class ScopedState {
  public:
	ScopedState();
	~ScopedState() noexcept;
	ScopedState(const ScopedState&) = delete;
	ScopedState& operator=(const ScopedState&) = delete;

  private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};
void setHugePages(HugePageMode mode);
HugePageMode hugePages();
void setThreadCount(size_t threads);
size_t threadCount();
bool enabled();
uint32_t loadedRuleMask();
bool supportsRule(Rule rule);
bool isDualWeight();
const char* isa();
int evaluate(const Position& position, float* wdl = nullptr);
// Evaluates Rapfi NNUE policy logits for the given candidate squares (outScores
// receives raw float logits, one per candidate). When an NNUEPolicyGaugeFile is active
// and outGaugeOffset is non-null, writes the per-position scalar gauge offset c(x)
// (0.0f when no gauge sidecar is active). Returns false if NNUE is off.
bool evaluatePolicy(const Position& position, const Square* candidates, int count, float* outScores,
					float* outGaugeOffset = nullptr);

} // namespace Nnue
