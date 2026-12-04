// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include <memory>
#include <string>

class Position;
struct Square;

namespace Nnue {

#ifdef MOMOKU_RAPFI_NNUE
class Evaluator;
struct EvaluatorDeleter {
	void operator()(Evaluator*) const;
};
#endif

bool load(const std::string& path, std::string& error);
bool enabled();
const char* isa();
int evaluate(const Position& position, float* wdl = nullptr);
// Evaluates Rapfi NNUE policy logits for the given candidate squares (outScores
// receives raw float logits, one per candidate). Returns false if NNUE is off.
bool evaluatePolicy(const Position& position, const Square* candidates, int count, float* outScores);

} // namespace Nnue
