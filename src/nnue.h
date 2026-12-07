// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include <cstddef>
#include <string>

class Position;
struct Square;

namespace Nnue {

enum class HugePageMode {
	Auto,
	On,
	Off,
};

bool load(const std::string& path, std::string& error);
void setHugePages(HugePageMode mode);
HugePageMode hugePages();
void setThreadCount(size_t threads);
size_t threadCount();
bool enabled();
const char* isa();
int evaluate(const Position& position, float* wdl = nullptr);
// Evaluates Rapfi NNUE policy logits for the given candidate squares (outScores
// receives raw float logits, one per candidate). Returns false if NNUE is off.
bool evaluatePolicy(const Position& position, const Square* candidates, int count, float* outScores);

} // namespace Nnue
