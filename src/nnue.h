// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <string>
class Position;
namespace Nnue {
bool load(const std::string& path, std::string& error);
bool enabled();
int evaluate(const Position& position);
} // namespace Nnue
