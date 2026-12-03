// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <istream>
#include <vector>

namespace Momoku::NNUE {
std::vector<char> decodeWeightFrames(std::istream& file, std::size_t maxBytes);
}
