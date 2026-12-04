/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2022  Rapfi developers
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "layers/vec.h"
#include "network.h"

#include <array>

namespace Momoku::NNUE {
/// Power3[i] = 3^i, used to compose base-3 line-shape codes.
inline constexpr auto Power3 = []() {
	auto pow3 = std::array<int, 16>{};
	for (size_t i = 0; i < pow3.size(); i++)
		pow3[i] = i ? 3 * pow3[i - 1] : 1;
	return pow3;
}();

/// Direction steps of the four update lines (right, down, up-right, down-right).
inline constexpr int DX[4] = {1, 0, 1, 1};
inline constexpr int DY[4] = {0, 1, -1, 1};

// SIMD shorthands shared by the mix implementations, fixed to the native instruction
// set and alignment this binary is compiled for.
inline constexpr int Alignment = simd::NativeAlignment;
inline constexpr simd::InstructionType IT = simd::NativeInstType;
template <size_t Size, typename T> using Batch = simd::detail::VecBatch<Size, T, IT>;
template <typename FT, typename TT> using Convert = simd::detail::VecCvt<FT, TT, IT>;
using I8LS = simd::detail::VecLoadStore<int8_t, Alignment, IT>;
using I16LS = simd::detail::VecLoadStore<int16_t, Alignment, IT>;
using I32LS = simd::detail::VecLoadStore<int32_t, Alignment, IT>;
using F32LS = simd::detail::VecLoadStore<float, Alignment, IT>;
using I8Op = simd::detail::VecOp<int8_t, IT>;
using I16Op = simd::detail::VecOp<int16_t, IT>;
using I32Op = simd::detail::VecOp<int32_t, IT>;
using F32Op = simd::detail::VecOp<float, IT>;

struct alignas(64) ValueSumType {
	static constexpr int NGroup = 3;

	std::array<int32_t, FeatureDim> global;
	std::array<int32_t, FeatureDim> group[NGroup][NGroup];
};

// Make sure we have proper alignment for SIMD operations
static_assert(offsetof(ValueSumType, global) % 64 == 0);
static_assert(offsetof(ValueSumType, group) % 64 == 0);

// Each version stores row indices. A move appends changed rows, so undo only
// rewinds the version. Capacities are Rapfi's bounds for a full 15x15 board.
class Accumulator {
  public:
	explicit Accumulator(const Weight& w);
	// Version zero is initialized once and never overwritten by move().
	void clear() {
		currentVersion = 0;
	}
	void move(const Weight& w, int pieceColor, int x, int y);
	void undo() {
		assert(currentVersion > 0);
		--currentVersion;
	}
	std::tuple<float, float, float> evaluateValue(const Weight& w) const;
	void evaluatePolicy(const Weight& w, const int* candidates, int count, float* scores) const;

  private:
	static constexpr int boardSize = 15;
	static constexpr int outerBoardSize = boardSize + 2;
	static constexpr int cells = boardSize * boardSize;
	static constexpr int outerCells = outerBoardSize * outerBoardSize;
	struct ChangeNum {
		uint16_t inner, outer;
	};

	int currentVersion = 0;
	int8_t groupIndex[boardSize];
	ChangeNum versionChangeNumTable[cells + 1];
	uint16_t versionInnerIndexTable[(cells + 1) * cells];
	uint16_t versionOuterIndexTable[(cells + 1) * outerCells];
	std::array<uint32_t, 4> indexTable[7646];
	alignas(64) std::array<int16_t, FeatureDim> mapSum[7646];
	alignas(64) std::array<int16_t, FeatDWConvDim> mapConv[23699];
	ValueSumType valueSumTable[cells + 1];

	void initIndexTable();
};

} // namespace Momoku::NNUE
