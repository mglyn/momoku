// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace Momoku::NNUE {

namespace detail {
#if defined(__SANITIZE_ADDRESS__)
inline constexpr bool HasAsan = true;
#elif defined(__has_feature)
inline constexpr bool HasAsan = __has_feature(address_sanitizer);
#else
inline constexpr bool HasAsan = false;
#endif

inline constexpr size_t HugePageSize = 2 * 1024 * 1024;

inline size_t roundUpHugePage(size_t bytes) {
	return ((bytes + HugePageSize - 1) / HugePageSize) * HugePageSize;
}

inline void* allocLargePages(size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	if constexpr (!HasAsan) {
		const size_t rounded = roundUpHugePage(bytes);
		void* mem = nullptr;
		if (posix_memalign(&mem, HugePageSize, rounded) == 0 && mem) {
			(void)madvise(mem, rounded, MADV_HUGEPAGE);
			return mem;
		}
	}
#else
	(void)bytes;
#endif
	return nullptr;
}

inline void freeLargePages(void* ptr, size_t bytes) noexcept {
	if (!ptr)
		return;
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
	if constexpr (!HasAsan) {
		(void)madvise(ptr, roundUpHugePage(bytes), MADV_NOHUGEPAGE);
	}
#else
	(void)bytes;
#endif
	std::free(ptr);
}

inline void* allocAligned64(size_t bytes) {
	const size_t rounded = ((bytes + 63) / 64) * 64;
	return ::operator new(rounded, std::align_val_t{64});
}

inline void freeAligned64(void* ptr) noexcept {
	::operator delete(ptr, std::align_val_t{64});
}
} // namespace detail

template <typename T> struct LargePageDeleter {
	bool huge = false;
	void operator()(T* ptr) const noexcept {
		if (!ptr)
			return;
		if (huge) {
			ptr->~T();
			detail::freeLargePages(ptr, sizeof(T));
		} else {
			delete ptr;
		}
	}
};

template <typename T, typename... Args>
std::unique_ptr<T, LargePageDeleter<T>> makeLargeUniqueIf(bool useHugePages, Args&&... args) {
	if (useHugePages) {
		if (void* mem = detail::allocLargePages(sizeof(T))) {
			try {
				return std::unique_ptr<T, LargePageDeleter<T>>(new (mem) T(std::forward<Args>(args)...),
															   LargePageDeleter<T>{true});
			} catch (...) {
				detail::freeLargePages(mem, sizeof(T));
				throw;
			}
		}
	}
	return std::unique_ptr<T, LargePageDeleter<T>>(new T(std::forward<Args>(args)...), LargePageDeleter<T>{false});
}

template <typename T, typename... Args> std::unique_ptr<T, LargePageDeleter<T>> makeLargeUnique(Args&&... args) {
	return makeLargeUniqueIf<T>(true, std::forward<Args>(args)...);
}

template <typename T, typename... Args> std::shared_ptr<T> makeLargeSharedIf(bool useHugePages, Args&&... args) {
	return std::shared_ptr<T>(makeLargeUniqueIf<T>(useHugePages, std::forward<Args>(args)...));
}

template <typename T, typename... Args> std::shared_ptr<T> makeLargeShared(Args&&... args) {
	return makeLargeSharedIf<T>(true, std::forward<Args>(args)...);
}

// 64-byte-aligned (and optionally huge-page-backed) contiguous array of trivial rows.
template <typename T> struct AlignedArrayDeleter {
	size_t bytes = 0;
	bool huge = false;
	void operator()(T* ptr) const noexcept {
		if (!ptr)
			return;
		if (huge)
			detail::freeLargePages(ptr, bytes);
		else
			detail::freeAligned64(ptr);
	}
};

template <typename T> using LargeAlignedArray = std::unique_ptr<T[], AlignedArrayDeleter<T>>;

template <typename T> LargeAlignedArray<T> makeLargeAlignedArray(size_t count, bool useHugePages) {
	static_assert(std::is_trivially_destructible_v<T>);
	const size_t bytes = count * sizeof(T);
	if (bytes == 0)
		return LargeAlignedArray<T>(nullptr, AlignedArrayDeleter<T>{0, false});
	if (useHugePages) {
		if (void* mem = detail::allocLargePages(bytes))
			return LargeAlignedArray<T>(static_cast<T*>(mem), AlignedArrayDeleter<T>{bytes, true});
	}
	void* mem = detail::allocAligned64(bytes);
	return LargeAlignedArray<T>(static_cast<T*>(mem), AlignedArrayDeleter<T>{bytes, false});
}

// Shared 15x15 Gomoku NNUE constants and binary framing metadata.
inline constexpr uint32_t WeightMagic = 0xacd8cc6a;
inline constexpr uint32_t BoardSize15Bit = 1u << 14;
inline constexpr int BoardDim = 15;
inline constexpr int OuterBoardDim = BoardDim + 2;
inline constexpr int BoardCells = BoardDim * BoardDim;
inline constexpr int OuterCells = OuterBoardDim * OuterBoardDim;
inline constexpr int ShapeNum = 442503;
inline constexpr int ValueGroupGrid = 3;
inline constexpr int ValueGroupSpan = BoardDim / ValueGroupGrid;
inline constexpr int NumValueGroups = ValueGroupGrid * ValueGroupGrid;
inline constexpr int GroupCells = ValueGroupSpan * ValueGroupSpan;
inline constexpr int RayRadius = 5;
inline constexpr int ConvBoxRadius = RayRadius + 1;
inline constexpr int ConvBoxSpan = 2 * ConvBoxRadius + 1;

static_assert(BoardDim % ValueGroupGrid == 0);
static_assert(GroupCells <= 32);

/// Weights of one fully-connected layer (int8 weights + int32 biases).
template <int OutSize, int InSize> struct FCWeight {
	int8_t weight[OutSize * InSize];
	int32_t bias[OutSize];
};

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

inline constexpr std::array<int8_t, BoardDim> GroupIndex15 = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2};

// Cells in the 13x13 local delta box reachable by the 3x3 depthwise convolution
// of any cell along the 4 star rays of radius 5 around the move.
inline constexpr auto TouchedConvMask = []() {
	std::array<uint16_t, ConvBoxSpan> mask{};
	for (int ly = 0; ly < ConvBoxSpan; ++ly) {
		const int ry = ly - ConvBoxRadius;
		uint16_t m = 0;
		for (int lx = 0; lx < ConvBoxSpan; ++lx) {
			const int rx = lx - ConvBoxRadius;
			const int ax = rx < 0 ? -rx : rx;
			const int ay = ry < 0 ? -ry : ry;
			const int ad = (rx - ry) < 0 ? (ry - rx) : (rx - ry);
			const int as = (rx + ry) < 0 ? -(rx + ry) : (rx + ry);
			if (ax <= 1 || ay <= 1 || ad <= 2 || as <= 2)
				m |= uint16_t(1u << lx);
		}
		mask[ly] = m;
	}
	return mask;
}();

// Precomputed 25-bit reachability masks per 5x5 value-sum group for every 15x15 move square.
inline constexpr auto TouchedGroupMasks = []() {
	std::array<std::array<uint32_t, NumValueGroups>, BoardCells> tbl{};
	for (int y = 0; y < BoardDim; ++y) {
		for (int x = 0; x < BoardDim; ++x) {
			const int bx0 = x - RayRadius;
			const int by0 = y - RayRadius;
			for (int gi = 0; gi < ValueGroupGrid; ++gi) {
				for (int gj = 0; gj < ValueGroupGrid; ++gj) {
					uint32_t mask = 0;
					for (int dy = 0; dy < ValueGroupSpan; ++dy) {
						const int yi = gi * ValueGroupSpan + 1 + dy;
						const int ly = yi - by0;
						if (ly < 0 || ly >= ConvBoxSpan)
							continue;
						for (int dx = 0; dx < ValueGroupSpan; ++dx) {
							const int xi = gj * ValueGroupSpan + 1 + dx;
							const int lx = xi - bx0;
							if (lx < 0 || lx >= ConvBoxSpan)
								continue;
							if (TouchedConvMask[ly] & (1u << lx))
								mask |= (1u << (dy * ValueGroupSpan + dx));
						}
					}
					tbl[y * BoardDim + x][gi * ValueGroupGrid + gj] = mask;
				}
			}
		}
	}
	return tbl;
}();

inline constexpr auto GroupBitToOuterOff = []() {
	std::array<uint8_t, GroupCells> off{};
	for (int dy = 0; dy < ValueGroupSpan; ++dy)
		for (int dx = 0; dx < ValueGroupSpan; ++dx)
			off[dy * ValueGroupSpan + dx] = static_cast<uint8_t>(dy * OuterBoardDim + dx);
	return off;
}();

inline constexpr auto GroupBaseOuter = []() {
	std::array<int, NumValueGroups> base{};
	for (int gi = 0; gi < ValueGroupGrid; ++gi)
		for (int gj = 0; gj < ValueGroupGrid; ++gj)
			base[gi * ValueGroupGrid + gj] = (gi * ValueGroupSpan + 1) * OuterBoardDim + (gj * ValueGroupSpan + 1);
	return base;
}();

inline constexpr auto InnerToOuter = []() {
	std::array<uint16_t, BoardCells> lut{};
	for (int y = 0; y < BoardDim; ++y)
		for (int x = 0; x < BoardDim; ++x)
			lut[y * BoardDim + x] = static_cast<uint16_t>((y + 1) * OuterBoardDim + (x + 1));
	return lut;
}();

/// Init the 4-direction line-shape codes of all 15x15 cells for an empty board.
inline void initEmptyLineIndexTable(std::array<uint32_t, 4>* indexTable) noexcept {
	constexpr int length = 11;
	constexpr int half = length / 2;

	auto getBorderEncoding = [=](int left, int right) -> uint32_t {
		assert(0 <= left && left <= half);
		assert(0 <= right && right <= half);

		if (left == half && right == half)
			return 0;
		if (right == half) {
			uint32_t code = 2 * Power3[length];
			const int leftDist = half - left;
			for (int i = 1; i < leftDist; i++)
				code += 1 * Power3[length - i];
			return code;
		}
		uint32_t code = 1 * Power3[length];
		const int leftDist = half - left;
		const int rightDist = half - right;
		const int rightTwos = std::min(leftDist, rightDist);
		const int leftTwos = std::min(leftDist, rightDist - 1);

		for (int i = 0; i < rightTwos; i++)
			code += 2 * Power3[i];
		for (int i = 0; i < leftTwos; i++)
			code += 2 * Power3[length - 1 - i];

		for (int i = rightTwos; i < rightDist - 1; i++)
			code += 1 * Power3[i];
		for (int i = leftTwos; i < leftDist - 1; i++)
			code += 1 * Power3[length - 1 - i];

		return code;
	};

	for (int y = 0; y < BoardDim; y++) {
		for (int x = 0; x < BoardDim; x++) {
			auto& idxs = indexTable[y * BoardDim + x];
			const int distx0 = std::min(x, half);
			const int distx1 = std::min(BoardDim - 1 - x, half);
			const int disty0 = std::min(y, half);
			const int disty1 = std::min(BoardDim - 1 - y, half);

			idxs[0] = getBorderEncoding(distx0, distx1);
			idxs[1] = getBorderEncoding(disty0, disty1);
			idxs[2] = getBorderEncoding(std::min(distx0, disty1), std::min(distx1, disty0));
			idxs[3] = getBorderEncoding(std::min(distx0, disty0), std::min(distx1, disty1));

			assert(idxs[0] < ShapeNum);
			assert(idxs[1] < ShapeNum);
			assert(idxs[2] < ShapeNum);
			assert(idxs[3] < ShapeNum);
		}
	}
}

inline void prefetchLine(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
	__builtin_prefetch(ptr, 0, 3);
#else
	(void)ptr;
#endif
}

template <int Dim> inline void prefetchFeatureRows(const int16_t* row) noexcept {
	for (size_t offset = 0; offset < Dim * sizeof(*row); offset += 64)
		prefetchLine(reinterpret_cast<const char*>(row) + offset);
}

// Supported NNUE network architectures (rule-agnostic; rule compatibility is
// validated independently via the weight header's ruleMask for Freestyle,
// Standard, and Renju).
enum class ArchKind {
	Mix9sVQ,
	Mix10_64,
	Mix10_96,
	Mix10VQ_64_16k,
	Mix10VQ_96_16k,
	Mix10VQ_64_64k,
	Mix10VQ_96_64k,
};

enum class EvalTier {
	Small,
	Large,
};

struct ArchSpec {
	ArchKind kind;
	const char* name;
	uint32_t archHash;
	int featureDim;
	int dwconvDim;
	int valueDim;
	int codebookSize; // 0 => uncompressed direct mapping table
};

inline constexpr uint32_t Mix9sVQArchHash = 0x84e275f6u;
inline constexpr uint32_t Mix10_64ArchHash = 0xb5330650u;
inline constexpr uint32_t Mix10_96ArchHash = 0xb5330654u;
inline constexpr uint32_t Mix10VQ_64_16kArchHash = 0xb85af93du;
inline constexpr uint32_t Mix10VQ_96_16kArchHash = 0x9e362f96u;
inline constexpr uint32_t Mix10VQ_64_64kArchHash = 0xa0ac13d2u;
inline constexpr uint32_t Mix10VQ_96_64kArchHash = 0x86c0c579u;

inline constexpr std::array<ArchSpec, 7> SupportedArches = {{
	{ArchKind::Mix9sVQ, "Mix9SVQ", Mix9sVQArchHash, 64, 32, 64, 65536},
	{ArchKind::Mix10_64, "Mix10-64f", Mix10_64ArchHash, 64, 32, 64, 0},
	{ArchKind::Mix10_96, "Mix10-96f", Mix10_96ArchHash, 96, 32, 64, 0},
	{ArchKind::Mix10VQ_64_16k, "Mix10VQ-64f-16k", Mix10VQ_64_16kArchHash, 64, 32, 64, 16384},
	{ArchKind::Mix10VQ_96_16k, "Mix10VQ-96f-16k", Mix10VQ_96_16kArchHash, 96, 32, 64, 16384},
	{ArchKind::Mix10VQ_64_64k, "Mix10VQ-64f-64k", Mix10VQ_64_64kArchHash, 64, 32, 64, 65536},
	{ArchKind::Mix10VQ_96_64k, "Mix10VQ-96f-64k", Mix10VQ_96_64kArchHash, 96, 32, 64, 65536},
}};

inline constexpr const ArchSpec* findArchByHash(uint32_t archHash) noexcept {
	for (const auto& spec : SupportedArches) {
		if (spec.archHash == archHash)
			return &spec;
	}
	return nullptr;
}

inline constexpr const char* archKindName(ArchKind kind) noexcept {
	for (const auto& spec : SupportedArches) {
		if (spec.kind == kind)
			return spec.name;
	}
	return "unknown";
}

struct NetworkHeader {
	uint32_t archHash = 0;
	ArchKind archKind = ArchKind::Mix9sVQ;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;
};

} // namespace Momoku::NNUE
