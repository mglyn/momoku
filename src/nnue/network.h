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

inline constexpr int ShapeNum = 442503;
/// Weights of one fully-connected layer (int8 weights + int32 biases).
template <int OutSize, int InSize> struct FCWeight {
	int8_t weight[OutSize * InSize];
	int32_t bias[OutSize];
};

constexpr uint32_t ArchHashBase = 0x84a071fe;
constexpr int FeatureDim = 64;
constexpr int PolicyDim = 32;
constexpr int ValueDim = 64;
constexpr int FeatDWConvDim = 32;
constexpr int PolicyPWConvDim = 16;
constexpr int NumHeadBucket = 1;

template <int OutSize, int InSize> struct StarBlockWeight {
	FCWeight<OutSize * 2, InSize> value_corner_up1;
	FCWeight<OutSize * 2, InSize> value_corner_up2;
	FCWeight<OutSize, OutSize> value_corner_down;
};

struct alignas(64) Weight {
	// 1  mapping layer
	int16_t codebook[2][65536][FeatureDim];
	uint16_t mapping_index[2][ShapeNum];
	char __padding_to_64bytes_0[36];

	// 2  Depthwise conv
	int16_t feature_dwconv_weight[9][FeatDWConvDim];
	int16_t feature_dwconv_bias[FeatDWConvDim];

	struct HeadBucket {
		// 3  Policy dynamic pointwise conv
		FCWeight<PolicyDim * 2, FeatureDim> policy_pwconv_layer_l1;
		FCWeight<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2> policy_pwconv_layer_l2;

		// 4  Value Group MLP (layer 1,2)
		StarBlockWeight<ValueDim, FeatureDim> value_corner;
		StarBlockWeight<ValueDim, FeatureDim> value_edge;
		StarBlockWeight<ValueDim, FeatureDim> value_center;
		StarBlockWeight<ValueDim, ValueDim> value_quad;

		// 5  Value MLP (layer 1,2,3)
		FCWeight<ValueDim, FeatureDim + ValueDim * 4> value_l1;
		FCWeight<ValueDim, ValueDim> value_l2;
		FCWeight<4, ValueDim> value_l3;

		// 6  Policy output linear
		float policy_output_weight[16];
		float policy_output_bias;
		char __padding_to_64bytes_1[44];
	} buckets[NumHeadBucket];
};

// Make sure we have proper alignment for SIMD operations
static_assert(offsetof(Weight, feature_dwconv_weight) % 64 == 0);
static_assert(offsetof(Weight, buckets) % 64 == 0);
static_assert(offsetof(Weight::HeadBucket, value_corner) % 64 == 0);
static_assert(offsetof(Weight::HeadBucket, value_l1) % 64 == 0);
static_assert(offsetof(Weight::HeadBucket, policy_output_weight) % 16 == 0);
static_assert(sizeof(Weight::HeadBucket) % 64 == 0);

enum class ArchKind : uint8_t {
	Mix9sVQ,
	Mix10,
	Mix10Star,
};

constexpr uint32_t Mix10ArchHashBase = 0xb53b0258u;
constexpr uint32_t Mix10DimBits = ((ValueDim / 8) << 16) | ((FeatDWConvDim / 8) << 8) | (FeatureDim / 8);
constexpr uint32_t Mix10B1ArchHash = Mix10ArchHashBase ^ Mix10DimBits;
constexpr uint32_t Mix10B1GArchHash = Mix10B1ArchHash ^ 0x80000000u;
constexpr uint32_t Mix10B8ArchHash = Mix10B1ArchHash ^ 0x07000000u;
constexpr uint32_t Mix10B8GArchHash = Mix10B1ArchHash ^ 0x87000000u;

static_assert(Mix10B1ArchHash == 0xb5330650u);
static_assert(Mix10B1GArchHash == 0x35330650u);
static_assert(Mix10B8ArchHash == 0xb2330650u);
static_assert(Mix10B8GArchHash == 0x32330650u);

constexpr uint32_t Mix10StarArchHashBase = 0xb63b0258u;
constexpr uint32_t Mix10StarB1ArchHash = Mix10StarArchHashBase ^ Mix10DimBits;
static_assert(Mix10StarB1ArchHash == 0xb6330650u);

constexpr int Mix10PolicySInDim = 16;
constexpr int Mix10PolicySOutDim = 16;
constexpr int Mix10PolicyLInDim = 32;
constexpr int Mix10PolicyLMidDim = 16;
constexpr int Mix10PolicyLOutDim = 16;
constexpr int Mix10MaxHeadBuckets = 8;

inline int mix10BucketIndex(int numBuckets, int ply) noexcept {
	if (numBuckets <= 1)
		return 0;
	static constexpr int Cutoffs[7] = {15, 25, 35, 47, 61, 81, 111};
	int b = 0;
	while (b < 7 && ply >= Cutoffs[b])
		++b;
	return b;
}

struct alignas(64) Mix10Weight {
	// 1  mapping layer (10-bit signed packed on disk, unpacked int16 in RAM)
	int16_t mapping[2][ShapeNum][FeatureDim];

	// 2  Depthwise conv
	int16_t feature_dwconv_weight[9][FeatDWConvDim];
	int16_t feature_dwconv_bias[FeatDWConvDim];

	struct HeadBucket {
		// 3  Small Policy dynamic pointwise conv
		FCWeight<ValueDim, ValueDim> policy_small_pwconv_weight_1;
		FCWeight<Mix10PolicySOutDim*(Mix10PolicySInDim + 1), ValueDim> policy_small_pwconv_weight_2;

		// 4  Large Policy dynamic pointwise conv
		FCWeight<ValueDim, ValueDim> policy_large_pwconv_weight_0;
		FCWeight<Mix10PolicyLMidDim*(Mix10PolicyLInDim + 1), ValueDim> policy_large_pwconv_weight_1;
		FCWeight<Mix10PolicyLOutDim*(Mix10PolicyLMidDim + 1), ValueDim> policy_large_pwconv_weight_2;

		// 5  Small Value Head MLP (layer 1,2,3)
		FCWeight<ValueDim, FeatureDim> value_small_l1;
		FCWeight<ValueDim, ValueDim> value_small_l2;
		FCWeight<4, ValueDim> value_small_l3;

		// 6  Large Value Gate & Group MLP
		char __padding_to_64bytes_0[48];
		FCWeight<FeatureDim * 2, ValueDim> value_gate;
		FCWeight<ValueDim, FeatureDim> value_corner;
		FCWeight<ValueDim, FeatureDim> value_edge;
		FCWeight<ValueDim, FeatureDim> value_center;
		FCWeight<ValueDim, ValueDim> value_quad;

		// 7  Large Value Head MLP (layer 1,2,3)
		FCWeight<ValueDim, ValueDim * 5> value_l1;
		FCWeight<ValueDim, ValueDim> value_l2;
		FCWeight<4, ValueDim> value_l3;

		// 8  Policy output linear
		char __padding_to_64bytes_1[48];
		float policy_small_output_weight[Mix10PolicySOutDim];
		float policy_large_output_weight[Mix10PolicyLOutDim];
		float policy_small_output_bias;
		float policy_large_output_bias;

		char __padding_to_64bytes_2[56];
	} buckets[Mix10MaxHeadBuckets];

	int numBuckets = 1;
	bool hasPolicyGauge = false;
};

static_assert(offsetof(Mix10Weight, feature_dwconv_weight) % 64 == 0);
static_assert(offsetof(Mix10Weight, buckets) % 64 == 0);
static_assert(offsetof(Mix10Weight::HeadBucket, value_gate) % 64 == 0);
static_assert(offsetof(Mix10Weight::HeadBucket, policy_small_output_weight) % 64 == 0);
static_assert(offsetof(Mix10Weight::HeadBucket, policy_large_output_weight) % 64 == 0);
static_assert(sizeof(Mix10Weight::HeadBucket) == 142336);
static_assert(sizeof(Mix10Weight::HeadBucket) % 64 == 0);

struct alignas(64) Mix10StarWeight {
	// 1  mapping layer (10-bit signed packed on disk, unpacked int16 in RAM)
	int16_t mapping[2][ShapeNum][FeatureDim];

	// 2  Depthwise conv
	int16_t feature_dwconv_weight[9][FeatDWConvDim];
	int16_t feature_dwconv_bias[FeatDWConvDim];

	struct HeadBucket {
		// 3  Large Policy dynamic pointwise conv (exact Mix10)
		FCWeight<ValueDim, ValueDim> policy_pwconv_weight_0;
		FCWeight<Mix10PolicyLMidDim*(Mix10PolicyLInDim + 1), ValueDim> policy_pwconv_weight_1;
		FCWeight<Mix10PolicyLOutDim*(Mix10PolicyLMidDim + 1), ValueDim> policy_pwconv_weight_2;

		// 4  Value Group MLP (exact Mix9s 4 x StarBlock)
		StarBlockWeight<ValueDim, FeatureDim> value_corner;
		StarBlockWeight<ValueDim, FeatureDim> value_edge;
		StarBlockWeight<ValueDim, FeatureDim> value_center;
		StarBlockWeight<ValueDim, ValueDim> value_quad;

		// 5  Value Head MLP (exact Mix9s l1/l2/l3; l2 output = shared largeFeature[64])
		FCWeight<ValueDim, FeatureDim + ValueDim * 4> value_l1;
		FCWeight<ValueDim, ValueDim> value_l2;
		FCWeight<4, ValueDim> value_l3;

		// 6  Policy output linear (exact Mix10)
		char __padding_to_64bytes_0[48];
		float policy_output_weight[Mix10PolicyLOutDim];
		float policy_output_bias;
		char __padding_to_64bytes_1[60];
	} buckets[1];
};

static_assert(offsetof(Mix10StarWeight, feature_dwconv_weight) % 64 == 0);
static_assert(offsetof(Mix10StarWeight, buckets) % 64 == 0);
static_assert(offsetof(Mix10StarWeight::HeadBucket, policy_pwconv_weight_0) == 0);
static_assert(offsetof(Mix10StarWeight::HeadBucket, policy_pwconv_weight_1) == 4352);
static_assert(offsetof(Mix10StarWeight::HeadBucket, policy_pwconv_weight_2) == 40256);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_corner) == 58752);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_edge) == 80512);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_center) == 102272);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_quad) == 124032);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_l1) == 145792);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_l2) == 166528);
static_assert(offsetof(Mix10StarWeight::HeadBucket, value_l3) == 170880);
static_assert(offsetof(Mix10StarWeight::HeadBucket, policy_output_weight) == 171200);
static_assert(offsetof(Mix10StarWeight::HeadBucket, policy_output_bias) == 171264);
static_assert(sizeof(Mix10StarWeight::HeadBucket) == 171328);
static_assert(sizeof(Mix10StarWeight::HeadBucket) % 64 == 0);

// Non-owning view over the shared Mix10/Mix10Star mapping + DWConv trunk.
struct Mix10TrunkView {
	const int16_t (*mapping)[ShapeNum][FeatureDim];
	const int16_t (*feature_dwconv_weight)[FeatDWConvDim];
	const int16_t* feature_dwconv_bias;
};

inline Mix10TrunkView mix10TrunkView(const Mix10Weight& w) noexcept {
	return {w.mapping, w.feature_dwconv_weight, w.feature_dwconv_bias};
}

inline Mix10TrunkView mix10TrunkView(const Mix10StarWeight& w) noexcept {
	return {w.mapping, w.feature_dwconv_weight, w.feature_dwconv_bias};
}

// Non-owning view over the shared Mix10/Mix10Star 2-layer dynamic policy head.
struct Mix10PolicyHeadView {
	const FCWeight<ValueDim, ValueDim>& pw0;
	const FCWeight<Mix10PolicyLMidDim*(Mix10PolicyLInDim + 1), ValueDim>& pw1;
	const FCWeight<Mix10PolicyLOutDim*(Mix10PolicyLMidDim + 1), ValueDim>& pw2;
	const float* outputWeight;
	float outputBias;
};

inline Mix10PolicyHeadView mix10PolicyHeadView(const Mix10Weight::HeadBucket& b) noexcept {
	return {b.policy_large_pwconv_weight_0, b.policy_large_pwconv_weight_1, b.policy_large_pwconv_weight_2,
			b.policy_large_output_weight, b.policy_large_output_bias};
}

inline Mix10PolicyHeadView mix10PolicyHeadView(const Mix10StarWeight::HeadBucket& b) noexcept {
	return {b.policy_pwconv_weight_0, b.policy_pwconv_weight_1, b.policy_pwconv_weight_2, b.policy_output_weight,
			b.policy_output_bias};
}

struct NetworkHeader {
	uint32_t archHash = 0;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;
	ArchKind arch = ArchKind::Mix9sVQ;
	int numHeadBuckets = 1;
	bool hasPolicyGauge = false;
};

struct LoadedNetwork {
	ArchKind arch = ArchKind::Mix9sVQ;
	std::shared_ptr<const Weight> weight;
	std::shared_ptr<const Mix10Weight> mix10Weight;
	std::shared_ptr<const Mix10StarWeight> mix10StarWeight;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;
};

NetworkHeader inspectNetworkHeader(const char* path);
LoadedNetwork loadNetwork(const char* path, uint32_t requiredRuleMask = 0, bool useHugePages = true);

} // namespace Momoku::NNUE
