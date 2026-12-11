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

#include "layers/linear.h"
#include "network.h"
#include "weight_stream.h"

#include <array>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace Momoku::NNUE {
namespace {
template <int OutSize, int InSize> void preprocess(StarBlockWeight<OutSize, InSize>& b) {
	simd::preprocessCreluInputCols<OutSize * 2, InSize>(b.value_corner_up1.weight);
	simd::preprocessCreluInputCols<OutSize * 2, InSize>(b.value_corner_up2.weight);
	simd::preprocessDot2InputCols<OutSize, OutSize>(b.value_corner_down.weight);
	simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up1.weight);
	simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up2.weight);
	simd::preprocessLinearSigned<OutSize, OutSize>(b.value_corner_down.weight, b.value_corner_down.bias);
}

void preprocess(Weight& w) {
	for (int bucketIdx = 0; bucketIdx < NumHeadBucket; bucketIdx++) {
		auto& b = w.buckets[bucketIdx];
		simd::preprocessCreluInputCols<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
		simd::preprocessLinear<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
		simd::preprocessCreluInputCols<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
			b.policy_pwconv_layer_l2.weight);
		simd::preprocessDynamicWeightLinear<PolicyPWConvDim, PolicyDim, int16_t, PolicyDim * 2, 0>(
			b.policy_pwconv_layer_l2.weight, b.policy_pwconv_layer_l2.bias);
		simd::preprocessDynamicPack32<PolicyPWConvDim * PolicyDim, PolicyDim * 2>(
			b.policy_pwconv_layer_l2.weight, b.policy_pwconv_layer_l2.bias);
		simd::preprocessLinear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
			b.policy_pwconv_layer_l2.weight);
		preprocess(b.value_corner);
		preprocess(b.value_edge);
		preprocess(b.value_center);
		preprocess(b.value_quad);
		simd::preprocessCreluInputCols<ValueDim, FeatureDim + ValueDim * 4>(b.value_l1.weight);
		simd::preprocessCreluInputCols<ValueDim, ValueDim>(b.value_l2.weight);
		simd::preprocessCreluInputCols<4, ValueDim>(b.value_l3.weight);
		simd::preprocessLinear<ValueDim, FeatureDim + ValueDim * 4>(b.value_l1.weight);
		simd::preprocessLinear<ValueDim, ValueDim>(b.value_l2.weight);
		simd::preprocessLinear<4, ValueDim>(b.value_l3.weight);
	}
}

constexpr uint32_t ArchHash =
	ArchHashBase ^ ((FeatDWConvDim / 8) << 20) ^ ((ValueDim / 8) << 14) ^ ((PolicyDim / 8) << 8) ^ (FeatureDim / 8);
constexpr size_t PackedBytes = sizeof(Weight::codebook) / sizeof(int16_t) * 10 / 8;
constexpr size_t PayloadBytes = PackedBytes + sizeof(Weight::mapping_index) + sizeof(Weight::feature_dwconv_weight) +
								sizeof(Weight::feature_dwconv_bias) + sizeof(Weight::buckets);
using Header = std::array<uint32_t, 5>;
constexpr size_t MaxDescription = 1 << 20;

std::shared_ptr<const Weight> readNetwork(const char* path, bool useHugePages) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + PayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	const auto [magic, arch, rules, sizes, description] = header;
	if (magic != 0xacd8cc6a || arch != ArchHash || !(rules & 1) || !(sizes & (1 << 14)))
		throw std::runtime_error("Expected 15x15 freestyle Mix9SVQ weights");
	if (description > MaxDescription)
		throw std::runtime_error("Invalid Mix9SVQ payload size");
	reader.skip(description);

	// Keep the large allocation separate so weak cache entries cannot retain it.
	auto w = makeLargeSharedIf<Weight>(useHugePages);
	// Four signed 10-bit codes occupy five little-endian bytes.
	static_assert(FeatureDim % 4 == 0);
	constexpr size_t RowsPerBatch = 256;
	constexpr size_t BookRows = std::extent_v<decltype(Weight::codebook), 1>;
	static_assert(BookRows % RowsPerBatch == 0);
	std::array<unsigned char, RowsPerBatch * FeatureDim / 4 * 5> packedBatch;
	for (auto& book : w->codebook) {
		for (size_t rowBase = 0; rowBase < BookRows; rowBase += RowsPerBatch) {
			reader.readExact(packedBatch.data(), packedBatch.size());
			const unsigned char* p = packedBatch.data();
			for (size_t r = 0; r < RowsPerBatch; ++r) {
				auto& row = book[rowBase + r];
				for (int i = 0; i < FeatureDim; i += 4, p += 5) {
					uint64_t bits = uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 | uint64_t(p[3]) << 24 |
									uint64_t(p[4]) << 32;
					for (int j = 0; j < 4; ++j, bits >>= 10)
						row[i + j] = int((bits & 1023) ^ 512) - 512;
				}
			}
		}
	}
	auto read = [&](auto& field) { reader.readExact(&field, sizeof(field)); };
	read(w->mapping_index);
	read(w->feature_dwconv_weight);
	read(w->feature_dwconv_bias);
	read(w->buckets);
	reader.finish();
	preprocess(*w);
	return w;
}
} // namespace

std::shared_ptr<const Weight> loadNetwork(const char* path, bool useHugePages) {
	static std::mutex mutex;
	static std::map<std::pair<std::string, bool>, std::weak_ptr<const Weight>> cache;
	std::lock_guard lock(mutex);
	std::erase_if(cache, [](const auto& entry) { return entry.second.expired(); });
	const auto key = std::make_pair(std::string(path), useHugePages);
	if (auto existing = cache[key].lock())
		return existing;
	auto weight = readNetwork(path, useHugePages);
	cache[key] = weight;
	return weight;
}
} // namespace Momoku::NNUE
