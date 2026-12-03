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
#include <lz4frame.h>

#include <array>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace Momoku::NNUE {
namespace {
template <int OutSize, int InSize> void preprocess(StarBlockWeight<OutSize, InSize>& b) {
	simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up1.weight);
	simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up2.weight);
	simd::preprocessLinear<OutSize, OutSize>(b.value_corner_down.weight);
}

void preprocess(Weight& w) {
	for (int bucketIdx = 0; bucketIdx < NumHeadBucket; bucketIdx++) {
		auto& b = w.buckets[bucketIdx];
		simd::preprocessLinear<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
		simd::preprocessDynamicWeightLinear<PolicyPWConvDim, PolicyDim, int16_t, PolicyDim * 2, 0>(
			b.policy_pwconv_layer_l2.weight, b.policy_pwconv_layer_l2.bias);
		simd::preprocessLinear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
			b.policy_pwconv_layer_l2.weight);
		preprocess(b.value_corner);
		preprocess(b.value_edge);
		preprocess(b.value_center);
		preprocess(b.value_quad);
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

std::vector<char> decodeFrame(const char* path) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	LZ4F_dctx* raw = nullptr;
	if (LZ4F_isError(LZ4F_createDecompressionContext(&raw, LZ4F_VERSION)))
		throw std::runtime_error("Cannot initialize LZ4");
	std::unique_ptr<LZ4F_dctx, decltype(&LZ4F_freeDecompressionContext)> context(raw, LZ4F_freeDecompressionContext);

	std::vector<char> data(sizeof(Header) + MaxDescription + PayloadBytes);
	std::array<char, 65536> chunk;
	size_t written = 0;
	while (file.read(chunk.data(), chunk.size()) || file.gcount()) {
		size_t available = static_cast<size_t>(file.gcount());
		size_t offset = 0;
		while (offset < available) {
			size_t consumed = available - offset;
			size_t produced = data.size() - written;
			auto rc = LZ4F_decompress(raw, data.data() + written, &produced, chunk.data() + offset, &consumed, nullptr);
			if (LZ4F_isError(rc))
				throw std::runtime_error(LZ4F_getErrorName(rc));
			written += produced;
			offset += consumed;
			if (rc == 0) {
				if (offset != available || file.peek() != std::char_traits<char>::eof())
					throw std::runtime_error("Trailing data after NNUE weight frame");
				data.resize(written);
				return data;
			}
			if (!produced && !consumed)
				throw std::runtime_error("Oversized NNUE weight frame");
		}
	}
	throw std::runtime_error("Truncated NNUE weight frame");
}

std::shared_ptr<const Weight> readNetwork(const char* path) {
	auto data = decodeFrame(path);
	Header header;
	if (data.size() < sizeof(header))
		throw std::runtime_error("Missing NNUE weight header");
	std::memcpy(header.data(), data.data(), sizeof(header));
	const auto [magic, arch, rules, sizes, description] = header;
	if (magic != 0xacd8cc6a || arch != ArchHash || !(rules & 1) || !(sizes & (1 << 14)))
		throw std::runtime_error("Expected 15x15 freestyle Mix9SVQ weights");
	if (description > MaxDescription || data.size() != sizeof(header) + description + PayloadBytes)
		throw std::runtime_error("Invalid Mix9SVQ payload size");

	// Keep the large allocation separate so weak cache entries cannot retain it.
	auto w = std::shared_ptr<Weight>(new Weight);
	auto p = reinterpret_cast<const unsigned char*>(data.data() + sizeof(header) + description);
	// Four signed 10-bit codes occupy five little-endian bytes.
	for (auto& book : w->codebook)
		for (auto& row : book)
			for (int i = 0; i < FeatureDim; i += 4, p += 5) {
				uint64_t bits = uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 | uint64_t(p[3]) << 24 |
								uint64_t(p[4]) << 32;
				for (int j = 0; j < 4; ++j, bits >>= 10)
					row[i + j] = int((bits & 1023) ^ 512) - 512;
			}
	auto read = [&](auto& field) {
		std::memcpy(&field, p, sizeof(field));
		p += sizeof(field);
	};
	read(w->mapping_index);
	read(w->feature_dwconv_weight);
	read(w->feature_dwconv_bias);
	read(w->buckets);
	preprocess(*w);
	return w;
}
} // namespace

std::shared_ptr<const Weight> loadNetwork(const char* path) {
	static std::mutex mutex;
	static std::map<std::string, std::weak_ptr<const Weight>> cache;
	std::lock_guard lock(mutex);
	std::erase_if(cache, [](const auto& entry) { return entry.second.expired(); });
	if (auto existing = cache[path].lock())
		return existing;
	auto weight = readNetwork(path);
	cache[path] = weight;
	return weight;
}
} // namespace Momoku::NNUE
