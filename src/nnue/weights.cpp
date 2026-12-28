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

#include "backend.h"
#include "network.h"
#include "weight_stream.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace Momoku::NNUE {
namespace {
constexpr uint32_t Mix9ArchHash =
	ArchHashBase ^ ((FeatDWConvDim / 8) << 20) ^ ((ValueDim / 8) << 14) ^ ((PolicyDim / 8) << 8) ^ (FeatureDim / 8);
constexpr uint32_t WeightMagic = 0xacd8cc6a;
constexpr uint32_t BoardSize15Bit = 1u << 14;
constexpr size_t Mix9PackedBytes = sizeof(Weight::codebook) / sizeof(int16_t) * 10 / 8;
constexpr size_t Mix9PayloadBytes = Mix9PackedBytes + sizeof(Weight::mapping_index) +
									sizeof(Weight::feature_dwconv_weight) + sizeof(Weight::feature_dwconv_bias) +
									sizeof(Weight::buckets);
constexpr size_t Mix10PackedBytes = sizeof(Mix10Weight::mapping) / sizeof(int16_t) * 10 / 8;
static_assert(Mix10PackedBytes == 70800480u);
constexpr size_t Mix10MaxPayloadBytes = Mix10PackedBytes + sizeof(Mix10Weight::feature_dwconv_weight) +
										sizeof(Mix10Weight::feature_dwconv_bias) +
										Mix10MaxHeadBuckets * sizeof(Mix10Weight::HeadBucket);
constexpr size_t Mix10StarPayloadBytes = Mix10PackedBytes + sizeof(Mix10StarWeight::feature_dwconv_weight) +
										 sizeof(Mix10StarWeight::feature_dwconv_bias) +
										 sizeof(Mix10StarWeight::buckets);
static_assert(Mix10StarPayloadBytes == 70972448u);
constexpr size_t MaxPayloadBytes = std::max({Mix10MaxPayloadBytes, Mix10StarPayloadBytes, Mix9PayloadBytes});
using Header = std::array<uint32_t, 5>;
constexpr size_t MaxDescription = 1 << 20;

struct ArchDescriptor {
	ArchKind arch = ArchKind::Mix9sVQ;
	int numHeadBuckets = 1;
	bool hasPolicyGauge = false;
	const char* label = "Mix9SVQ";
};

ArchDescriptor decodeArchHash(uint32_t arch) {
	if (arch == Mix9ArchHash)
		return {ArchKind::Mix9sVQ, 1, false, "Mix9SVQ"};
	if (arch == Mix10B1ArchHash)
		return {ArchKind::Mix10, 1, false, "Mix10"};
	if (arch == Mix10B1GArchHash)
		return {ArchKind::Mix10, 1, true, "Mix10"};
	if (arch == Mix10B8ArchHash)
		return {ArchKind::Mix10, 8, false, "Mix10"};
	if (arch == Mix10B8GArchHash)
		return {ArchKind::Mix10, 8, true, "Mix10"};
	if (arch == Mix10StarB1ArchHash)
		return {ArchKind::Mix10Star, 1, false, "Mix10Star"};
	throw std::runtime_error("Expected Mix9SVQ, Mix10, or Mix10Star weights with matching architecture");
}

std::string formatRuleBits(uint32_t mask) {
	std::string out;
	auto append = [&](const char* name) {
		if (!out.empty())
			out += ", ";
		out += name;
	};
	if (mask & 0x1u)
		append("freestyle");
	if (mask & 0x2u)
		append("standard");
	if (mask & 0x4u)
		append("renju");
	if (mask & ~0x7u)
		append("other");
	return out.empty() ? "none" : out;
}

void validateRuleCompatibility(ArchKind arch, uint32_t weightRuleMask, uint32_t requiredRuleMask) {
	if (requiredRuleMask != 0 && (weightRuleMask & requiredRuleMask) == 0) {
		const char* archLabel =
			arch == ArchKind::Mix10Star ? "Mix10Star" : (arch == ArchKind::Mix10 ? "Mix10" : "Mix9SVQ");
		throw std::runtime_error(std::string(archLabel) + " weights do not support rule '" +
								 formatRuleBits(requiredRuleMask) +
								 "' (weight supports: " + formatRuleBits(weightRuleMask) + ")");
	}
}

ArchDescriptor validateHeaderFields(const Header& header, uint32_t requiredRuleMask) {
	const auto [magic, arch, rules, sizes, description] = header;
	if (magic != WeightMagic)
		throw std::runtime_error("Expected Mix9SVQ, Mix10, or Mix10Star weights with matching architecture");
	const ArchDescriptor desc = decodeArchHash(arch);
	if (!(sizes & BoardSize15Bit))
		throw std::runtime_error(std::string("Expected 15x15 ") + desc.label + " weights");
	if (rules == 0)
		throw std::runtime_error(std::string(desc.label) + " weights declare no supported rules");
	validateRuleCompatibility(desc.arch, rules, requiredRuleMask);
	if (description > MaxDescription)
		throw std::runtime_error(std::string("Invalid ") + desc.label + " payload size");
	return desc;
}

void unpackSigned10BitRows(WeightFrameReader& reader, int16_t (*rows)[FeatureDim], size_t rowCount) {
	// Four signed 10-bit codes occupy five little-endian bytes (80 bytes per 64-feature row).
	static_assert(FeatureDim % 4 == 0);
	constexpr size_t BytesPerRow = FeatureDim / 4 * 5;
	constexpr size_t RowsPerBatch = 256;
	std::array<unsigned char, RowsPerBatch * BytesPerRow> packedBatch;
	for (size_t rowBase = 0; rowBase < rowCount; rowBase += RowsPerBatch) {
		const size_t batchRows = std::min(RowsPerBatch, rowCount - rowBase);
		reader.readExact(packedBatch.data(), batchRows * BytesPerRow);
		const unsigned char* p = packedBatch.data();
		for (size_t r = 0; r < batchRows; ++r) {
			auto& row = rows[rowBase + r];
			for (int i = 0; i < FeatureDim; i += 4, p += 5) {
				uint64_t bits = uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 | uint64_t(p[3]) << 24 |
								uint64_t(p[4]) << 32;
				for (int j = 0; j < 4; ++j, bits >>= 10)
					row[i + j] = static_cast<int16_t>(int((bits & 1023) ^ 512) - 512);
			}
		}
	}
}

struct FileFingerprint {
	uint64_t size = 0;
	uint64_t hashA = 0;
	uint64_t hashB = 0;

	friend bool operator<(const FileFingerprint& lhs, const FileFingerprint& rhs) noexcept {
		return std::tie(lhs.size, lhs.hashA, lhs.hashB) < std::tie(rhs.size, rhs.hashA, rhs.hashB);
	}
};

FileFingerprint fingerprintStream(std::istream& in) {
	constexpr uint64_t FnvOffset = 14695981039346656037ULL;
	constexpr uint64_t FnvPrime = 1099511628211ULL;
	uint64_t h1 = FnvOffset;
	uint64_t h2 = 0x9e3779b97f4a7c15ULL;
	uint64_t total = 0;
	std::array<unsigned char, 65536> buf;
	while (in) {
		in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
		const size_t n = static_cast<size_t>(in.gcount());
		if (n == 0)
			break;
		total += n;
		size_t i = 0;
		for (; i + 8 <= n; i += 8) {
			uint64_t word = 0;
			std::memcpy(&word, buf.data() + i, sizeof(word));
			h1 = (h1 ^ word) * FnvPrime;
			h2 ^= word + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
		}
		for (; i < n; ++i) {
			const uint64_t b = buf[i];
			h1 = (h1 ^ b) * FnvPrime;
			h2 = (h2 ^ (b * 0xbf58476d1ce4e5b9ULL)) * 0x94d049bb133111ebULL;
		}
	}
	if (in.bad())
		throw std::runtime_error("I/O error while reading NNUE weights");
	return {total, h1, h2};
}

LoadedNetwork readNetworkFromStream(std::istream& file, uint32_t requiredRuleMask, bool useHugePages) {
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + MaxPayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	const ArchDescriptor desc = validateHeaderFields(header, requiredRuleMask);
	const auto [magic, arch, rules, sizes, description] = header;
	(void)magic;
	(void)arch;
	reader.skip(description);

	if (desc.arch == ArchKind::Mix10Star) {
		auto w = makeLargeSharedIf<Mix10StarWeight>(useHugePages);
		for (auto& table : w->mapping)
			unpackSigned10BitRows(reader, table, ShapeNum);
		reader.readExact(&w->feature_dwconv_weight, sizeof(w->feature_dwconv_weight));
		reader.readExact(&w->feature_dwconv_bias, sizeof(w->feature_dwconv_bias));
		reader.readExact(w->buckets, sizeof(w->buckets));
		reader.finish();
		backend::mix10StarPreprocessWeights(*w);
		return {ArchKind::Mix10Star, nullptr, nullptr, std::move(w), rules, sizes};
	}

	if (desc.arch == ArchKind::Mix10) {
		auto w = makeLargeSharedIf<Mix10Weight>(useHugePages);
		for (auto& table : w->mapping)
			unpackSigned10BitRows(reader, table, ShapeNum);
		reader.readExact(&w->feature_dwconv_weight, sizeof(w->feature_dwconv_weight));
		reader.readExact(&w->feature_dwconv_bias, sizeof(w->feature_dwconv_bias));
		reader.readExact(w->buckets, static_cast<size_t>(desc.numHeadBuckets) * sizeof(Mix10Weight::HeadBucket));
		reader.finish();
		w->numBuckets = desc.numHeadBuckets;
		w->hasPolicyGauge = desc.hasPolicyGauge;
		backend::mix10PreprocessWeights(*w);
		return {ArchKind::Mix10, nullptr, std::move(w), nullptr, rules, sizes};
	}

	// Keep the large allocation separate so weak cache entries cannot retain it.
	auto w = makeLargeSharedIf<Weight>(useHugePages);
	constexpr size_t BookRows = std::extent_v<decltype(Weight::codebook), 1>;
	for (auto& book : w->codebook)
		unpackSigned10BitRows(reader, book, BookRows);
	auto read = [&](auto& field) { reader.readExact(&field, sizeof(field)); };
	read(w->mapping_index);
	read(w->feature_dwconv_weight);
	read(w->feature_dwconv_bias);
	read(w->buckets);
	reader.finish();
	backend::preprocessWeights(*w);
	return {ArchKind::Mix9sVQ, std::move(w), nullptr, nullptr, rules, sizes};
}

struct CachedNetwork {
	ArchKind arch = ArchKind::Mix9sVQ;
	std::weak_ptr<const Weight> weight;
	std::weak_ptr<const Mix10Weight> mix10Weight;
	std::weak_ptr<const Mix10StarWeight> mix10StarWeight;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;

	bool expired() const noexcept {
		if (arch == ArchKind::Mix10Star)
			return mix10StarWeight.expired();
		return arch == ArchKind::Mix10 ? mix10Weight.expired() : weight.expired();
	}
};
} // namespace

NetworkHeader inspectNetworkHeader(const char* path) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + MaxPayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	const ArchDescriptor desc = validateHeaderFields(header, 0);
	return {header[1], header[2], header[3], desc.arch, desc.numHeadBuckets, desc.hasPolicyGauge};
}

LoadedNetwork loadNetwork(const char* path, uint32_t requiredRuleMask, bool useHugePages) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	const FileFingerprint fp = fingerprintStream(file);

	static std::mutex mutex;
	static std::map<std::pair<bool, FileFingerprint>, CachedNetwork> cache;
	std::lock_guard lock(mutex);
	std::erase_if(cache, [](const auto& entry) { return entry.second.expired(); });
	const auto key = std::make_pair(useHugePages, fp);
	if (auto it = cache.find(key); it != cache.end()) {
		if (it->second.arch == ArchKind::Mix10Star) {
			if (auto existing = it->second.mix10StarWeight.lock()) {
				validateRuleCompatibility(ArchKind::Mix10Star, it->second.ruleMask, requiredRuleMask);
				return {ArchKind::Mix10Star,	 nullptr, nullptr, std::move(existing), it->second.ruleMask,
						it->second.boardSizeMask};
			}
		} else if (it->second.arch == ArchKind::Mix10) {
			if (auto existing = it->second.mix10Weight.lock()) {
				validateRuleCompatibility(ArchKind::Mix10, it->second.ruleMask, requiredRuleMask);
				return {ArchKind::Mix10,		 nullptr, std::move(existing), nullptr, it->second.ruleMask,
						it->second.boardSizeMask};
			}
		} else {
			if (auto existing = it->second.weight.lock()) {
				validateRuleCompatibility(ArchKind::Mix9sVQ, it->second.ruleMask, requiredRuleMask);
				return {ArchKind::Mix9sVQ, std::move(existing), nullptr,
						nullptr,		   it->second.ruleMask, it->second.boardSizeMask};
			}
		}
	}
	file.clear();
	file.seekg(0, std::ios::beg);
	if (!file)
		throw std::runtime_error(std::string("Cannot rewind NNUE weights: ") + path);
	auto loaded = readNetworkFromStream(file, requiredRuleMask, useHugePages);
	cache[key] = {loaded.arch,	   loaded.weight,		loaded.mix10Weight, loaded.mix10StarWeight,
				  loaded.ruleMask, loaded.boardSizeMask};
	return loaded;
}
} // namespace Momoku::NNUE
