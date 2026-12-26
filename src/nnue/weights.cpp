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
#include "model.h"
#include "network.h"
#include "weight_stream.h"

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
#include <variant>
#include <vector>

namespace Momoku::NNUE {
namespace {

constexpr uint32_t Mix9sVQComputedHash =
	ArchHashBase ^ ((FeatDWConvDim / 8) << 20) ^ ((ValueDim / 8) << 14) ^ ((PolicyDim / 8) << 8) ^ (FeatureDim / 8);
static_assert(Mix9sVQComputedHash == Mix9sVQArchHash);

using Header = std::array<uint32_t, 5>;
constexpr size_t MaxDescription = 1 << 20;

constexpr size_t mix9sVQPayloadBytes() {
	return sizeof(Weight::codebook) / sizeof(int16_t) * 10 / 8 + sizeof(Weight::mapping_index) +
		   sizeof(Weight::feature_dwconv_weight) + sizeof(Weight::feature_dwconv_bias) + sizeof(Weight::buckets);
}

template <int F> constexpr size_t mix10PayloadBytes(size_t codebookSize) {
	const size_t rows = codebookSize > 0 ? codebookSize : static_cast<size_t>(ShapeNum);
	const size_t packedMapBytes = 2 * rows * static_cast<size_t>(F) * 10 / 8;
	const size_t indexBytes = codebookSize > 0 ? (2 * static_cast<size_t>(ShapeNum) * sizeof(uint16_t)) : 0;
	return packedMapBytes + indexBytes + sizeof(mix10::Weight<F>::feature_dwconv_weight) +
		   sizeof(mix10::Weight<F>::feature_dwconv_bias) + sizeof(mix10::Weight<F>::buckets);
}

constexpr size_t MaxPayloadBytes = mix10PayloadBytes<96>(0);
static_assert(MaxPayloadBytes >= mix9sVQPayloadBytes());
static_assert(MaxPayloadBytes >= mix10PayloadBytes<96>(65536));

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

void validateRuleCompatibility(uint32_t weightRuleMask, uint32_t requiredRuleMask, const char* archName) {
	if (requiredRuleMask != 0 && (weightRuleMask & requiredRuleMask) == 0) {
		throw std::runtime_error(std::string(archName) + " weights do not support rule '" +
								 formatRuleBits(requiredRuleMask) +
								 "' (weight supports: " + formatRuleBits(weightRuleMask) + ")");
	}
}

const ArchSpec& validateHeaderFields(const Header& header, uint32_t requiredRuleMask) {
	const auto [magic, arch, rules, sizes, description] = header;
	if (magic != WeightMagic)
		throw std::runtime_error("Expected Rapfi NNUE weights with valid magic header");
	const ArchSpec* spec = findArchByHash(arch);
	if (!spec)
		throw std::runtime_error("Unsupported NNUE weight architecture");
	if (!(sizes & BoardSize15Bit))
		throw std::runtime_error(std::string("Expected 15x15 ") + spec->name + " weights");
	if (rules == 0)
		throw std::runtime_error(std::string(spec->name) + " weights declare no supported rules");
	validateRuleCompatibility(rules, requiredRuleMask, spec->name);
	if (description > MaxDescription)
		throw std::runtime_error(std::string("Invalid ") + spec->name + " payload size");
	return *spec;
}

template <int Dim> void unpack10BitRows(WeightFrameReader& reader, std::array<int16_t, Dim>* dst, size_t rowCount) {
	static_assert(Dim % 4 == 0);
	constexpr size_t BytesPerRow = static_cast<size_t>(Dim) / 4 * 5;
	constexpr size_t MaxBatchRows = 256;
	std::vector<unsigned char> packedBatch(MaxBatchRows * BytesPerRow);

	size_t rowBase = 0;
	while (rowBase < rowCount) {
		const size_t batchRows = std::min(MaxBatchRows, rowCount - rowBase);
		reader.readExact(packedBatch.data(), batchRows * BytesPerRow);
		const unsigned char* p = packedBatch.data();
		for (size_t r = 0; r < batchRows; ++r) {
			auto& row = dst[rowBase + r];
			for (int i = 0; i < Dim; i += 4, p += 5) {
				uint64_t bits = uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 | uint64_t(p[3]) << 24 |
								uint64_t(p[4]) << 32;
				for (int j = 0; j < 4; ++j, bits >>= 10)
					row[i + j] = static_cast<int16_t>(int((bits & 1023) ^ 512) - 512);
			}
		}
		rowBase += batchRows;
	}
}

std::shared_ptr<const Weight> readMix9sVQBody(WeightFrameReader& reader, bool useHugePages) {
	auto w = makeLargeSharedIf<Weight>(useHugePages);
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
						row[i + j] = static_cast<int16_t>(int((bits & 1023) ^ 512) - 512);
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
	backend::preprocessWeights(*w);
	return w;
}

template <int F>
std::shared_ptr<const mix10::Weight<F>> readMix10Body(WeightFrameReader& reader, const ArchSpec& spec,
													  bool useHugePages) {
	auto w = makeLargeSharedIf<mix10::Weight<F>>(useHugePages);
	w->archKind = spec.kind;
	w->isVQ = spec.codebookSize > 0;
	w->tableRows = w->isVQ ? static_cast<size_t>(spec.codebookSize) : static_cast<size_t>(ShapeNum);

	for (int m = 0; m < 2; ++m) {
		w->mappingTable[m] = makeLargeAlignedArray<std::array<int16_t, F>>(w->tableRows, useHugePages);
		unpack10BitRows<F>(reader, w->mappingTable[m].get(), w->tableRows);
	}
	if (w->isVQ) {
		for (int m = 0; m < 2; ++m) {
			w->mappingIndex[m] = std::make_unique<uint16_t[]>(ShapeNum);
			reader.readExact(w->mappingIndex[m].get(), static_cast<size_t>(ShapeNum) * sizeof(uint16_t));
			for (int s = 0; s < ShapeNum; ++s) {
				if (w->mappingIndex[m][s] >= w->tableRows) {
					throw std::runtime_error(std::string(spec.name) + " mapping_index entry exceeds codebook size");
				}
			}
		}
	}
	auto read = [&](auto& field) { reader.readExact(&field, sizeof(field)); };
	read(w->feature_dwconv_weight);
	read(w->feature_dwconv_bias);
	read(w->buckets);
	reader.finish();
	backend::preprocessMix10Weights<F>(*w);
	return w;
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

LoadedModel readModelFromStream(std::istream& file, uint32_t requiredRuleMask, bool useHugePages) {
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + MaxPayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	const ArchSpec& spec = validateHeaderFields(header, requiredRuleMask);
	const auto [magic, arch, rules, sizes, description] = header;
	(void)magic;
	reader.skip(description);

	WeightVariant weight;
	if (spec.kind == ArchKind::Mix9sVQ) {
		weight = readMix9sVQBody(reader, useHugePages);
	} else if (spec.featureDim == 64) {
		weight = readMix10Body<64>(reader, spec, useHugePages);
	} else if (spec.featureDim == 96) {
		weight = readMix10Body<96>(reader, spec, useHugePages);
	} else {
		throw std::runtime_error("Unsupported NNUE feature dimension");
	}
	return {std::move(weight), spec.kind, arch, rules, sizes};
}

using WeakWeightVariant = std::variant<std::weak_ptr<const Weight>, std::weak_ptr<const mix10::Weight<64>>,
									   std::weak_ptr<const mix10::Weight<96>>>;

struct CachedModel {
	WeakWeightVariant weight;
	ArchKind archKind = ArchKind::Mix9sVQ;
	uint32_t archHash = 0;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;

	bool expired() const noexcept {
		return std::visit([](const auto& wp) { return wp.expired(); }, weight);
	}

	bool lockInto(WeightVariant& out) const {
		return std::visit(
			[&](const auto& wp) -> bool {
				if (auto sp = wp.lock()) {
					out = std::move(sp);
					return true;
				}
				return false;
			},
			weight);
	}
};

WeakWeightVariant toWeak(const WeightVariant& w) {
	return std::visit([](const auto& sp) -> WeakWeightVariant { return WeakWeightVariant(sp); }, w);
}

} // namespace

NetworkHeader inspectNetworkHeader(const char* path) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + MaxPayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	const ArchSpec& spec = validateHeaderFields(header, 0);
	return {header[1], spec.kind, header[2], header[3]};
}

LoadedModel loadModel(const char* path, uint32_t requiredRuleMask, bool useHugePages) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	const FileFingerprint fp = fingerprintStream(file);

	static std::mutex mutex;
	static std::map<std::pair<bool, FileFingerprint>, CachedModel> cache;
	std::lock_guard lock(mutex);
	std::erase_if(cache, [](const auto& entry) { return entry.second.expired(); });
	const auto key = std::make_pair(useHugePages, fp);
	if (auto it = cache.find(key); it != cache.end()) {
		WeightVariant existing;
		if (it->second.lockInto(existing)) {
			validateRuleCompatibility(it->second.ruleMask, requiredRuleMask, archKindName(it->second.archKind));
			return {std::move(existing), it->second.archKind, it->second.archHash, it->second.ruleMask,
					it->second.boardSizeMask};
		}
	}
	file.clear();
	file.seekg(0, std::ios::beg);
	if (!file)
		throw std::runtime_error(std::string("Cannot rewind NNUE weights: ") + path);
	auto loaded = readModelFromStream(file, requiredRuleMask, useHugePages);
	cache[key] = {toWeak(loaded.weight), loaded.archKind, loaded.archHash, loaded.ruleMask, loaded.boardSizeMask};
	return loaded;
}

WeightVariant cloneWeightForHugePages(const WeightVariant& weight, bool useHugePages) {
	return std::visit(
		[&](const auto& sp) -> WeightVariant {
			using PtrT = std::decay_t<decltype(sp)>;
			if (!sp)
				return PtrT{};
			if constexpr (std::is_same_v<PtrT, std::shared_ptr<const Weight>>) {
				return std::shared_ptr<const Weight>(makeLargeSharedIf<Weight>(useHugePages, *sp));
			} else {
				return std::shared_ptr<const typename PtrT::element_type>(sp->clone(useHugePages));
			}
		},
		weight);
}

LoadedNetwork loadNetwork(const char* path, uint32_t requiredRuleMask, bool useHugePages) {
	auto model = loadModel(path, requiredRuleMask, useHugePages);
	if (!std::holds_alternative<std::shared_ptr<const Weight>>(model.weight))
		throw std::runtime_error(std::string("Expected Mix9sVQ weights, got ") + archKindName(model.archKind));
	return {std::get<std::shared_ptr<const Weight>>(std::move(model.weight)), model.ruleMask, model.boardSizeMask};
}

} // namespace Momoku::NNUE
