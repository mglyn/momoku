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

#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace Momoku::NNUE {
namespace {
constexpr uint32_t ArchHash =
	ArchHashBase ^ ((FeatDWConvDim / 8) << 20) ^ ((ValueDim / 8) << 14) ^ ((PolicyDim / 8) << 8) ^ (FeatureDim / 8);
constexpr uint32_t WeightMagic = 0xacd8cc6a;
constexpr uint32_t BoardSize15Bit = 1u << 14;
constexpr size_t PackedBytes = sizeof(Weight::codebook) / sizeof(int16_t) * 10 / 8;
constexpr size_t PayloadBytes = PackedBytes + sizeof(Weight::mapping_index) + sizeof(Weight::feature_dwconv_weight) +
								sizeof(Weight::feature_dwconv_bias) + sizeof(Weight::buckets);
using Header = std::array<uint32_t, 5>;
constexpr size_t MaxDescription = 1 << 20;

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

void validateRuleCompatibility(uint32_t weightRuleMask, uint32_t requiredRuleMask) {
	if (requiredRuleMask != 0 && (weightRuleMask & requiredRuleMask) == 0) {
		throw std::runtime_error("Mix9SVQ weights do not support rule '" + formatRuleBits(requiredRuleMask) +
								 "' (weight supports: " + formatRuleBits(weightRuleMask) + ")");
	}
}

void validateHeaderFields(const Header& header, uint32_t requiredRuleMask) {
	const auto [magic, arch, rules, sizes, description] = header;
	if (magic != WeightMagic || arch != ArchHash)
		throw std::runtime_error("Expected Mix9SVQ weights with matching architecture");
	if (!(sizes & BoardSize15Bit))
		throw std::runtime_error("Expected 15x15 Mix9SVQ weights");
	if (rules == 0)
		throw std::runtime_error("Mix9SVQ weights declare no supported rules");
	validateRuleCompatibility(rules, requiredRuleMask);
	if (description > MaxDescription)
		throw std::runtime_error("Invalid Mix9SVQ payload size");
}

struct Sha256 {
	std::array<uint32_t, 8> h{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
							  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
	std::array<uint8_t, 64> block{};
	size_t blockLen = 0;
	uint64_t totalBytes = 0;

	static constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept {
		return (x >> n) | (x << (32u - n));
	}

	void compress(const uint8_t* p) noexcept {
		static constexpr std::array<uint32_t, 64> K{
			0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
			0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
			0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
			0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
			0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
			0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
			0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
			0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
		uint32_t w[64];
		for (int i = 0; i < 16; ++i) {
			w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) |
				   uint32_t(p[4 * i + 3]);
		}
		for (int i = 16; i < 64; ++i) {
			const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
			const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 64; ++i) {
			const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
			const uint32_t ch = (e & f) ^ ((~e) & g);
			const uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
			const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
			const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
			const uint32_t temp2 = S0 + maj;
			hh = g;
			g = f;
			f = e;
			e = d + temp1;
			d = c;
			c = b;
			b = a;
			a = temp1 + temp2;
		}
		h[0] += a;
		h[1] += b;
		h[2] += c;
		h[3] += d;
		h[4] += e;
		h[5] += f;
		h[6] += g;
		h[7] += hh;
	}

	void update(const uint8_t* data, size_t n) noexcept {
		totalBytes += n;
		size_t off = 0;
		if (blockLen > 0) {
			const size_t take = std::min(n, 64 - blockLen);
			std::memcpy(block.data() + blockLen, data, take);
			blockLen += take;
			off += take;
			if (blockLen == 64) {
				compress(block.data());
				blockLen = 0;
			}
		}
		while (off + 64 <= n) {
			compress(data + off);
			off += 64;
		}
		if (off < n) {
			blockLen = n - off;
			std::memcpy(block.data(), data + off, blockLen);
		}
	}

	std::string hexDigest() {
		const uint64_t totalBits = totalBytes * 8ULL;
		block[blockLen++] = 0x80u;
		if (blockLen > 56) {
			std::memset(block.data() + blockLen, 0, 64 - blockLen);
			compress(block.data());
			blockLen = 0;
		}
		std::memset(block.data() + blockLen, 0, 56 - blockLen);
		for (int i = 0; i < 8; ++i)
			block[56 + i] = static_cast<uint8_t>((totalBits >> (56 - 8 * i)) & 0xFFu);
		compress(block.data());
		static constexpr char Hex[] = "0123456789abcdef";
		std::string out(64, '0');
		for (int i = 0; i < 8; ++i) {
			for (int j = 0; j < 8; ++j)
				out[i * 8 + j] = Hex[(h[i] >> (28 - 4 * j)) & 0xFu];
		}
		return out;
	}
};

struct FileFingerprint {
	uint64_t size = 0;
	std::string sha256;

	friend bool operator<(const FileFingerprint& lhs, const FileFingerprint& rhs) noexcept {
		return std::tie(lhs.size, lhs.sha256) < std::tie(rhs.size, rhs.sha256);
	}
};

FileFingerprint fingerprintStream(std::istream& in) {
	Sha256 sha;
	uint64_t total = 0;
	std::array<unsigned char, 65536> buf;
	while (in) {
		in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
		const size_t n = static_cast<size_t>(in.gcount());
		if (n == 0)
			break;
		total += n;
		sha.update(buf.data(), n);
	}
	if (in.bad())
		throw std::runtime_error("I/O error while reading NNUE weights");
	return {total, sha.hexDigest()};
}

LoadedNetwork readNetworkFromStream(std::istream& file, uint32_t requiredRuleMask, bool useHugePages) {
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + PayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	validateHeaderFields(header, requiredRuleMask);
	const auto [magic, arch, rules, sizes, description] = header;
	(void)magic;
	(void)arch;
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
	backend::preprocessWeights(*w);
	return {std::move(w), rules, sizes};
}

struct CachedNetwork {
	std::weak_ptr<const Weight> weight;
	uint32_t ruleMask = 0;
	uint32_t boardSizeMask = 0;
};
} // namespace

NetworkHeader inspectNetworkHeader(const char* path) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	WeightFrameReader reader(file, sizeof(Header) + MaxDescription + PayloadBytes);
	Header header{};
	reader.readExact(header.data(), sizeof(header));
	validateHeaderFields(header, 0);
	return {header[1], header[2], header[3]};
}

LoadedNetwork loadNetwork(const char* path, uint32_t requiredRuleMask, bool useHugePages) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE weights: ") + path);
	const FileFingerprint fp = fingerprintStream(file);

	static std::mutex mutex;
	static std::map<std::pair<bool, FileFingerprint>, CachedNetwork> cache;
	std::lock_guard lock(mutex);
	std::erase_if(cache, [](const auto& entry) { return entry.second.weight.expired(); });
	const auto key = std::make_pair(useHugePages, fp);
	if (auto it = cache.find(key); it != cache.end()) {
		if (auto existing = it->second.weight.lock()) {
			validateRuleCompatibility(it->second.ruleMask, requiredRuleMask);
			return {std::move(existing), it->second.ruleMask, it->second.boardSizeMask, fp.sha256};
		}
	}
	file.clear();
	file.seekg(0, std::ios::beg);
	if (!file)
		throw std::runtime_error(std::string("Cannot rewind NNUE weights: ") + path);
	auto loaded = readNetworkFromStream(file, requiredRuleMask, useHugePages);
	loaded.sha256 = fp.sha256;
	cache[key] = {loaded.weight, loaded.ruleMask, loaded.boardSizeMask};
	return loaded;
}

namespace {

constexpr size_t MaxPolicyGaugeBytes = 65536;

struct GaugeJsonParser {
	const std::string& s;
	size_t pos = 0;

	void skipWs() {
		while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n'))
			++pos;
	}

	void expect(char c) {
		skipWs();
		if (pos >= s.size() || s[pos] != c)
			throw std::runtime_error(std::string("Malformed policy gauge JSON: expected '") + c + "'");
		++pos;
	}

	std::string parseString() {
		expect('"');
		std::string out;
		while (pos < s.size()) {
			const char c = s[pos++];
			if (c == '"')
				return out;
			if (static_cast<unsigned char>(c) < 0x20u)
				throw std::runtime_error("Malformed policy gauge JSON: unescaped control character in string");
			if (c == '\\') {
				if (pos >= s.size())
					throw std::runtime_error("Malformed policy gauge JSON: truncated string escape");
				const char esc = s[pos++];
				switch (esc) {
				case '"':
				case '\\':
				case '/':
					out.push_back(esc);
					break;
				case 'b':
					out.push_back('\b');
					break;
				case 'f':
					out.push_back('\f');
					break;
				case 'n':
					out.push_back('\n');
					break;
				case 'r':
					out.push_back('\r');
					break;
				case 't':
					out.push_back('\t');
					break;
				case 'u': {
					if (pos + 4 > s.size())
						throw std::runtime_error("Malformed policy gauge JSON: truncated \\u escape");
					uint32_t cp = 0;
					for (int i = 0; i < 4; ++i) {
						const char h = s[pos++];
						cp <<= 4;
						if (h >= '0' && h <= '9')
							cp |= uint32_t(h - '0');
						else if (h >= 'a' && h <= 'f')
							cp |= uint32_t(10 + h - 'a');
						else if (h >= 'A' && h <= 'F')
							cp |= uint32_t(10 + h - 'A');
						else
							throw std::runtime_error("Malformed policy gauge JSON: invalid \\u hex");
					}
					out.push_back(cp < 0x80u ? static_cast<char>(cp) : '?');
					break;
				}
				default:
					throw std::runtime_error("Malformed policy gauge JSON: invalid escape sequence");
				}
			} else {
				out.push_back(c);
			}
		}
		throw std::runtime_error("Malformed policy gauge JSON: unterminated string");
	}

	double parseNumber() {
		skipWs();
		if (pos >= s.size())
			throw std::runtime_error("Malformed policy gauge JSON: expected number");
		const size_t start = pos;
		if (s[pos] == '-')
			++pos;
		if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos])))
			throw std::runtime_error("Malformed policy gauge JSON: invalid number");
		if (s[pos] == '0') {
			++pos;
		} else {
			while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])))
				++pos;
		}
		if (pos < s.size() && s[pos] == '.') {
			++pos;
			if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos])))
				throw std::runtime_error("Malformed policy gauge JSON: invalid fractional number");
			while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])))
				++pos;
		}
		if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
			++pos;
			if (pos < s.size() && (s[pos] == '+' || s[pos] == '-'))
				++pos;
			if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos])))
				throw std::runtime_error("Malformed policy gauge JSON: invalid exponent");
			while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])))
				++pos;
		}
		const std::string token = s.substr(start, pos - start);
		char* endPtr = nullptr;
		const double val = std::strtod(token.c_str(), &endPtr);
		if (!endPtr || static_cast<size_t>(endPtr - token.c_str()) != token.size() || !std::isfinite(val))
			throw std::runtime_error("Malformed policy gauge JSON: non-finite number");
		return val;
	}

	void skipValue(int depth = 0) {
		if (depth > 16)
			throw std::runtime_error("Malformed policy gauge JSON: nesting depth exceeded");
		skipWs();
		if (pos >= s.size())
			throw std::runtime_error("Malformed policy gauge JSON: unexpected EOF");
		const char c = s[pos];
		if (c == '"') {
			(void)parseString();
		} else if (c == '{') {
			++pos;
			skipWs();
			if (pos < s.size() && s[pos] == '}') {
				++pos;
				return;
			}
			while (true) {
				(void)parseString();
				expect(':');
				skipValue(depth + 1);
				skipWs();
				if (pos < s.size() && s[pos] == ',') {
					++pos;
					continue;
				}
				expect('}');
				return;
			}
		} else if (c == '[') {
			++pos;
			skipWs();
			if (pos < s.size() && s[pos] == ']') {
				++pos;
				return;
			}
			while (true) {
				skipValue(depth + 1);
				skipWs();
				if (pos < s.size() && s[pos] == ',') {
					++pos;
					continue;
				}
				expect(']');
				return;
			}
		} else if (c == 't' && s.compare(pos, 4, "true") == 0) {
			pos += 4;
		} else if (c == 'f' && s.compare(pos, 5, "false") == 0) {
			pos += 5;
		} else if (c == 'n' && s.compare(pos, 4, "null") == 0) {
			pos += 4;
		} else {
			(void)parseNumber();
		}
	}

	std::vector<float> parseFloatArray() {
		expect('[');
		std::vector<float> out;
		skipWs();
		if (pos < s.size() && s[pos] == ']') {
			++pos;
			return out;
		}
		while (true) {
			const double v = parseNumber();
			const float f = static_cast<float>(v);
			if (!std::isfinite(f))
				throw std::runtime_error("Policy gauge weight overflows float32");
			out.push_back(f);
			skipWs();
			if (pos < s.size() && s[pos] == ',') {
				++pos;
				continue;
			}
			expect(']');
			return out;
		}
	}
};

std::string normalizeSha256Hex(const std::string& raw) {
	if (raw.size() != 64)
		throw std::runtime_error("Policy gauge base_weight_sha256 must be a 64-char hex digest");
	std::string out(64, '0');
	for (size_t i = 0; i < 64; ++i) {
		const unsigned char c = static_cast<unsigned char>(raw[i]);
		if (!std::isxdigit(c))
			throw std::runtime_error("Policy gauge base_weight_sha256 contains non-hex character");
		out[i] = static_cast<char>(std::tolower(c));
	}
	return out;
}

} // namespace

std::shared_ptr<const PolicyGaugeCalibration> loadPolicyGaugeCalibration(const char* path) {
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error(std::string("Cannot open NNUE policy gauge file: ") + path);
	std::string content;
	char buf[4096];
	while (file) {
		file.read(buf, sizeof(buf));
		const size_t n = static_cast<size_t>(file.gcount());
		if (n == 0)
			break;
		if (content.size() + n > MaxPolicyGaugeBytes)
			throw std::runtime_error("NNUE policy gauge file exceeds 64 KiB limit");
		content.append(buf, n);
	}
	if (file.bad())
		throw std::runtime_error(std::string("I/O error reading NNUE policy gauge file: ") + path);

	GaugeJsonParser parser{content};
	parser.expect('{');
	parser.skipWs();

	bool hasSchema = false, hasSha = false, hasSource = false, hasWeights = false, hasBias = false;
	bool hasInputDim = false, hasParamCount = false;
	int schemaVersion = 0;
	int inputDim = 0;
	int paramCount = 0;
	std::string baseSha;
	std::string featureSource;
	std::vector<float> weightsVec;
	float biasVal = 0.0f;

	if (parser.pos < content.size() && content[parser.pos] == '}') {
		++parser.pos;
	} else {
		while (true) {
			const std::string key = parser.parseString();
			parser.expect(':');
			if (key == "schema_version") {
				if (hasSchema)
					throw std::runtime_error("Duplicate schema_version in policy gauge JSON");
				const double v = parser.parseNumber();
				if (v < 0.0 || v > 1e6 || v != std::floor(v))
					throw std::runtime_error("Policy gauge schema_version must be a valid non-negative integer");
				schemaVersion = static_cast<int>(v);
				hasSchema = true;
			} else if (key == "base_weight_sha256") {
				if (hasSha)
					throw std::runtime_error("Duplicate base_weight_sha256 in policy gauge JSON");
				baseSha = normalizeSha256Hex(parser.parseString());
				hasSha = true;
			} else if (key == "feature_source") {
				if (hasSource)
					throw std::runtime_error("Duplicate feature_source in policy gauge JSON");
				featureSource = parser.parseString();
				hasSource = true;
			} else if (key == "weights") {
				if (hasWeights)
					throw std::runtime_error("Duplicate weights in policy gauge JSON");
				weightsVec = parser.parseFloatArray();
				hasWeights = true;
			} else if (key == "bias") {
				if (hasBias)
					throw std::runtime_error("Duplicate bias in policy gauge JSON");
				const double v = parser.parseNumber();
				biasVal = static_cast<float>(v);
				if (!std::isfinite(biasVal))
					throw std::runtime_error("Policy gauge bias overflows float32");
				hasBias = true;
			} else if (key == "input_dim") {
				if (hasInputDim)
					throw std::runtime_error("Duplicate input_dim in policy gauge JSON");
				const double v = parser.parseNumber();
				if (v < 0.0 || v > 1e6 || v != std::floor(v))
					throw std::runtime_error("Policy gauge input_dim must be a valid non-negative integer");
				inputDim = static_cast<int>(v);
				hasInputDim = true;
			} else if (key == "param_count") {
				if (hasParamCount)
					throw std::runtime_error("Duplicate param_count in policy gauge JSON");
				const double v = parser.parseNumber();
				if (v < 0.0 || v > 1e6 || v != std::floor(v))
					throw std::runtime_error("Policy gauge param_count must be a valid non-negative integer");
				paramCount = static_cast<int>(v);
				hasParamCount = true;
			} else {
				parser.skipValue();
			}
			parser.skipWs();
			if (parser.pos < content.size() && content[parser.pos] == ',') {
				++parser.pos;
				continue;
			}
			parser.expect('}');
			break;
		}
	}
	parser.skipWs();
	if (parser.pos != content.size())
		throw std::runtime_error("Malformed policy gauge JSON: trailing characters");

	if (!hasSchema || schemaVersion != 1)
		throw std::runtime_error("Policy gauge JSON requires schema_version == 1");
	if (!hasSha || !hasSource || !hasWeights || !hasBias)
		throw std::runtime_error(
			"Policy gauge JSON missing required fields (base_weight_sha256, feature_source, weights, bias)");

	auto out = std::make_shared<PolicyGaugeCalibration>();
	size_t expectedLen = 0;
	if (featureSource == "layer0_i8_div128") {
		out->source = PolicyGaugeCalibration::FeatureSource::Layer0I8Div128;
		expectedLen = FeatureDim;
	} else if (featureSource == "layer1_i8_div128") {
		out->source = PolicyGaugeCalibration::FeatureSource::Layer1I8Div128;
		expectedLen = PolicyDim * 2;
	} else if (featureSource == "layer0_layer1_i8_div128") {
		out->source = PolicyGaugeCalibration::FeatureSource::Layer0Layer1I8Div128;
		expectedLen = FeatureDim + PolicyDim * 2;
	} else {
		throw std::runtime_error("Unsupported policy gauge feature_source: " + featureSource);
	}
	if (weightsVec.size() != expectedLen)
		throw std::runtime_error("Policy gauge weights length mismatch for feature_source " + featureSource);
	if (hasInputDim && static_cast<size_t>(inputDim) != expectedLen)
		throw std::runtime_error("Policy gauge input_dim does not match feature_source");
	if (hasParamCount && static_cast<size_t>(paramCount) != expectedLen + 1)
		throw std::runtime_error("Policy gauge param_count does not match feature_source");

	out->expectedWeightSha256 = std::move(baseSha);
	out->weights.fill(0.0f);
	for (size_t i = 0; i < expectedLen; ++i)
		out->weights[i] = weightsVec[i];
	out->bias = biasVal;
	return out;
}
} // namespace Momoku::NNUE
