// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// End-to-end Mix10 (B1 / B1G / B8 / B8G) loader, accumulator, bucket routing,
// detached policy gauge, ttMove invariance, hugepages, and UCI tests.

#include "nnue.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "protocol/uci.h"

#include <lz4frame.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nnue = Momoku::NNUE;

namespace {

struct SplitMix64 {
	uint64_t state;
	explicit SplitMix64(uint64_t seed) : state(seed) {}
	uint64_t next() {
		uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
		return z ^ (z >> 31);
	}
	int32_t range(int32_t lo, int32_t hi) {
		return lo + static_cast<int32_t>(next() % static_cast<uint64_t>(hi - lo + 1));
	}
};

void check(bool cond, const std::string& msg) {
	if (!cond)
		throw std::runtime_error(msg);
}

bool floatBitsEqual(float a, float b) {
	uint32_t ua, ub;
	std::memcpy(&ua, &a, sizeof(ua));
	std::memcpy(&ub, &b, sizeof(ub));
	return ua == ub;
}

template <int OutSize, int InSize> void fillFC(nnue::FCWeight<OutSize, InSize>& fc, SplitMix64& rng) {
	for (int i = 0; i < OutSize * InSize; ++i)
		fc.weight[i] = static_cast<int8_t>(rng.range(-48, 48));
	for (int o = 0; o < OutSize; ++o)
		fc.bias[o] = rng.range(-4096, 4096);
}

template <int OutSize, int InSize> void fillStar(nnue::StarBlockWeight<OutSize, InSize>& sb, SplitMix64& rng) {
	fillFC(sb.value_corner_up1, rng);
	fillFC(sb.value_corner_up2, rng);
	fillFC(sb.value_corner_down, rng);
}

std::unique_ptr<nnue::Mix10Weight> buildWeight(uint64_t seed, int numBuckets, bool hasGauge) {
	auto w = std::make_unique<nnue::Mix10Weight>();
	w->numBuckets = numBuckets;
	w->hasPolicyGauge = hasGauge;
	SplitMix64 rng(seed);

	constexpr int PaletteRows = 256;
	std::array<std::array<int16_t, nnue::FeatureDim>, PaletteRows> palette[2];
	for (int m = 0; m < 2; ++m) {
		for (int r = 0; r < PaletteRows; ++r) {
			for (int c = 0; c < nnue::FeatureDim; ++c)
				palette[m][r][c] = static_cast<int16_t>(rng.range(-128, 127));
		}
		for (int s = 0; s < nnue::ShapeNum; ++s) {
			const int pr = static_cast<int>((static_cast<uint32_t>(s) * 2654435761u) & (PaletteRows - 1));
			std::memcpy(w->mapping[m][s], palette[m][pr].data(), sizeof(w->mapping[m][s]));
		}
	}

	// Embed exact 10-bit boundary values [-512, 511] at key rows including last row of table 0 and table 1.
	constexpr int16_t BoundaryVals[8] = {-512, -511, -1, 0, 1, 255, 510, 511};
	for (int c = 0; c < nnue::FeatureDim; ++c) {
		w->mapping[0][0][c] = BoundaryVals[c & 7];
		w->mapping[0][nnue::ShapeNum - 1][c] = BoundaryVals[(c + 3) & 7];
		w->mapping[1][0][c] = BoundaryVals[(c + 5) & 7];
		w->mapping[1][nnue::ShapeNum - 1][c] = BoundaryVals[(c + 7) & 7];
	}

	for (int k = 0; k < 9; ++k)
		for (int c = 0; c < nnue::FeatDWConvDim; ++c)
			w->feature_dwconv_weight[k][c] = static_cast<int16_t>(rng.range(-4096, 4096));
	for (int c = 0; c < nnue::FeatDWConvDim; ++c)
		w->feature_dwconv_bias[c] = static_cast<int16_t>(rng.range(-512, 512));

	for (int bi = 0; bi < numBuckets; ++bi) {
		auto& b = w->buckets[bi];
		fillFC(b.policy_small_pwconv_weight_1, rng);
		fillFC(b.policy_small_pwconv_weight_2, rng);
		fillFC(b.policy_large_pwconv_weight_0, rng);
		fillFC(b.policy_large_pwconv_weight_1, rng);
		fillFC(b.policy_large_pwconv_weight_2, rng);
		fillFC(b.value_small_l1, rng);
		fillFC(b.value_small_l2, rng);
		fillFC(b.value_small_l3, rng);
		fillFC(b.value_gate, rng);
		fillFC(b.value_corner, rng);
		fillFC(b.value_edge, rng);
		fillFC(b.value_center, rng);
		fillFC(b.value_quad, rng);
		fillFC(b.value_l1, rng);
		fillFC(b.value_l2, rng);
		fillFC(b.value_l3, rng);
		// Distinguish each bucket strongly in value_l3 bias (and row 3 gauge when enabled).
		b.value_l3.bias[0] += bi * 4096;
		b.value_l3.bias[1] -= bi * 2048;
		b.value_l3.bias[2] += bi * 1024;
		if (hasGauge) {
			b.value_l3.bias[3] = 24576 - bi * 3072;
		} else {
			std::memset(b.value_l3.weight + 3 * nnue::ValueDim, 0, nnue::ValueDim);
			b.value_l3.bias[3] = 0;
		}
		for (int i = 0; i < nnue::Mix10PolicySOutDim; ++i)
			b.policy_small_output_weight[i] = static_cast<float>(rng.range(-400, 400)) * 1e-4f;
		for (int i = 0; i < nnue::Mix10PolicyLOutDim; ++i)
			b.policy_large_output_weight[i] = static_cast<float>(rng.range(-400, 400)) * 1e-4f;
		b.policy_small_output_bias = static_cast<float>(rng.range(-100, 100)) * 1e-2f;
		b.policy_large_output_bias = static_cast<float>(rng.range(-100, 100)) * 1e-2f;
	}
	return w;
}

void writeMix10Lz4(const std::filesystem::path& path, const nnue::Mix10Weight& w, uint32_t archHash,
				   uint32_t ruleMask = 1u, uint32_t boardSizeMask = (1u << 14),
				   const std::string& description = "synthetic-mix10", bool appendExtraByte = false) {
	constexpr size_t BytesPerRow = nnue::FeatureDim / 4 * 5;
	constexpr size_t PackedMappingBytes = 2u * nnue::ShapeNum * BytesPerRow;
	const size_t bucketsBytes = static_cast<size_t>(w.numBuckets) * sizeof(nnue::Mix10Weight::HeadBucket);
	const size_t totalBytes = 20u + description.size() + PackedMappingBytes + sizeof(w.feature_dwconv_weight) +
							  sizeof(w.feature_dwconv_bias) + bucketsBytes + (appendExtraByte ? 1u : 0u);

	std::vector<unsigned char> raw;
	raw.reserve(totalBytes);
	auto appendRaw = [&](const void* ptr, size_t n) {
		const auto* p = static_cast<const unsigned char*>(ptr);
		raw.insert(raw.end(), p, p + n);
	};

	const std::array<uint32_t, 5> header{0xacd8cc6au, archHash, ruleMask, boardSizeMask,
										 static_cast<uint32_t>(description.size())};
	appendRaw(header.data(), sizeof(header));
	appendRaw(description.data(), description.size());

	// Pack mapping[2][442503][64] into a continuous little-endian 10-bit signed stream.
	std::array<unsigned char, BytesPerRow> packedRow{};
	for (int m = 0; m < 2; ++m) {
		for (int s = 0; s < nnue::ShapeNum; ++s) {
			const int16_t* row = w.mapping[m][s];
			unsigned char* dst = packedRow.data();
			for (int i = 0; i < nnue::FeatureDim; i += 4, dst += 5) {
				const uint64_t b0 = static_cast<uint64_t>(row[i + 0]) & 0x3ffULL;
				const uint64_t b1 = static_cast<uint64_t>(row[i + 1]) & 0x3ffULL;
				const uint64_t b2 = static_cast<uint64_t>(row[i + 2]) & 0x3ffULL;
				const uint64_t b3 = static_cast<uint64_t>(row[i + 3]) & 0x3ffULL;
				const uint64_t bits = b0 | (b1 << 10) | (b2 << 20) | (b3 << 30);
				dst[0] = static_cast<unsigned char>((bits >> 0) & 0xffu);
				dst[1] = static_cast<unsigned char>((bits >> 8) & 0xffu);
				dst[2] = static_cast<unsigned char>((bits >> 16) & 0xffu);
				dst[3] = static_cast<unsigned char>((bits >> 24) & 0xffu);
				dst[4] = static_cast<unsigned char>((bits >> 32) & 0xffu);
			}
			appendRaw(packedRow.data(), packedRow.size());
		}
	}

	appendRaw(&w.feature_dwconv_weight, sizeof(w.feature_dwconv_weight));
	appendRaw(&w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	appendRaw(w.buckets, bucketsBytes);
	if (appendExtraByte) {
		const unsigned char junk = 0x42;
		appendRaw(&junk, 1);
	}

	const size_t bound = LZ4F_compressFrameBound(raw.size(), nullptr);
	std::vector<char> compressed(bound);
	const size_t compSize = LZ4F_compressFrame(compressed.data(), compressed.size(), raw.data(), raw.size(), nullptr);
	check(!LZ4F_isError(compSize), std::string("LZ4F_compressFrame failed: ") + LZ4F_getErrorName(compSize));

	std::ofstream out(path, std::ios::binary);
	check(static_cast<bool>(out), "Cannot open temp Mix10 file for writing");
	out.write(compressed.data(), static_cast<std::streamsize>(compSize));
	check(static_cast<bool>(out), "Failed writing temp Mix10 file");
}

void testBucketCutoffs() {
	for (int ply = 0; ply <= 225; ++ply)
		check(nnue::mix10BucketIndex(1, ply) == 0, "B1 bucket index must always be 0");

	constexpr std::array<std::pair<int, int>, 18> expected{{
		{0, 0},
		{14, 0},
		{15, 1},
		{24, 1},
		{25, 2},
		{34, 2},
		{35, 3},
		{46, 3},
		{47, 4},
		{60, 4},
		{61, 5},
		{80, 5},
		{81, 6},
		{110, 6},
		{111, 7},
		{140, 7},
		{224, 7},
		{225, 7},
	}};
	for (const auto& [ply, bucket] : expected) {
		check(nnue::mix10BucketIndex(8, ply) == bucket, "mix10BucketIndex(8, " + std::to_string(ply) + ") mismatch");
	}
}

void testPackUnpackAndHeaderDispatch(const std::filesystem::path& tmpDir) {
	auto wB1 = buildWeight(0x1001ULL, 1, false);
	auto wB1G = buildWeight(0x1001ULL, 1, true);
	auto wB8 = buildWeight(0x8008ULL, 8, false);
	auto wB8G = buildWeight(0x8008ULL, 8, true);

	const auto pB1 = tmpDir / "mix10_b1.bin.lz4";
	const auto pB1G = tmpDir / "mix10_b1g.bin.lz4";
	const auto pB8 = tmpDir / "mix10_b8.bin.lz4";
	const auto pB8G = tmpDir / "mix10_b8g.bin.lz4";
	const auto pBadTrailing = tmpDir / "mix10_b1_trailing.bin.lz4";

	writeMix10Lz4(pB1, *wB1, nnue::Mix10B1ArchHash);
	writeMix10Lz4(pB1G, *wB1G, nnue::Mix10B1GArchHash);
	writeMix10Lz4(pB8, *wB8, nnue::Mix10B8ArchHash);
	writeMix10Lz4(pB8G, *wB8G, nnue::Mix10B8GArchHash);
	writeMix10Lz4(pBadTrailing, *wB1, nnue::Mix10B1ArchHash, 1u, (1u << 14), "bad", true);

	// 1. Header inspection across all 4 ABIs.
	struct ExpectedHdr {
		std::filesystem::path path;
		uint32_t hash;
		int buckets;
		bool gauge;
	};
	for (const ExpectedHdr& tc : std::array<ExpectedHdr, 4>{
			 ExpectedHdr{pB1, nnue::Mix10B1ArchHash, 1, false},
			 ExpectedHdr{pB1G, nnue::Mix10B1GArchHash, 1, true},
			 ExpectedHdr{pB8, nnue::Mix10B8ArchHash, 8, false},
			 ExpectedHdr{pB8G, nnue::Mix10B8GArchHash, 8, true},
		 }) {
		const auto hdr = nnue::inspectNetworkHeader(tc.path.string().c_str());
		check(hdr.arch == nnue::ArchKind::Mix10, "inspectNetworkHeader arch mismatch");
		check(hdr.archHash == tc.hash, "inspectNetworkHeader hash mismatch");
		check(hdr.numHeadBuckets == tc.buckets, "inspectNetworkHeader buckets mismatch");
		check(hdr.hasPolicyGauge == tc.gauge, "inspectNetworkHeader gauge mismatch");
	}

	// 2. Exact 10-bit mapping unpack check (including [-512, 511] and row 442502 boundaries).
	{
		const auto loaded = nnue::loadNetwork(pB1.string().c_str(), 1u, false);
		check(loaded.arch == nnue::ArchKind::Mix10 && loaded.mix10Weight != nullptr, "loadNetwork B1 failed");
		check(std::memcmp(loaded.mix10Weight->mapping, wB1->mapping, sizeof(wB1->mapping)) == 0,
			  "10-bit mapping unpack mismatch against original int16 table");
	}

	// 3. Reject trailing byte and incompatible rule.
	{
		std::string err;
		check(!Nnue::load(pBadTrailing.string(), err, Rule::Freestyle),
			  "Mix10 loader must reject trailing bytes in LZ4 stream");
		check(!Nnue::load(pB1.string(), err, Rule::Standard) &&
				  err.find("Mix10 weights do not support rule 'standard'") != std::string::npos,
			  "Mix10 loader must reject incompatible rule with descriptive message: " + err);
	}

	// 4. Value bit-exact parity between vanilla (B1/B8) and gauge (B1G/B8G),
	//    exact detached gauge formula z_raw - lse + g(x), and ttMove invariance!
	auto verifyGaugeContract = [&](const std::filesystem::path& pathPlain, const std::filesystem::path& pathGauge,
								   const std::vector<Square>& moves, const char* label) {
		Position pos(RULE_BOARD_SIZE);
		for (Square sq : moves)
			pos.make_move(sq);

		std::vector<Square> allCands;
		for (int y = 4; y <= 10; ++y) {
			for (int x = 4; x <= 10; ++x) {
				Square sq(x, y);
				if (pos.isLegalMove(sq))
					allCands.push_back(sq);
			}
		}
		check(allCands.size() >= 10, "Need at least 10 candidates for gauge test");

		std::string err;
		check(Nnue::load(pathPlain.string(), err, Rule::Freestyle), err);
		float rawPlain[4]{}, wdlPlain[3]{};
		const int cpPlain = Nnue::evaluateRaw(pos, rawPlain, wdlPlain);
		check(rawPlain[3] == 0.0f, std::string(label) + ": vanilla gauge must be 0");
		std::vector<float> zPlain(allCands.size());
		std::vector<float> zPlainWithTt(allCands.size());
		check(Nnue::evaluatePolicy(pos, allCands.data(), static_cast<int>(allCands.size()), zPlain.data()),
			  "vanilla evaluatePolicy failed");
		check(Nnue::evaluatePolicy(pos, allCands.data(), static_cast<int>(allCands.size()), zPlainWithTt.data(),
								   allCands[0]),
			  "vanilla evaluatePolicy with tt failed");
		for (size_t i = 0; i < allCands.size(); ++i)
			check(floatBitsEqual(zPlain[i], zPlainWithTt[i]), std::string(label) + ": vanilla must ignore ttMove");

		check(Nnue::load(pathGauge.string(), err, Rule::Freestyle), err);
		float rawGauge[4]{}, wdlGauge[3]{};
		const int cpGauge = Nnue::evaluateRaw(pos, rawGauge, wdlGauge);
		check(cpPlain == cpGauge, std::string(label) + ": gauge must not alter value cp");
		for (int k = 0; k < 3; ++k) {
			check(floatBitsEqual(rawPlain[k], rawGauge[k]), std::string(label) + ": gauge altered value logit");
			check(floatBitsEqual(wdlPlain[k], wdlGauge[k]), std::string(label) + ": gauge altered WDL");
		}
		const float gVal = rawGauge[3];

		std::vector<float> zGaugeFull(allCands.size());
		check(Nnue::evaluatePolicy(pos, allCands.data(), static_cast<int>(allCands.size()), zGaugeFull.data()),
			  "gauge evaluatePolicy full failed");

		// Verify exact formula z_raw[i] - logsumexp(z_raw) + g(x).
		float maxZ = *std::max_element(zPlain.begin(), zPlain.end());
		float sumExp = 0.0f;
		for (float z : zPlain)
			sumExp += std::exp(z - maxZ);
		const float lse = maxZ + std::log(sumExp);
		for (size_t i = 0; i < allCands.size(); ++i) {
			const float expected = zPlain[i] - lse + gVal;
			check(std::fabs(zGaugeFull[i] - expected) <= 1e-5f,
				  std::string(label) + ": detached gauge formula mismatch");
		}

		// Verify ttMove invariance: S vs (S \ {tt}, tt) AND S with tt already inside S.
		const size_t ttPosIdx = static_cast<size_t>(std::max_element(zPlain.begin(), zPlain.end()) - zPlain.begin());
		const Square ttSq = allCands[ttPosIdx];
		std::vector<Square> withoutTt;
		for (size_t i = 0; i < allCands.size(); ++i)
			if (i != ttPosIdx)
				withoutTt.push_back(allCands[i]);

		std::vector<float> zGaugeDupTt(allCands.size());
		check(Nnue::evaluatePolicy(pos, allCands.data(), static_cast<int>(allCands.size()), zGaugeDupTt.data(), ttSq),
			  "gauge evaluatePolicy dup tt failed");
		for (size_t i = 0; i < allCands.size(); ++i)
			check(floatBitsEqual(zGaugeFull[i], zGaugeDupTt[i]),
				  std::string(label) + ": duplicate ttMove inside candidates must be exact no-op");

		std::vector<float> zGaugeSplitTt(withoutTt.size());
		check(
			Nnue::evaluatePolicy(pos, withoutTt.data(), static_cast<int>(withoutTt.size()), zGaugeSplitTt.data(), ttSq),
			"gauge evaluatePolicy split tt failed");
		size_t outIdx = 0;
		for (size_t i = 0; i < allCands.size(); ++i) {
			if (i == ttPosIdx)
				continue;
			check(std::fabs(zGaugeSplitTt[outIdx] - zGaugeFull[i]) <= 1e-5f,
				  std::string(label) + ": ttMove invariance violated");
			++outIdx;
		}
	};

	verifyGaugeContract(pB1, pB1G, {Square(7, 7), Square(8, 8), Square(6, 7), Square(7, 8)}, "B1/B1G-ply4");
	verifyGaugeContract(pB8, pB8G, {Square(7, 7), Square(8, 8), Square(6, 7), Square(7, 8)}, "B8/B8G-ply4");

	// 5. Long incremental move/undo across ALL 8 ply buckets (ply 0..125) vs fresh async replay + cache order tests.
	{
		std::string err;
		check(Nnue::load(pB8G.string(), err, Rule::Freestyle), err);

		std::vector<Square> allOrder;
		for (int y = 0; y < RULE_BOARD_SIZE; ++y)
			for (int x = 0; x < RULE_BOARD_SIZE; ++x)
				allOrder.emplace_back(x, y);

		// Build a spiral/mixed 125-ply sequence visiting every ply bucket (0..7) and exact cutoffs.
		std::vector<Square> seq;
		seq.reserve(125);
		for (int i = 0; i < 125; ++i) {
			const int idx = (i * 37 + 112) % 225;
			seq.push_back(allOrder[static_cast<size_t>(idx)]);
		}

		// Checkplies covering all 8 buckets and forward + rewind (undo) transitions.
		constexpr std::array<int, 16> checkPlies{0, 14, 15, 24, 25, 34, 35, 46, 47, 60, 61, 80, 81, 110, 111, 125};
		std::vector<int> visitOrder(checkPlies.begin(), checkPlies.end());
		visitOrder.insert(visitOrder.end(), {80, 47, 15, 0, 111, 35, 14});

		const std::array<Square, 5> probeCands{Square(0, 0), Square(7, 7), Square(14, 14), Square(3, 11),
											   Square(11, 3)};
		float prevRaw[8][4]{};
		bool seenBucket[8]{};

		for (size_t step = 0; step < visitOrder.size(); ++step) {
			const int ply = visitOrder[step];
			Position pos(RULE_BOARD_SIZE);
			for (int i = 0; i < ply; ++i)
				pos.make_move(seq[static_cast<size_t>(i)]);

			float incRaw[4]{}, incWdl[3]{};
			std::array<float, 5> incPol{};
			int incCp = 0;
			// Alternate Policy-then-Value and Value-then-Policy to exercise HeadCache in both orders!
			if (step & 1) {
				check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()), incPol.data(),
										   Square(1, 2)),
					  "inc policy failed");
				incCp = Nnue::evaluateRaw(pos, incRaw, incWdl);
			} else {
				incCp = Nnue::evaluateRaw(pos, incRaw, incWdl);
				check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()), incPol.data(),
										   Square(1, 2)),
					  "inc policy failed");
			}

			// Independent fresh thread evaluator performs full from-scratch replay.
			auto fresh = std::async(std::launch::async, [&]() {
							 float r[4]{}, w[3]{};
							 std::array<float, 5> p{};
							 const int cp = Nnue::evaluateRaw(pos, r, w);
							 check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()),
														p.data(), Square(1, 2)),
								   "fresh policy failed");
							 return std::make_tuple(cp, std::array<float, 4>{r[0], r[1], r[2], r[3]},
													std::array<float, 3>{w[0], w[1], w[2]}, p);
						 }).get();

			check(incCp == std::get<0>(fresh), "Mix10 incremental cp mismatch at ply " + std::to_string(ply));
			for (int k = 0; k < 4; ++k)
				check(floatBitsEqual(incRaw[k], std::get<1>(fresh)[static_cast<size_t>(k)]),
					  "Mix10 incremental raw logit mismatch at ply " + std::to_string(ply));
			for (int k = 0; k < 3; ++k)
				check(floatBitsEqual(incWdl[k], std::get<2>(fresh)[static_cast<size_t>(k)]),
					  "Mix10 incremental WDL mismatch at ply " + std::to_string(ply));
			for (size_t k = 0; k < probeCands.size(); ++k)
				check(floatBitsEqual(incPol[k], std::get<3>(fresh)[k]),
					  "Mix10 incremental policy mismatch at ply " + std::to_string(ply));

			const int bIdx = nnue::mix10BucketIndex(8, ply);
			if (!seenBucket[bIdx]) {
				std::memcpy(prevRaw[bIdx], incRaw, sizeof(incRaw));
				seenBucket[bIdx] = true;
			}
		}
		for (int b = 0; b < 8; ++b)
			check(seenBucket[b], "Did not exercise all 8 buckets");
	}

	// 6. HugePages toggle after deleting weight file on disk + ScopedState restoration.
	{
		const auto pCopy = tmpDir / "mix10_ephemeral.bin.lz4";
		std::filesystem::copy_file(pB1G, pCopy, std::filesystem::copy_options::overwrite_existing);
		std::string err;
		check(Nnue::load(pCopy.string(), err, Rule::Freestyle), err);
		Position pos(RULE_BOARD_SIZE);
		pos.make_move(Square(7, 7));
		pos.make_move(Square(8, 8));
		const int baseCp = Nnue::evaluate(pos);
		std::filesystem::remove(pCopy);
		for (auto mode : {Nnue::HugePageMode::Off, Nnue::HugePageMode::On, Nnue::HugePageMode::Auto}) {
			Nnue::setHugePages(mode);
			check(Nnue::evaluate(pos) == baseCp, "Mix10 hugepages toggle altered eval");
		}
		{
			const Nnue::ScopedState guard;
			Nnue::unload();
			check(!Nnue::enabled(), "unload inside ScopedState failed");
		}
		check(Nnue::enabled() && Nnue::evaluate(pos) == baseCp, "ScopedState failed to restore Mix10 weight");
	}

	// 7. UCI `eval`, `eval raw`, `policy`, `policy raw [tt ...] [moves ...]` + search smoke on Mix10-B8G.
	{
		std::mutex linesMutex;
		std::vector<std::string> lines;
		UciSession session([&](const std::string& ln) {
			std::lock_guard<std::mutex> lock(linesMutex);
			lines.push_back(ln);
		});
		check(session.handle_line("setoption name NNUEFile value " + pB8G.string()), "setoption failed");
		check(session.handle_line("position startpos moves 7,7 8,8 6,7 7,8"), "position failed");

		lines.clear();
		session.handle_line("eval");
		check(lines.size() == 1 && lines[0].rfind("info eval cp ", 0) == 0 &&
				  lines[0].find(" nnue 1") != std::string::npos,
			  "UCI eval failed on Mix10: " + (lines.empty() ? "<empty>" : lines[0]));

		lines.clear();
		session.handle_line("eval raw");
		check(lines.size() == 1 && lines[0].rfind("info evalraw nnue 1 cp ", 0) == 0 &&
				  lines[0].find(" gauge ") != std::string::npos,
			  "UCI eval raw failed on Mix10: " + (lines.empty() ? "<empty>" : lines[0]));

		lines.clear();
		session.handle_line("policy");
		check(lines.size() == 1 && lines[0].rfind("info policy nnue 1 ", 0) == 0,
			  "UCI policy failed on Mix10: " + (lines.empty() ? "<empty>" : lines[0]));

		lines.clear();
		session.handle_line("policy raw moves 6,8 8,7 7,6 5,7");
		check(lines.size() == 1 && lines[0].rfind("info policyraw nnue 1 ", 0) == 0,
			  "UCI policy raw failed on Mix10: " + (lines.empty() ? "<empty>" : lines[0]));
		const std::string fullRawLine = lines[0];

		lines.clear();
		session.handle_line("policy raw tt 6,8 moves 8,7 7,6 5,7");
		check(lines.size() == 1 && lines[0].rfind("info policyraw nnue 1 ", 0) == 0,
			  "UCI policy raw tt failed on Mix10");
		const std::string splitRawLine = lines[0];

		auto parseScores = [](const std::string& ln) {
			std::istringstream iss(ln);
			std::string tok;
			iss >> tok >> tok >> tok >> tok; // info policyraw nnue 1
			std::vector<std::pair<std::string, float>> out;
			while (iss >> tok) {
				const size_t colon = tok.find(':');
				check(colon != std::string::npos, "bad policyraw token: " + tok);
				out.emplace_back(tok.substr(0, colon), std::stof(tok.substr(colon + 1)));
			}
			return out;
		};
		const auto fullScores = parseScores(fullRawLine);
		const auto splitScores = parseScores(splitRawLine);
		check(fullScores.size() == 4 && splitScores.size() == 3, "unexpected policyraw count");
		for (size_t i = 0; i < 3; ++i) {
			check(fullScores[i + 1].first == splitScores[i].first, "policyraw move mismatch");
			check(std::fabs(fullScores[i + 1].second - splitScores[i].second) <= 1e-5f,
				  "UCI policy raw ttMove invariance mismatch");
		}

		// Ply 0 `policy raw` must return all 225 empty squares.
		lines.clear();
		session.handle_line("position startpos");
		session.handle_line("policy raw");
		check(lines.size() == 1 && parseScores(lines[0]).size() == 225, "ply 0 policy raw must return 225 squares");

		// Short search smoke with Mix10-B8G active (`ucinewgame` waits for search completion without stopping it).
		lines.clear();
		session.handle_line("position startpos moves 7,7 8,8 6,7");
		session.handle_line("go depth 3");
		session.handle_line("ucinewgame");
		bool sawBestmove = false;
		{
			std::lock_guard<std::mutex> lock(linesMutex);
			for (const auto& ln : lines) {
				if (ln.rfind("bestmove ", 0) == 0 && ln != "bestmove none")
					sawBestmove = true;
			}
		}
		check(sawBestmove, "Mix10-B8G depth-3 search did not produce a valid bestmove");
		session.handle_line("quit");
	}

	Nnue::unload();
}

std::unique_ptr<nnue::Mix10StarWeight> buildStarWeight(uint64_t seed) {
	auto w = std::make_unique<nnue::Mix10StarWeight>();
	std::memset(w.get(), 0, sizeof(nnue::Mix10StarWeight));
	SplitMix64 rng(seed);

	constexpr int PaletteRows = 256;
	std::array<std::array<int16_t, nnue::FeatureDim>, PaletteRows> palette[2];
	for (int m = 0; m < 2; ++m) {
		for (int r = 0; r < PaletteRows; ++r) {
			for (int c = 0; c < nnue::FeatureDim; ++c)
				palette[m][r][c] = static_cast<int16_t>(rng.range(-128, 127));
		}
		for (int s = 0; s < nnue::ShapeNum; ++s) {
			const int pr = static_cast<int>((static_cast<uint32_t>(s) * 2654435761u) & (PaletteRows - 1));
			std::memcpy(w->mapping[m][s], palette[m][pr].data(), sizeof(w->mapping[m][s]));
		}
	}

	constexpr int16_t BoundaryVals[8] = {-512, -511, -1, 0, 1, 255, 510, 511};
	for (int c = 0; c < nnue::FeatureDim; ++c) {
		w->mapping[0][0][c] = BoundaryVals[c & 7];
		w->mapping[0][nnue::ShapeNum - 1][c] = BoundaryVals[(c + 3) & 7];
		w->mapping[1][0][c] = BoundaryVals[(c + 5) & 7];
		w->mapping[1][nnue::ShapeNum - 1][c] = BoundaryVals[(c + 7) & 7];
	}

	for (int k = 0; k < 9; ++k)
		for (int c = 0; c < nnue::FeatDWConvDim; ++c)
			w->feature_dwconv_weight[k][c] = static_cast<int16_t>(rng.range(-4096, 4096));
	for (int c = 0; c < nnue::FeatDWConvDim; ++c)
		w->feature_dwconv_bias[c] = static_cast<int16_t>(rng.range(-512, 512));

	auto& b = w->buckets[0];
	fillFC(b.policy_pwconv_weight_0, rng);
	fillFC(b.policy_pwconv_weight_1, rng);
	fillFC(b.policy_pwconv_weight_2, rng);
	fillStar(b.value_corner, rng);
	fillStar(b.value_edge, rng);
	fillStar(b.value_center, rng);
	fillStar(b.value_quad, rng);
	fillFC(b.value_l1, rng);
	fillFC(b.value_l2, rng);
	fillFC(b.value_l3, rng);
	std::memset(b.value_l3.weight + 3 * nnue::ValueDim, 0, nnue::ValueDim);
	b.value_l3.bias[3] = 0;
	for (int i = 0; i < nnue::Mix10PolicyLOutDim; ++i)
		b.policy_output_weight[i] = static_cast<float>(rng.range(-400, 400)) * 1e-4f;
	b.policy_output_bias = static_cast<float>(rng.range(-100, 100)) * 1e-2f;
	return w;
}

void writeMix10StarLz4(const std::filesystem::path& path, const nnue::Mix10StarWeight& w,
					   uint32_t archHash = nnue::Mix10StarB1ArchHash, uint32_t ruleMask = 1u,
					   uint32_t boardSizeMask = (1u << 14), const std::string& description = "synthetic-mix10star",
					   bool appendExtraByte = false) {
	constexpr size_t BytesPerRow = nnue::FeatureDim / 4 * 5;
	constexpr size_t PackedMappingBytes = 2u * nnue::ShapeNum * BytesPerRow;
	constexpr size_t BucketBytes = sizeof(nnue::Mix10StarWeight::HeadBucket);
	const size_t totalBytes = 20u + description.size() + PackedMappingBytes + sizeof(w.feature_dwconv_weight) +
							  sizeof(w.feature_dwconv_bias) + BucketBytes + (appendExtraByte ? 1u : 0u);
	check(PackedMappingBytes + sizeof(w.feature_dwconv_weight) + sizeof(w.feature_dwconv_bias) + BucketBytes ==
			  70972448u,
		  "Mix10Star payload size constant mismatch");

	std::vector<unsigned char> raw;
	raw.reserve(totalBytes);
	auto appendRaw = [&](const void* ptr, size_t n) {
		const auto* p = static_cast<const unsigned char*>(ptr);
		raw.insert(raw.end(), p, p + n);
	};

	const std::array<uint32_t, 5> header{0xacd8cc6au, archHash, ruleMask, boardSizeMask,
										 static_cast<uint32_t>(description.size())};
	appendRaw(header.data(), sizeof(header));
	appendRaw(description.data(), description.size());

	std::array<unsigned char, BytesPerRow> packedRow{};
	for (int m = 0; m < 2; ++m) {
		for (int s = 0; s < nnue::ShapeNum; ++s) {
			const int16_t* row = w.mapping[m][s];
			unsigned char* dst = packedRow.data();
			for (int i = 0; i < nnue::FeatureDim; i += 4, dst += 5) {
				const uint64_t b0 = static_cast<uint64_t>(row[i + 0]) & 0x3ffULL;
				const uint64_t b1 = static_cast<uint64_t>(row[i + 1]) & 0x3ffULL;
				const uint64_t b2 = static_cast<uint64_t>(row[i + 2]) & 0x3ffULL;
				const uint64_t b3 = static_cast<uint64_t>(row[i + 3]) & 0x3ffULL;
				const uint64_t bits = b0 | (b1 << 10) | (b2 << 20) | (b3 << 30);
				dst[0] = static_cast<unsigned char>((bits >> 0) & 0xffu);
				dst[1] = static_cast<unsigned char>((bits >> 8) & 0xffu);
				dst[2] = static_cast<unsigned char>((bits >> 16) & 0xffu);
				dst[3] = static_cast<unsigned char>((bits >> 24) & 0xffu);
				dst[4] = static_cast<unsigned char>((bits >> 32) & 0xffu);
			}
			appendRaw(packedRow.data(), packedRow.size());
		}
	}

	appendRaw(&w.feature_dwconv_weight, sizeof(w.feature_dwconv_weight));
	appendRaw(&w.feature_dwconv_bias, sizeof(w.feature_dwconv_bias));
	appendRaw(w.buckets, BucketBytes);
	if (appendExtraByte) {
		const unsigned char junk = 0x42;
		appendRaw(&junk, 1);
	}

	const size_t bound = LZ4F_compressFrameBound(raw.size(), nullptr);
	std::vector<char> compressed(bound);
	const size_t compSize = LZ4F_compressFrame(compressed.data(), compressed.size(), raw.data(), raw.size(), nullptr);
	check(!LZ4F_isError(compSize), std::string("LZ4F_compressFrame failed: ") + LZ4F_getErrorName(compSize));

	std::ofstream out(path, std::ios::binary);
	check(static_cast<bool>(out), "Cannot open temp Mix10Star file for writing");
	out.write(compressed.data(), static_cast<std::streamsize>(compSize));
	check(static_cast<bool>(out), "Failed writing temp Mix10Star file");
}

void testMix10StarEndToEnd(const std::filesystem::path& tmpDir) {
	auto wStar = buildStarWeight(0x57A81001ULL);
	const auto pStar = tmpDir / "mix10star_b1.bin.lz4";
	const auto pStarBad = tmpDir / "mix10star_b1_trailing.bin.lz4";
	writeMix10StarLz4(pStar, *wStar);
	writeMix10StarLz4(pStarBad, *wStar, nnue::Mix10StarB1ArchHash, 1u, (1u << 14), "bad", true);

	// 1. Header dispatch.
	{
		const auto hdr = nnue::inspectNetworkHeader(pStar.string().c_str());
		check(hdr.arch == nnue::ArchKind::Mix10Star, "Mix10Star inspectNetworkHeader arch mismatch");
		check(hdr.archHash == nnue::Mix10StarB1ArchHash, "Mix10Star inspectNetworkHeader hash mismatch");
		check(hdr.numHeadBuckets == 1, "Mix10Star numHeadBuckets must be 1");
		check(!hdr.hasPolicyGauge, "Mix10Star v1 hasPolicyGauge must be false");
	}

	// 2. Exact 10-bit mapping unpack check.
	{
		const auto loaded = nnue::loadNetwork(pStar.string().c_str(), 1u, false);
		check(loaded.arch == nnue::ArchKind::Mix10Star && loaded.mix10StarWeight != nullptr,
			  "loadNetwork Mix10Star failed");
		check(std::memcmp(loaded.mix10StarWeight->mapping, wStar->mapping, sizeof(wStar->mapping)) == 0,
			  "Mix10Star 10-bit mapping unpack mismatch");
	}

	// 3. Reject trailing byte and incompatible rule.
	{
		std::string err;
		check(!Nnue::load(pStarBad.string(), err, Rule::Freestyle),
			  "Mix10Star loader must reject trailing bytes in LZ4 stream");
		check(!Nnue::load(pStar.string(), err, Rule::Standard) &&
				  err.find("Mix10Star weights do not support rule 'standard'") != std::string::npos,
			  "Mix10Star loader must reject incompatible rule: " + err);
	}

	// 4. Incremental move/undo across ply 0..125 vs fresh async replay + HeadCache order & ttMove ignore.
	{
		std::string err;
		check(Nnue::load(pStar.string(), err, Rule::Freestyle), err);

		std::vector<Square> seq;
		seq.reserve(125);
		for (int i = 0; i < 125; ++i) {
			const int idx = (i * 41 + 112) % 225;
			seq.emplace_back(idx % RULE_BOARD_SIZE, idx / RULE_BOARD_SIZE);
		}

		constexpr std::array<int, 15> visitOrder{0, 1, 7, 15, 34, 61, 95, 125, 80, 47, 15, 0, 111, 25, 4};
		const std::array<Square, 6> probeCands{Square(0, 0),  Square(7, 7),	 Square(14, 14),
											   Square(3, 11), Square(11, 3), Square(6, 8)};

		for (size_t step = 0; step < visitOrder.size(); ++step) {
			const int ply = visitOrder[step];
			Position pos(RULE_BOARD_SIZE);
			for (int i = 0; i < ply; ++i)
				pos.make_move(seq[static_cast<size_t>(i)]);

			float incRaw[4]{}, incWdl[3]{};
			std::array<float, 6> incPol{}, incPolTt{};
			int incCp = 0;
			if (step & 1) {
				check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()), incPol.data()),
					  "Mix10Star inc policy failed");
				incCp = Nnue::evaluateRaw(pos, incRaw, incWdl);
			} else {
				incCp = Nnue::evaluateRaw(pos, incRaw, incWdl);
				check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()), incPol.data()),
					  "Mix10Star inc policy failed");
			}
			check(incRaw[3] == 0.0f, "Mix10Star gauge logit must be 0");
			check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()), incPolTt.data(),
									   Square(1, 2)),
				  "Mix10Star policy with ttMove failed");
			for (size_t k = 0; k < probeCands.size(); ++k)
				check(floatBitsEqual(incPol[k], incPolTt[k]), "Mix10Star must ignore ttMove");

			auto fresh =
				std::async(std::launch::async, [&]() {
					float r[4]{}, w[3]{};
					std::array<float, 6> p{};
					const int cp = Nnue::evaluateRaw(pos, r, w);
					check(Nnue::evaluatePolicy(pos, probeCands.data(), static_cast<int>(probeCands.size()), p.data()),
						  "Mix10Star fresh policy failed");
					return std::make_tuple(cp, std::array<float, 4>{r[0], r[1], r[2], r[3]},
										   std::array<float, 3>{w[0], w[1], w[2]}, p);
				}).get();

			check(incCp == std::get<0>(fresh), "Mix10Star incremental cp mismatch at ply " + std::to_string(ply));
			for (int k = 0; k < 4; ++k)
				check(floatBitsEqual(incRaw[k], std::get<1>(fresh)[static_cast<size_t>(k)]),
					  "Mix10Star incremental raw logit mismatch at ply " + std::to_string(ply));
			for (int k = 0; k < 3; ++k)
				check(floatBitsEqual(incWdl[k], std::get<2>(fresh)[static_cast<size_t>(k)]),
					  "Mix10Star incremental WDL mismatch at ply " + std::to_string(ply));
			for (size_t k = 0; k < probeCands.size(); ++k)
				check(floatBitsEqual(incPol[k], std::get<3>(fresh)[k]),
					  "Mix10Star incremental policy mismatch at ply " + std::to_string(ply));
		}
	}

	// 5. HugePages toggle after deleting weight file on disk + ScopedState restoration.
	{
		const auto pCopy = tmpDir / "mix10star_ephemeral.bin.lz4";
		std::filesystem::copy_file(pStar, pCopy, std::filesystem::copy_options::overwrite_existing);
		std::string err;
		check(Nnue::load(pCopy.string(), err, Rule::Freestyle), err);
		Position pos(RULE_BOARD_SIZE);
		pos.make_move(Square(7, 7));
		pos.make_move(Square(8, 8));
		const int baseCp = Nnue::evaluate(pos);
		std::filesystem::remove(pCopy);
		for (auto mode : {Nnue::HugePageMode::Off, Nnue::HugePageMode::On, Nnue::HugePageMode::Auto}) {
			Nnue::setHugePages(mode);
			check(Nnue::evaluate(pos) == baseCp, "Mix10Star hugepages toggle altered eval");
		}
		{
			const Nnue::ScopedState guard;
			Nnue::unload();
			check(!Nnue::enabled(), "Mix10Star unload inside ScopedState failed");
		}
		check(Nnue::enabled() && Nnue::evaluate(pos) == baseCp, "ScopedState failed to restore Mix10Star weight");
	}

	// 6. UCI eval/policy + depth-3 search smoke on Mix10Star-B1.
	{
		std::mutex linesMutex;
		std::vector<std::string> lines;
		UciSession session([&](const std::string& ln) {
			std::lock_guard<std::mutex> lock(linesMutex);
			lines.push_back(ln);
		});
		check(session.handle_line("setoption name NNUEFile value " + pStar.string()), "Mix10Star setoption failed");
		check(session.handle_line("position startpos moves 7,7 8,8 6,7 7,8"), "Mix10Star position failed");

		lines.clear();
		session.handle_line("eval");
		check(lines.size() == 1 && lines[0].rfind("info eval cp ", 0) == 0 &&
				  lines[0].find(" nnue 1") != std::string::npos,
			  "UCI eval failed on Mix10Star");

		lines.clear();
		session.handle_line("eval raw");
		check(lines.size() == 1 && lines[0].rfind("info evalraw nnue 1 cp ", 0) == 0 &&
				  lines[0].find(" gauge 0 ") != std::string::npos,
			  "UCI eval raw failed on Mix10Star: " + (lines.empty() ? "<empty>" : lines[0]));

		lines.clear();
		session.handle_line("position startpos");
		session.handle_line("policy raw");
		check(lines.size() == 1 && lines[0].rfind("info policyraw nnue 1 ", 0) == 0,
			  "UCI ply-0 policy raw failed on Mix10Star");
		{
			std::istringstream iss(lines[0]);
			std::string tok;
			iss >> tok >> tok >> tok >> tok;
			int nTok = 0;
			while (iss >> tok)
				++nTok;
			check(nTok == 225, "Mix10Star ply-0 policy raw must return 225 squares");
		}

		lines.clear();
		session.handle_line("position startpos moves 7,7 8,8 6,7");
		session.handle_line("go depth 3");
		session.handle_line("ucinewgame");
		bool sawBestmove = false;
		{
			std::lock_guard<std::mutex> lock(linesMutex);
			for (const auto& ln : lines) {
				if (ln.rfind("bestmove ", 0) == 0 && ln != "bestmove none")
					sawBestmove = true;
			}
		}
		check(sawBestmove, "Mix10Star depth-3 search did not produce a valid bestmove");
		session.handle_line("quit");
	}

	// 7. Mixed-arch dual-side loadPair (P1 = Mix10-B1, P2 = Mix10Star-B1).
	{
		const auto pB1 = tmpDir / "mix10_b1.bin.lz4";
		if (std::filesystem::exists(pB1)) {
			std::string err;
			check(Nnue::loadPair(pB1.string(), pStar.string(), err, Rule::Freestyle), err);
			check(Nnue::isDualWeight(), "Mixed Mix10/Mix10Star pair must report isDualWeight");
			Position pos(RULE_BOARD_SIZE);
			const int cpP1 = Nnue::evaluate(pos);
			pos.make_move(Square(7, 7));
			const int cpP2 = Nnue::evaluate(pos);
			check(cpP1 > -VALUE_MATE_IN_MAX_PLY && cpP1 < VALUE_MATE_IN_MAX_PLY, "Mixed P1 eval out of bounds");
			check(cpP2 > -VALUE_MATE_IN_MAX_PLY && cpP2 < VALUE_MATE_IN_MAX_PLY, "Mixed P2 eval out of bounds");
		}
	}

	Nnue::unload();
}

} // namespace

int main() {
	std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "momoku_mix10_tests";
	std::error_code ec;
	std::filesystem::remove_all(tmpDir, ec);
	std::filesystem::create_directories(tmpDir, ec);
	try {
		testBucketCutoffs();
		testPackUnpackAndHeaderDispatch(tmpDir);
		testMix10StarEndToEnd(tmpDir);
		std::filesystem::remove_all(tmpDir, ec);
		std::cout << "Mix10 (B1/B1G/B8/B8G) and Mix10Star-B1 loader, accumulator, gauge, ttMove invariance, and UCI "
					 "tests passed\n";
		return 0;
	} catch (const std::exception& error) {
		std::filesystem::remove_all(tmpDir, ec);
		std::cerr << error.what() << '\n';
		return 1;
	}
}
