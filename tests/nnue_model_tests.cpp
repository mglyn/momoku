// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// High-level multi-model / multi-rule NNUE integration & binary loader tests:
// verifies LZ4 binary round-trip against unpreprocessed scalar reference (including
// 10-bit signed boundaries, 16K/64K VQ high indices, ruleMask & OOB rejection),
// Nnue::load / loadPair (Renju dual-weight), Nnue::arch(), EvalTier::Small vs Large,
// HugePages cloning, ScopedState restoration, unloadIfIncompatible, and Engine search
// with non-saturated Mix10 policy logits.

#include "engine.h"
#include "misc.h"
#include "nnue.h"
#include "nnue/backend.h"
#include "nnue/mix10/accumulator.h"
#include "nnue/mix10/network.h"
#include "nnue/model.h"
#include "position.h"

#include <lz4frame.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnue = Momoku::NNUE;
namespace ref = Momoku::NNUE::backend::scalar;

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
	int range(int lo, int hi) {
		return lo + static_cast<int>(next() % static_cast<uint64_t>(hi - lo + 1));
	}
};

void check(bool cond, const std::string& msg) {
	if (!cond)
		throw std::runtime_error(msg);
}

bool floatBitsEqual(float a, float b) {
	uint32_t ua = 0;
	uint32_t ub = 0;
	std::memcpy(&ua, &a, sizeof(ua));
	std::memcpy(&ub, &b, sizeof(ub));
	return ua == ub;
}

class UniqueTempDir {
  public:
	explicit UniqueTempDir(const std::string& prefix) {
		const auto base = std::filesystem::temp_directory_path();
		std::random_device rd;
		const uint64_t tick = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
		SplitMix64 rng(tick ^ (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
		for (int attempt = 0; attempt < 64; ++attempt) {
			std::ostringstream name;
			name << prefix << "_" << std::hex << rng.next() << "_" << attempt;
			const auto candidate = base / name.str();
			std::error_code ec;
			if (std::filesystem::create_directory(candidate, ec) && !ec) {
				dir_ = candidate;
				owned_ = true;
				return;
			}
		}
		throw std::runtime_error("Failed to create unique temporary directory for " + prefix);
	}

	~UniqueTempDir() {
		if (owned_) {
			std::error_code ec;
			std::filesystem::remove_all(dir_, ec);
		}
	}

	UniqueTempDir(const UniqueTempDir&) = delete;
	UniqueTempDir& operator=(const UniqueTempDir&) = delete;

	const std::filesystem::path& path() const noexcept {
		return dir_;
	}

  private:
	std::filesystem::path dir_;
	bool owned_ = false;
};

template <int F> void writePacked10BitTable(std::ostream& out, const std::array<int16_t, F>* rows, size_t rowCount) {
	static_assert(F % 4 == 0);
	std::vector<unsigned char> buf(F / 4 * 5);
	for (size_t r = 0; r < rowCount; ++r) {
		unsigned char* p = buf.data();
		for (int i = 0; i < F; i += 4, p += 5) {
			uint64_t bits = 0;
			for (int j = 0; j < 4; ++j) {
				const uint64_t v = static_cast<uint64_t>(static_cast<int64_t>(rows[r][i + j])) & 1023ULL;
				bits |= v << (10 * j);
			}
			for (int b = 0; b < 5; ++b)
				p[b] = static_cast<unsigned char>((bits >> (8 * b)) & 0xFFu);
		}
		out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
	}
}

void writeLz4File(const std::filesystem::path& path, const std::string& raw) {
	std::string compressed(LZ4F_compressFrameBound(raw.size(), nullptr), '\0');
	const size_t sz = LZ4F_compressFrame(compressed.data(), compressed.size(), raw.data(), raw.size(), nullptr);
	check(!LZ4F_isError(sz), "LZ4F_compressFrame failed");
	compressed.resize(sz);
	std::ofstream out(path, std::ios::binary);
	out.write(compressed.data(), static_cast<std::streamsize>(compressed.size()));
	check(static_cast<bool>(out), "failed to write synthetic weight file");
}

template <int F>
std::unique_ptr<nnue::mix10::Weight<F>> makeSyntheticMix10Weight(bool isVQ, size_t codebookSize, uint64_t seed) {
	SplitMix64 rng(seed);
	auto w = std::make_unique<nnue::mix10::Weight<F>>();
	w->isVQ = isVQ;
	w->tableRows = isVQ ? codebookSize : static_cast<size_t>(nnue::ShapeNum);

	std::vector<uint16_t> boundaryRows;
	if (isVQ) {
		boundaryRows.push_back(0);
		if (codebookSize > 16383)
			boundaryRows.push_back(16383);
		if (codebookSize > 16384) {
			boundaryRows.push_back(16384);
			boundaryRows.push_back(32767);
			boundaryRows.push_back(32768);
			boundaryRows.push_back(static_cast<uint16_t>(codebookSize - 1));
		}
	}

	constexpr size_t ActiveRows = 256;
	for (int m = 0; m < 2; ++m) {
		w->mappingTable[m] = nnue::makeLargeAlignedArray<std::array<int16_t, F>>(w->tableRows, false);
		std::memset(w->mappingTable[m].get(), 0, w->tableRows * sizeof(std::array<int16_t, F>));
		const size_t fillRows = isVQ ? std::min(ActiveRows, w->tableRows) : w->tableRows;
		for (size_t r = 0; r < fillRows; ++r) {
			if (!isVQ && r > 120000 && (r & 15) != 0)
				continue;
			for (int c = 0; c < F; ++c)
				w->mappingTable[m][r][c] = static_cast<int16_t>(rng.range(-96, 96));
		}
		// Inject exact 10-bit signed extremes (-512 and +511) across all 4 packing lanes.
		for (int c = 0; c < 4; ++c) {
			w->mappingTable[m][0][c] = static_cast<int16_t>((c & 1) ? 511 : -512);
			w->mappingTable[m][1][c] = static_cast<int16_t>((c & 1) ? -512 : 511);
		}
		if (isVQ) {
			for (uint16_t br : boundaryRows) {
				for (int c = 0; c < F; ++c)
					w->mappingTable[m][br][c] = static_cast<int16_t>(rng.range(-96, 96));
				w->mappingTable[m][br][0] = -512;
				w->mappingTable[m][br][1] = 511;
			}
			w->mappingIndex[m] = std::make_unique<uint16_t[]>(nnue::ShapeNum);
			for (int s = 0; s < nnue::ShapeNum; ++s) {
				if (!boundaryRows.empty() && (s & 7) == 0) {
					w->mappingIndex[m][s] = boundaryRows[static_cast<size_t>((s >> 3) % boundaryRows.size())];
				} else {
					w->mappingIndex[m][s] = static_cast<uint16_t>(rng.next() % std::min(ActiveRows, w->tableRows));
				}
			}
		}
	}
	for (auto& tap : w->feature_dwconv_weight)
		for (auto& v : tap)
			v = static_cast<int16_t>(rng.range(-40, 40));
	for (auto& v : w->feature_dwconv_bias)
		v = static_cast<int16_t>(rng.range(-40, 40));

	auto fillFC = [&](auto& fc, int wLo, int wHi, int bLo, int bHi) {
		for (auto& v : fc.weight)
			v = static_cast<int8_t>(rng.range(wLo, wHi));
		for (auto& v : fc.bias)
			v = static_cast<int32_t>(rng.range(bLo, bHi));
	};
	auto fillF32 = [&](float* ptr, size_t n, float scale) {
		for (size_t i = 0; i < n; ++i)
			ptr[i] = static_cast<float>(rng.range(-25, 25)) * scale;
	};

	for (auto& b : w->buckets) {
		fillFC(b.policy_small_pwconv_weight_1, -24, 24, -200, 200);
		fillFC(b.policy_small_pwconv_weight_2, -24, 24, -200, 200);
		fillFC(b.policy_large_pwconv_weight_0, -24, 24, -200, 200);
		fillFC(b.policy_large_pwconv_weight_1, -24, 24, -200, 200);
		fillFC(b.policy_large_pwconv_weight_2, -24, 24, -200, 200);

		fillFC(b.value_small_l1, -24, 24, -200, 200);
		fillFC(b.value_small_l2, -24, 24, -200, 200);
		fillFC(b.value_small_l3, -24, 24, -200, 200);

		fillFC(b.value_gate, -24, 24, -200, 200);
		fillFC(b.value_corner, -24, 24, -200, 200);
		fillFC(b.value_edge, -24, 24, -200, 200);
		fillFC(b.value_center, -24, 24, -200, 200);
		fillFC(b.value_quad, -24, 24, -200, 200);

		fillFC(b.value_l1, -24, 24, -200, 200);
		fillFC(b.value_l2, -24, 24, -200, 200);
		fillFC(b.value_l3, -24, 24, -200, 200);

		// Keep synthetic policy output weights modest so logits stay well within
		// non-saturated move-ordering ranges ([-10, +10]) during Engine search tests.
		fillF32(b.policy_small_output_weight, nnue::mix10::PolicySOutDim, 1e-4f);
		fillF32(b.policy_large_output_weight, nnue::mix10::PolicyLOutDim, 1e-5f);
		b.policy_small_output_bias = static_cast<float>(rng.range(-10, 10)) * 0.05f;
		b.policy_large_output_bias = static_cast<float>(rng.range(-10, 10)) * 0.05f;
	}
	return w;
}

template <int F>
void serializeMix10Weight(const std::filesystem::path& path, const nnue::mix10::Weight<F>& w, uint32_t archHash,
						  uint32_t ruleMask, const std::string& desc = {}) {
	std::ostringstream out(std::ios::binary);
	const std::array<uint32_t, 5> header{
		nnue::WeightMagic, archHash, ruleMask, nnue::BoardSize15Bit, static_cast<uint32_t>(desc.size()),
	};
	out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
	if (!desc.empty())
		out.write(desc.data(), static_cast<std::streamsize>(desc.size()));
	for (int m = 0; m < 2; ++m)
		writePacked10BitTable<F>(out, w.mappingTable[m].get(), w.tableRows);
	if (w.isVQ) {
		for (int m = 0; m < 2; ++m) {
			out.write(reinterpret_cast<const char*>(w.mappingIndex[m].get()),
					  static_cast<std::streamsize>(nnue::ShapeNum * sizeof(uint16_t)));
		}
	}
	out.write(reinterpret_cast<const char*>(w.feature_dwconv_weight), sizeof(w.feature_dwconv_weight));
	out.write(reinterpret_cast<const char*>(w.feature_dwconv_bias), sizeof(w.feature_dwconv_bias));
	out.write(reinterpret_cast<const char*>(w.buckets), sizeof(w.buckets));
	writeLz4File(path, out.str());
}

template <int F>
std::unique_ptr<nnue::mix10::Weight<F>> writeSyntheticMix10File(const std::filesystem::path& path, uint32_t archHash,
																uint32_t ruleMask, bool isVQ, size_t codebookSize,
																uint64_t seed, const std::string& desc = {}) {
	auto w = makeSyntheticMix10Weight<F>(isVQ, codebookSize, seed);
	serializeMix10Weight<F>(path, *w, archHash, ruleMask, desc);
	return w;
}

// Independent scalar Mix10 evaluator running directly on an unserialized source Weight.
template <int F> struct ScalarMix10Ref {
	static constexpr int MaxVersions = nnue::BoardCells + 1;
	static constexpr int MaxInnerChanges = nnue::BoardCells + 41 * nnue::BoardCells;
	static constexpr int MaxOuterChanges = nnue::OuterCells + 105 * nnue::BoardCells;

	std::array<uint32_t, 4> indexTable[MaxInnerChanges];
	std::array<int16_t, F> mapSum[MaxInnerChanges];
	std::array<int16_t, nnue::mix10::FeatDWConvDim> mapConv[MaxOuterChanges];
	std::array<int16_t, nnue::mix10::FeatDWConvDim> deltaConv[nnue::OuterCells];
	nnue::mix10::ValueSumType<F> valSum[MaxVersions];
	uint16_t verInner[MaxVersions * nnue::BoardCells];
	uint16_t verOuter[MaxVersions * nnue::OuterCells];
	int innerCnt[MaxVersions];
	int outerCnt[MaxVersions];
	int ver = 0;

	void init(const nnue::mix10::Weight<F>& w) {
		ver = 0;
		innerCnt[0] = nnue::BoardCells;
		outerCnt[0] = nnue::OuterCells;
		for (int i = 0; i < nnue::BoardCells; ++i)
			verInner[i] = static_cast<uint16_t>(i);
		for (int i = 0; i < nnue::OuterCells; ++i)
			verOuter[i] = static_cast<uint16_t>(i);
		nnue::initEmptyLineIndexTable(indexTable);
		std::memset(deltaConv, 0, sizeof(deltaConv));
		ref::mix10AccumInit<F>(w, indexTable, mapSum, mapConv, valSum[0]);
	}

	void move(const nnue::mix10::Weight<F>& w, int pieceColor, int x, int y) {
		const int prevIn = ver * nnue::BoardCells;
		const int prevOut = ver * nnue::OuterCells;
		const int curIn = prevIn + nnue::BoardCells;
		const int curOut = prevOut + nnue::OuterCells;
		std::copy_n(verInner + prevIn, nnue::BoardCells, verInner + curIn);
		std::copy_n(verOuter + prevOut, nnue::OuterCells, verOuter + curOut);

		const int dP3 = pieceColor + 1;
		int newInner = innerCnt[ver];
		const int centerInnerIdx = nnue::BoardDim * y + x;
		const int centerOldIdx = verInner[curIn + centerInnerIdx];
		const int centerNewIdx = newInner++;
		uint32_t centerOldRow[4];
		uint32_t centerNewRow[4];
		indexTable[centerNewIdx] = indexTable[centerOldIdx];
		for (int dir = 0; dir < 4; ++dir) {
			const uint32_t oldShape = indexTable[centerOldIdx][dir];
			const uint32_t newShape = oldShape + dP3 * nnue::Power3[5];
			indexTable[centerNewIdx][dir] = newShape;
			const int m = dir / 2;
			centerOldRow[dir] = w.rowIndex(m, oldShape);
			centerNewRow[dir] = w.rowIndex(m, newShape);
		}
		verInner[curIn + centerInnerIdx] = static_cast<uint16_t>(centerNewIdx);

		nnue::mix10::OnePointChange changes[40];
		int changeCount = 0;
		for (int dist = -nnue::RayRadius; dist <= nnue::RayRadius; ++dist) {
			if (dist == 0)
				continue;
			for (int dir = 0; dir < 4; ++dir) {
				const int xi = x + dist * nnue::DX[dir];
				const int yi = y + dist * nnue::DY[dir];
				if (xi < 0 || xi >= nnue::BoardDim || yi < 0 || yi >= nnue::BoardDim)
					continue;
				const int innerIdx = nnue::BoardDim * yi + xi;
				const int oldIdx = verInner[curIn + innerIdx];
				const uint32_t oldShape = indexTable[oldIdx][dir];
				indexTable[newInner] = indexTable[oldIdx];
				const uint32_t newShape = indexTable[newInner][dir] =
					oldShape + dP3 * nnue::Power3[dist + nnue::RayRadius];
				const int m = dir / 2;
				verInner[curIn + innerIdx] = static_cast<uint16_t>(newInner);
				auto& c = changes[changeCount++];
				c.x = static_cast<int8_t>(xi);
				c.y = static_cast<int8_t>(yi);
				c.mappingIdx = static_cast<int16_t>(m);
				c.oldMapIdx = static_cast<int16_t>(oldIdx);
				c.newMapIdx = static_cast<int16_t>(newInner++);
				c.oldRowIdx = w.rowIndex(m, oldShape);
				c.newRowIdx = w.rowIndex(m, newShape);
			}
		}

		ref::mix10AccumApplyChanges<F>(w, x, y, centerOldIdx, centerNewIdx, centerOldRow, centerNewRow, changes,
									   changeCount, mapSum, deltaConv, valSum[ver], valSum[ver + 1]);
		const int newOuter = ref::mix10AccumCommitGroups<F>(centerInnerIdx, outerCnt[ver], verOuter + prevOut,
															verOuter + curOut, mapConv, deltaConv, valSum[ver + 1]);
		++ver;
		innerCnt[ver] = newInner;
		outerCnt[ver] = newOuter;
	}

	void undo() {
		--ver;
	}

	std::tuple<float, float, float> evalValue(const nnue::mix10::Weight<F>& w, nnue::EvalTier tier) {
		return tier == nnue::EvalTier::Small ? ref::mix10EvalValueSmall<F>(valSum[ver], w.buckets[0])
											 : ref::mix10EvalValueLarge<F>(valSum[ver], w.buckets[0]);
	}

	void evalPolicy(const nnue::mix10::Weight<F>& w, const int* cands, int count, float* scores, nnue::EvalTier tier) {
		const uint16_t* tbl = verOuter + ver * nnue::OuterCells;
		if (tier == nnue::EvalTier::Small)
			ref::mix10EvalPolicySmall<F>(valSum[ver], w.buckets[0], mapConv, tbl, cands, count, scores);
		else
			ref::mix10EvalPolicyLarge<F>(valSum[ver], w.buckets[0], mapConv, tbl, cands, count, scores);
	}
};

template <int F>
void verifyDecodedAndScalarParity(const std::filesystem::path& path, const nnue::mix10::Weight<F>& srcUnpre,
								  nnue::ArchKind expectedArch, uint32_t expectedRuleMask, const std::string& label) {
	auto loaded = nnue::loadModel(path.string().c_str(), expectedRuleMask & 0x1u ? 0x1u : expectedRuleMask, false);
	check(loaded.archKind == expectedArch, label + ": archKind mismatch");
	const auto& loadedW = *std::get<std::shared_ptr<const nnue::mix10::Weight<F>>>(loaded.weight);
	check(loadedW.isVQ == srcUnpre.isVQ && loadedW.tableRows == srcUnpre.tableRows,
		  label + ": tableRows/isVQ metadata mismatch");

	// Verify exact bit-for-bit decoding of 10-bit mapping tables, VQ indices, and DWConv tensors.
	for (int m = 0; m < 2; ++m) {
		check(std::memcmp(loadedW.mappingTable[m].get(), srcUnpre.mappingTable[m].get(),
						  srcUnpre.tableRows * sizeof(std::array<int16_t, F>)) == 0,
			  label + ": decoded 10-bit mappingTable mismatch");
		if (srcUnpre.isVQ) {
			check(std::memcmp(loadedW.mappingIndex[m].get(), srcUnpre.mappingIndex[m].get(),
							  nnue::ShapeNum * sizeof(uint16_t)) == 0,
				  label + ": decoded mappingIndex mismatch");
		}
	}
	check(std::memcmp(loadedW.feature_dwconv_weight, srcUnpre.feature_dwconv_weight,
					  sizeof(srcUnpre.feature_dwconv_weight)) == 0,
		  label + ": feature_dwconv_weight mismatch");
	check(std::memcmp(loadedW.feature_dwconv_bias, srcUnpre.feature_dwconv_bias,
					  sizeof(srcUnpre.feature_dwconv_bias)) == 0,
		  label + ": feature_dwconv_bias mismatch");

	// Build an independent scalar reference from the original unserialized source weight.
	auto refW = srcUnpre.clone(false);
	ref::preprocessMix10Weights<F>(*refW);
	auto refAcc = std::make_unique<ScalarMix10Ref<F>>();
	refAcc->init(*refW);
	auto actAcc = std::make_unique<nnue::mix10::Accumulator<F>>(loadedW);

	const std::array<int, 8> cands{0, 7 * 15 + 7, 7 * 15 + 6, 8 * 15 + 8, 14, 14 * 15, 14 * 15 + 14, 6 * 15 + 9};
	auto assertStateEqual = [&](const char* stage) {
		for (nnue::EvalTier tier : {nnue::EvalTier::Small, nnue::EvalTier::Large}) {
			const auto [rw, rl, rd] = refAcc->evalValue(*refW, tier);
			const auto [aw, al, ad] = actAcc->evaluateValue(loadedW, tier);
			check(floatBitsEqual(rw, aw) && floatBitsEqual(rl, al) && floatBitsEqual(rd, ad),
				  label + " (" + stage + "): value mismatch vs scalar oracle");
			std::array<float, 8> rp{}, ap{};
			refAcc->evalPolicy(*refW, cands.data(), static_cast<int>(cands.size()), rp.data(), tier);
			actAcc->evaluatePolicy(loadedW, cands.data(), static_cast<int>(cands.size()), ap.data(), tier);
			for (size_t i = 0; i < cands.size(); ++i) {
				check(floatBitsEqual(rp[i], ap[i]),
					  label + " (" + stage + "): policy mismatch vs scalar oracle at idx=" + std::to_string(i));
			}
		}
	};

	assertStateEqual("empty");
	refAcc->move(*refW, 0, 7, 7);
	actAcc->move(loadedW, 0, 7, 7);
	refAcc->move(*refW, 1, 7, 8);
	actAcc->move(loadedW, 1, 7, 8);
	assertStateEqual("2ply-branchA");

	refAcc->undo();
	actAcc->undo();
	refAcc->undo();
	actAcc->undo();
	assertStateEqual("undo-to-empty");

	refAcc->move(*refW, 0, 0, 0);
	actAcc->move(loadedW, 0, 0, 0);
	refAcc->move(*refW, 1, 14, 14);
	actAcc->move(loadedW, 1, 14, 14);
	assertStateEqual("2ply-rebranchB");
}

void testBinaryLoaderRulesAnd64kCoverage(const std::filesystem::path& tmpDir) {
	// 1. Mix10VQ-96f-16k round-trip (explicitly exercising legal max index 16383 + exact -512/+511 10-bit packing).
	const auto valid16kPath = tmpDir / "mix10vq_96f_16k_loader.bin.lz4";
	auto src16k = writeSyntheticMix10File<96>(valid16kPath, nnue::Mix10VQ_96_16kArchHash, 0x3u, true, 16384,
											  0x9616384ABCDEF01ULL, "mix10-test-desc");

	const auto hdr = nnue::inspectNetworkHeader(valid16kPath.string().c_str());
	check(hdr.archKind == nnue::ArchKind::Mix10VQ_96_16k, "inspectNetworkHeader archKind mismatch");
	check(hdr.archHash == nnue::Mix10VQ_96_16kArchHash, "inspectNetworkHeader archHash mismatch");
	check(hdr.ruleMask == 0x3u, "inspectNetworkHeader ruleMask mismatch");

	// Rule enforcement & fingerprint cache sharing across Freestyle (0x1) & Standard (0x2).
	auto loadedFree = nnue::loadModel(valid16kPath.string().c_str(), 0x1u, false);
	auto loadedStd = nnue::loadModel(valid16kPath.string().c_str(), 0x2u, false);
	check(nnue::weightIdentity(loadedFree.weight) == nnue::weightIdentity(loadedStd.weight),
		  "fingerprint cache must share identical Mix10VQ weight across rules");

	// Negative rule check: assert exact exception reason.
	bool rejectedRenju = false;
	try {
		(void)nnue::loadModel(valid16kPath.string().c_str(), 0x4u, false);
	} catch (const std::exception& e) {
		const std::string msg = e.what();
		check(msg.find("do not support rule 'renju'") != std::string::npos,
			  "unexpected rule rejection error message: " + msg);
		rejectedRenju = true;
	}
	check(rejectedRenju, "Mix10VQ loader must reject incompatible ruleMask");

	verifyDecodedAndScalarParity<96>(valid16kPath, *src16k, nnue::ArchKind::Mix10VQ_96_16k, 0x3u, "Mix10VQ-96f-16k");

	// Negative VQ bounds check: mutate ONLY mappingIndex[1][12345] from valid -> 16384 (first OOB index).
	src16k->mappingIndex[1][12345] = 16384;
	const auto badIndexPath = tmpDir / "mix10vq_96f_16k_oob.bin.lz4";
	serializeMix10Weight<96>(badIndexPath, *src16k, nnue::Mix10VQ_96_16kArchHash, 0x3u, "mix10-test-desc");
	bool rejectedOob = false;
	try {
		(void)nnue::loadModel(badIndexPath.string().c_str(), 0x1u, false);
	} catch (const std::exception& e) {
		const std::string msg = e.what();
		check(msg.find("mapping_index entry exceeds codebook size") != std::string::npos,
			  "unexpected OOB rejection error message: " + msg);
		rejectedOob = true;
	}
	check(rejectedOob, "Mix10VQ loader must reject out-of-bounds mapping_index 16384 for 16K codebook");

	// 2. 64K VQ architectures (Mix10VQ-64f-64k and Mix10VQ-96f-64k) with active high indices
	//    0, 16383, 16384, 32767, 32768, and 65535 verified against unpreprocessed scalar oracle.
	const auto vq64_64kPath = tmpDir / "mix10vq_64f_64k.bin.lz4";
	auto src64_64k = writeSyntheticMix10File<64>(vq64_64kPath, nnue::Mix10VQ_64_64kArchHash, 0x1u, true, 65536,
												 0x6465536AAAABBBBULL);
	verifyDecodedAndScalarParity<64>(vq64_64kPath, *src64_64k, nnue::ArchKind::Mix10VQ_64_64k, 0x1u, "Mix10VQ-64f-64k");

	const auto vq96_64kPath = tmpDir / "mix10vq_96f_64k.bin.lz4";
	auto src96_64k = writeSyntheticMix10File<96>(vq96_64kPath, nnue::Mix10VQ_96_64kArchHash, 0x1u, true, 65536,
												 0x9665536CCCCDDDDULL);
	verifyDecodedAndScalarParity<96>(vq96_64kPath, *src96_64k, nnue::ArchKind::Mix10VQ_96_64k, 0x1u, "Mix10VQ-96f-64k");
}

Square runDepthSearch(Engine& engine, const std::vector<Square>& moves, int depth) {
	engine.search_clear();
	engine.set_options("Threads", 1);
	engine.set_options("max_memory", 16ULL * 1024ULL * 1024ULL);
	engine.set_options("MultiPV", 1);
	engine.set_options("timeout_turn", 0);
	engine.set_options("nodes_limit", 0);
	engine.set_options("depth_limit", static_cast<size_t>(depth));

	std::mutex m;
	Square best = Square::NONE;
	engine.set_on_update_no_moves([](const InfoShort&) {});
	engine.set_on_iter([](const InfoIteration&) {});
	engine.set_on_update_full([](const InfoFull&) {});
	engine.set_on_bestmove([&](const std::vector<RootMove>& rootMoves) {
		std::lock_guard<std::mutex> lock(m);
		if (!rootMoves.empty() && !rootMoves.front().pv.empty())
			best = rootMoves.front().pv.front();
	});
	engine.go(RULE_BOARD_SIZE, moves);
	engine.wait_for_search_finished();
	return best;
}

void testMix10FreestyleStandardAndEngine(const std::filesystem::path& tmpDir) {
	const auto weightPath = tmpDir / "mix10vq_96f_free_std.bin.lz4";
	(void)writeSyntheticMix10File<96>(weightPath, nnue::Mix10VQ_96_16kArchHash, 0x3u, true, 16384, 0x10960011223344ULL);

	const Nnue::ScopedState guard;
	std::string error;
	check(!Nnue::load(weightPath.string(), error, Rule::Renju), "Freestyle+Standard weight must be rejected for Renju");
	check(error.find("do not support rule 'renju'") != std::string::npos,
		  "unexpected Nnue::load rule rejection error: " + error);
	check(Nnue::load(weightPath.string(), error, Rule::Freestyle), "load Mix10VQ-96f failed: " + error);
	check(Nnue::enabled(), "Nnue must be enabled");
	check(!Nnue::isDualWeight(), "single weight must not report dual weight");
	check(Nnue::arch() == "Mix10VQ-96f-16k", "unexpected arch: " + Nnue::arch());
	check(Nnue::supportsRule(Rule::Freestyle) && Nnue::supportsRule(Rule::Standard) && !Nnue::supportsRule(Rule::Renju),
		  "rule mask mismatch on Mix10VQ-96f");

	Position pos(RULE_BOARD_SIZE, false, Rule::Freestyle);
	const std::vector<Square> opening{Square(7, 7), Square(7, 8), Square(8, 7), Square(6, 7), Square(8, 8)};
	for (Square sq : opening)
		pos.make_move(sq);

	float wdlLarge[3]{};
	float wdlSmall[3]{};
	const int cpLarge = Nnue::evaluate(pos, wdlLarge, Nnue::EvalTier::Large);
	const int cpSmall = Nnue::evaluate(pos, wdlSmall, Nnue::EvalTier::Small);
	check(std::abs(wdlLarge[0] + wdlLarge[1] + wdlLarge[2] - 1.0f) < 1e-4f, "Large WDL must sum to 1");
	check(std::abs(wdlSmall[0] + wdlSmall[1] + wdlSmall[2] - 1.0f) < 1e-4f, "Small WDL must sum to 1");
	check(cpLarge != cpSmall || !floatBitsEqual(wdlLarge[0], wdlSmall[0]),
		  "Small and Large Mix10 heads must evaluate distinct parameters");

	const std::array<Square, 6> cands{
		Square(6, 6), Square(9, 9), Square(7, 6), Square(8, 6), Square(0, 0), Square(14, 14),
	};
	std::array<float, 6> polLarge{};
	std::array<float, 6> polSmall{};
	check(
		Nnue::evaluatePolicy(pos, cands.data(), static_cast<int>(cands.size()), polLarge.data(), Nnue::EvalTier::Large),
		"evaluatePolicy Large failed");
	check(
		Nnue::evaluatePolicy(pos, cands.data(), static_cast<int>(cands.size()), polSmall.data(), Nnue::EvalTier::Small),
		"evaluatePolicy Small failed");
	bool policyDiffers = false;
	std::set<int> scaledPolicyBonuses;
	for (size_t i = 0; i < cands.size(); ++i) {
		check(std::isfinite(polLarge[i]) && std::isfinite(polSmall[i]), "policy logit must be finite");
		const int scaled = static_cast<int>(polLarge[i] * 64.0f);
		check(std::abs(scaled) < 20000,
			  "synthetic Mix10 policy bonus unexpectedly saturated: " + std::to_string(scaled));
		scaledPolicyBonuses.insert(scaled);
		if (!floatBitsEqual(polLarge[i], polSmall[i]))
			policyDiffers = true;
	}
	check(policyDiffers, "Small and Large Mix10 policy heads must differ");
	check(scaledPolicyBonuses.size() >= 2, "Mix10 policy logits must produce distinct non-saturated move bonuses");

	// Verify HugePages toggling clones Mix10 weights cleanly without altering outputs.
	Nnue::setHugePages(Nnue::HugePageMode::Off);
	Nnue::setHugePages(Nnue::HugePageMode::On);
	Nnue::setHugePages(Nnue::HugePageMode::Auto);
	float wdlAfterHp[3]{};
	std::array<float, 6> polAfterHp{};
	const int cpAfterHp = Nnue::evaluate(pos, wdlAfterHp, Nnue::EvalTier::Large);
	check(cpAfterHp == cpLarge && floatBitsEqual(wdlAfterHp[0], wdlLarge[0]),
		  "HugePages clone altered Mix10 value evaluation");
	check(Nnue::evaluatePolicy(pos, cands.data(), static_cast<int>(cands.size()), polAfterHp.data(),
							   Nnue::EvalTier::Large),
		  "evaluatePolicy after HugePages clone failed");
	for (size_t i = 0; i < cands.size(); ++i)
		check(floatBitsEqual(polAfterHp[i], polLarge[i]), "HugePages clone altered Mix10 policy evaluation");

	// End-to-end Engine search under both Freestyle and Standard rules with active non-saturated NNUE policy.
	Engine engine(16ULL * 1024ULL * 1024ULL);
	engine.set_options("NNUEPolicyWeight", 64);
	engine.set_options("NNUEPolicyMinDepth", 2);
	for (Rule rule : {Rule::Freestyle, Rule::Standard}) {
		check(engine.set_rule(rule, error), "set_rule failed: " + error);
		const Square bm = runDepthSearch(engine, opening, 4);
		check(bm != Square::NONE, "Engine search with Mix10VQ-96f returned NONE");
		Position verifyPos(RULE_BOARD_SIZE, false, rule);
		for (Square sq : opening)
			verifyPos.make_move(sq);
		check(verifyPos.isLegalMove(bm), "Engine search with Mix10VQ-96f returned illegal move");
	}
}

void testMix10RenjuDualWeightAndScopedState(const std::filesystem::path& tmpDir) {
	const auto blackPath = tmpDir / "mix10vq_64f_renju_black.bin.lz4";
	const auto whitePath = tmpDir / "mix10vq_64f_renju_white.bin.lz4";
	const auto densePath = tmpDir / "mix10_64f_free.bin.lz4";
	(void)writeSyntheticMix10File<64>(blackPath, nnue::Mix10VQ_64_16kArchHash, 0x4u, true, 16384, 0x64BB00001111ULL);
	(void)writeSyntheticMix10File<64>(whitePath, nnue::Mix10VQ_64_16kArchHash, 0x4u, true, 16384, 0x64AA00002222ULL);
	auto srcDense = writeSyntheticMix10File<64>(densePath, nnue::Mix10_64ArchHash, 0x1u, false, 0, 0x64CC00003333ULL);

	const Nnue::ScopedState outerGuard;
	std::string error;
	check(Nnue::loadPair(blackPath.string(), whitePath.string(), error, Rule::Renju),
		  "loadPair Renju Mix10VQ-64f failed: " + error);
	check(Nnue::enabled() && Nnue::isDualWeight(), "Renju dual Mix10VQ-64f must report dual weight");
	check(Nnue::arch() == "Mix10VQ-64f-16k", "unexpected dual arch: " + Nnue::arch());
	check(Nnue::supportsRule(Rule::Renju) && !Nnue::supportsRule(Rule::Freestyle),
		  "Renju weight must only support Renju");

	Position blackTurn(RULE_BOARD_SIZE, false, Rule::Renju);
	blackTurn.make_move(Square(7, 7));
	blackTurn.make_move(Square(7, 8));
	Position whiteTurn = blackTurn;
	whiteTurn.make_move(Square(8, 7));

	float wdlBlackPair[3]{};
	float wdlWhitePair[3]{};
	const int cpBlackPair = Nnue::evaluate(blackTurn, wdlBlackPair);
	const int cpWhitePair = Nnue::evaluate(whiteTurn, wdlWhitePair);

	// Verify perspective routing: Black-to-move uses blackPath, White-to-move uses whitePath.
	{
		const Nnue::ScopedState innerGuard;
		check(Nnue::load(blackPath.string(), error, Rule::Renju), error);
		float wdlSingleB[3]{};
		check(Nnue::evaluate(blackTurn, wdlSingleB) == cpBlackPair && floatBitsEqual(wdlSingleB[0], wdlBlackPair[0]),
			  "Renju dual-weight P1 turn did not use Black weight");

		check(Nnue::load(whitePath.string(), error, Rule::Renju), error);
		float wdlSingleW[3]{};
		check(Nnue::evaluate(whiteTurn, wdlSingleW) == cpWhitePair && floatBitsEqual(wdlSingleW[0], wdlWhitePair[0]),
			  "Renju dual-weight P2 turn did not use White weight");

		// Verify uncompressed non-VQ Mix10-64f round-trip against scalar oracle and Nnue::load.
		verifyDecodedAndScalarParity<64>(densePath, *srcDense, nnue::ArchKind::Mix10_64, 0x1u, "Mix10-64f-dense");
		check(Nnue::load(densePath.string(), error, Rule::Freestyle), "load Mix10-64f failed: " + error);
		check(Nnue::arch() == "Mix10-64f", "unexpected non-VQ arch: " + Nnue::arch());
		Position freePos(RULE_BOARD_SIZE, false, Rule::Freestyle);
		freePos.make_move(Square(7, 7));
		float wdlDense[3]{};
		(void)Nnue::evaluate(freePos, wdlDense);
		check(std::abs(wdlDense[0] + wdlDense[1] + wdlDense[2] - 1.0f) < 1e-4f, "Mix10-64f WDL invalid");
		Nnue::unload();
		check(!Nnue::enabled() && Nnue::arch() == "none", "unload failed");
	}

	// ScopedState must restore the dual-weight Renju Mix10VQ-64f state cleanly.
	check(Nnue::enabled() && Nnue::isDualWeight() && Nnue::arch() == "Mix10VQ-64f-16k",
		  "ScopedState failed to restore dual-weight Mix10VQ-64f");
	float wdlRestored[3]{};
	check(Nnue::evaluate(whiteTurn, wdlRestored) == cpWhitePair && floatBitsEqual(wdlRestored[0], wdlWhitePair[0]),
		  "ScopedState restoration altered Mix10 evaluation");

	// unloadIfIncompatible must drop Renju weights when switching to Freestyle.
	check(Nnue::unloadIfIncompatible(Rule::Freestyle), "unloadIfIncompatible should unload Renju weights");
	check(!Nnue::enabled() && Nnue::arch() == "none", "weights should be unloaded after rule mismatch");
}

} // namespace

int main() {
	try {
		const UniqueTempDir tmpDir("momoku_nnue_model_tests");
		testBinaryLoaderRulesAnd64kCoverage(tmpDir.path());
		testMix10FreestyleStandardAndEngine(tmpDir.path());
		testMix10RenjuDualWeightAndScopedState(tmpDir.path());
		std::cout << "[  PASSED  ] multi-model and multi-rule NNUE verification (" << Nnue::isa() << ")\n";
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "[  FAILED  ] " << e.what() << '\n';
		return 1;
	}
}
