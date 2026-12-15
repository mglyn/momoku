// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// High-level multi-model / multi-rule NNUE integration tests:
// verifies Nnue::load, Nnue::loadPair (Renju dual-weight), Nnue::arch(),
// EvalTier::Small vs Large, HugePages cloning, ScopedState restoration,
// unloadIfIncompatible, and full Engine search with synthetic Mix10 / Mix10VQ weights.

#include "engine.h"
#include "misc.h"
#include "nnue.h"
#include "nnue/mix10/network.h"
#include "nnue/model.h"
#include "position.h"

#include <lz4frame.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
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
void writeSyntheticMix10File(const std::filesystem::path& path, uint32_t archHash, uint32_t ruleMask, bool isVQ,
							 size_t codebookSize, uint64_t seed) {
	SplitMix64 rng(seed);
	auto w = std::make_unique<nnue::mix10::Weight<F>>();
	w->isVQ = isVQ;
	w->tableRows = isVQ ? codebookSize : static_cast<size_t>(nnue::ShapeNum);

	for (int m = 0; m < 2; ++m) {
		w->mappingTable[m] = nnue::makeLargeAlignedArray<std::array<int16_t, F>>(w->tableRows, false);
		for (size_t r = 0; r < w->tableRows; ++r) {
			for (int c = 0; c < F; ++c)
				w->mappingTable[m][r][c] = static_cast<int16_t>(rng.range(-96, 96));
		}
	}
	if (isVQ) {
		for (int m = 0; m < 2; ++m) {
			w->mappingIndex[m] = std::make_unique<uint16_t[]>(nnue::ShapeNum);
			for (int s = 0; s < nnue::ShapeNum; ++s)
				w->mappingIndex[m][s] = static_cast<uint16_t>(rng.next() % w->tableRows);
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
	auto fillF32 = [&](float* ptr, size_t n) {
		for (size_t i = 0; i < n; ++i)
			ptr[i] = static_cast<float>(rng.range(-25, 25)) * 0.01f;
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

		fillF32(b.policy_small_output_weight, nnue::mix10::PolicySOutDim);
		fillF32(b.policy_large_output_weight, nnue::mix10::PolicyLOutDim);
		b.policy_small_output_bias = static_cast<float>(rng.range(-10, 10)) * 0.05f;
		b.policy_large_output_bias = static_cast<float>(rng.range(-10, 10)) * 0.05f;
	}

	std::ostringstream out(std::ios::binary);
	const std::array<uint32_t, 5> header{
		nnue::WeightMagic, archHash, ruleMask, nnue::BoardSize15Bit, 0u,
	};
	out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
	for (int m = 0; m < 2; ++m)
		writePacked10BitTable<F>(out, w->mappingTable[m].get(), w->tableRows);
	if (isVQ) {
		for (int m = 0; m < 2; ++m) {
			out.write(reinterpret_cast<const char*>(w->mappingIndex[m].get()),
					  static_cast<std::streamsize>(nnue::ShapeNum * sizeof(uint16_t)));
		}
	}
	out.write(reinterpret_cast<const char*>(w->feature_dwconv_weight), sizeof(w->feature_dwconv_weight));
	out.write(reinterpret_cast<const char*>(w->feature_dwconv_bias), sizeof(w->feature_dwconv_bias));
	out.write(reinterpret_cast<const char*>(w->buckets), sizeof(w->buckets));
	writeLz4File(path, out.str());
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
	writeSyntheticMix10File<96>(weightPath, nnue::Mix10VQ_96_16kArchHash, 0x3u, true, 16384, 0x10960011223344ULL);

	const Nnue::ScopedState guard;
	std::string error;
	check(!Nnue::load(weightPath.string(), error, Rule::Renju), "Freestyle+Standard weight must be rejected for Renju");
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

	const std::array<Square, 6> cands{Square(6, 6), Square(9, 9), Square(7, 6),
									  Square(8, 6), Square(0, 0), Square(14, 14)};
	std::array<float, 6> polLarge{};
	std::array<float, 6> polSmall{};
	check(
		Nnue::evaluatePolicy(pos, cands.data(), static_cast<int>(cands.size()), polLarge.data(), Nnue::EvalTier::Large),
		"evaluatePolicy Large failed");
	check(
		Nnue::evaluatePolicy(pos, cands.data(), static_cast<int>(cands.size()), polSmall.data(), Nnue::EvalTier::Small),
		"evaluatePolicy Small failed");
	bool policyDiffers = false;
	for (size_t i = 0; i < cands.size(); ++i) {
		check(std::isfinite(polLarge[i]) && std::isfinite(polSmall[i]), "policy logit must be finite");
		if (!floatBitsEqual(polLarge[i], polSmall[i]))
			policyDiffers = true;
	}
	check(policyDiffers, "Small and Large Mix10 policy heads must differ");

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

	// End-to-end Engine search under both Freestyle and Standard rules with NNUE policy enabled.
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
	writeSyntheticMix10File<64>(blackPath, nnue::Mix10VQ_64_16kArchHash, 0x4u, true, 16384, 0x64BB00001111ULL);
	writeSyntheticMix10File<64>(whitePath, nnue::Mix10VQ_64_16kArchHash, 0x4u, true, 16384, 0x64AA00002222ULL);
	writeSyntheticMix10File<64>(densePath, nnue::Mix10_64ArchHash, 0x1u, false, 0, 0x64CC00003333ULL);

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

		// Also verify uncompressed non-VQ Mix10-64f loads and evaluates cleanly.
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
	const auto tmpDir = std::filesystem::temp_directory_path() / "momoku_nnue_model_tests";
	std::filesystem::create_directories(tmpDir);
	struct Cleanup {
		std::filesystem::path dir;
		~Cleanup() {
			std::error_code ec;
			std::filesystem::remove_all(dir, ec);
		}
	} cleanup{tmpDir};

	try {
		testMix10FreestyleStandardAndEngine(tmpDir);
		testMix10RenjuDualWeightAndScopedState(tmpDir);
		std::cout << "[  PASSED  ] multi-model and multi-rule NNUE verification (" << Nnue::isa() << ")\n";
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "[  FAILED  ] " << e.what() << '\n';
		return 1;
	}
}
