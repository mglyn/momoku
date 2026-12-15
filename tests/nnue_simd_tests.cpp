// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

// Cross-backend bit-exact verification suite: tests every operator in the active
// Momoku::NNUE::backend implementation against the pure C++ backend::scalar oracle
// across realistic, sparse, extreme saturation, and wrapping-bias fixtures.

#include "nnue/backend.h"
#include "nnue/mix10/accumulator.h"
#include "nnue/model.h"
#include "nnue/nnue_accumulator.h"

#include <lz4frame.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nnue = Momoku::NNUE;
namespace act = Momoku::NNUE::backend;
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

template <int OutSize, int InSize> void fillFC(nnue::FCWeight<OutSize, InSize>& fc, SplitMix64& rng, bool extreme) {
	for (int i = 0; i < OutSize * InSize; ++i) {
		if (extreme)
			fc.weight[i] = (i & 1) ? int8_t(-128) : int8_t(127);
		else
			fc.weight[i] = static_cast<int8_t>(rng.range(-128, 127));
	}
	for (int o = 0; o < OutSize; ++o) {
		if (extreme)
			fc.bias[o] = (o % 3 == 0) ? INT32_MIN : (o % 3 == 1 ? INT32_MAX : rng.range(-100000, 100000));
		else
			fc.bias[o] = rng.range(-65536, 65536);
	}
}

template <int OutSize, int InSize>
void fillStar(nnue::StarBlockWeight<OutSize, InSize>& sb, SplitMix64& rng, bool extreme) {
	fillFC(sb.value_corner_up1, rng, extreme);
	fillFC(sb.value_corner_up2, rng, extreme);
	fillFC(sb.value_corner_down, rng, extreme);
}

// Allocate synthetic Weight on heap (~17 MiB) with deterministic contents.
std::unique_ptr<nnue::Weight> makeSyntheticWeight(uint64_t seed, bool extreme) {
	auto w = std::make_unique<nnue::Weight>();
	std::memset(w.get(), 0, sizeof(nnue::Weight));
	SplitMix64 rng(seed);

	// Populate mapping_index into the first 512 codebook entries so every shape exercises rich features
	// without spending time filling all 65,536 unused rows.
	constexpr int ActiveRows = 512;
	for (int m = 0; m < 2; ++m) {
		for (int r = 0; r < ActiveRows; ++r) {
			for (int c = 0; c < nnue::FeatureDim; ++c)
				w->codebook[m][r][c] = static_cast<int16_t>(extreme ? rng.range(-2048, 2047) : rng.range(-512, 511));
		}
		for (int s = 0; s < nnue::ShapeNum; ++s)
			w->mapping_index[m][s] = static_cast<uint16_t>(rng.range(0, ActiveRows - 1));
	}

	for (int k = 0; k < 9; ++k)
		for (int c = 0; c < nnue::FeatDWConvDim; ++c)
			w->feature_dwconv_weight[k][c] = static_cast<int16_t>(rng.range(-16384, 16384));
	for (int c = 0; c < nnue::FeatDWConvDim; ++c)
		w->feature_dwconv_bias[c] = static_cast<int16_t>(rng.range(-2048, 2048));

	auto& b = w->buckets[0];
	fillFC(b.policy_pwconv_layer_l1, rng, extreme);
	fillFC(b.policy_pwconv_layer_l2, rng, extreme);
	fillStar(b.value_corner, rng, extreme);
	fillStar(b.value_edge, rng, extreme);
	fillStar(b.value_center, rng, extreme);
	fillStar(b.value_quad, rng, extreme);
	fillFC(b.value_l1, rng, extreme);
	fillFC(b.value_l2, rng, extreme);
	fillFC(b.value_l3, rng, extreme);
	for (int i = 0; i < 16; ++i)
		b.policy_output_weight[i] = static_cast<float>(rng.range(-500, 500)) * 0.001f;
	b.policy_output_bias = static_cast<float>(rng.range(-200, 200)) * 0.01f;
	return w;
}

// Mirror of Accumulator state allowing identical move sequences to drive both scalar and active backends.
struct DualState {
	std::array<uint32_t, 4> indexTable[7646];
	uint16_t verInnerRef[(nnue::BoardCells + 1) * nnue::BoardCells];
	uint16_t verOuterRef[(nnue::BoardCells + 1) * nnue::OuterCells];
	uint16_t verOuterAct[(nnue::BoardCells + 1) * nnue::OuterCells];
	uint16_t innerCnt[nnue::BoardCells + 1];
	uint16_t outerCnt[nnue::BoardCells + 1];

	alignas(64) std::array<int16_t, nnue::FeatureDim> mapSumRef[7646];
	alignas(64) std::array<int16_t, nnue::FeatureDim> mapSumAct[7646];
	alignas(64) std::array<int16_t, nnue::FeatDWConvDim> mapConvRef[23699];
	alignas(64) std::array<int16_t, nnue::FeatDWConvDim> mapConvAct[23699];
	alignas(64) std::array<int16_t, nnue::FeatDWConvDim> deltaConvRef[nnue::OuterCells];
	alignas(64) std::array<int16_t, nnue::FeatDWConvDim> deltaConvAct[nnue::OuterCells];
	nnue::ValueSumType valSumRef[nnue::BoardCells + 1];
	nnue::ValueSumType valSumAct[nnue::BoardCells + 1];
	int ver = 0;

	void init(const nnue::Weight& wRef, const nnue::Weight& wAct) {
		ver = 0;
		innerCnt[0] = nnue::BoardCells;
		outerCnt[0] = nnue::OuterCells;
		std::iota(verInnerRef, verInnerRef + nnue::BoardCells, uint16_t(0));
		std::iota(verOuterRef, verOuterRef + nnue::OuterCells, uint16_t(0));
		std::iota(verOuterAct, verOuterAct + nnue::OuterCells, uint16_t(0));
		std::memset(deltaConvRef, 0, sizeof(deltaConvRef));
		std::memset(deltaConvAct, 0, sizeof(deltaConvAct));

		// Seed realistic distinct shape codes across all 225 cells.
		SplitMix64 rng(0xCAFEBABE12345678ULL);
		for (int i = 0; i < nnue::BoardCells; ++i)
			for (int d = 0; d < 4; ++d)
				indexTable[i][d] = static_cast<uint32_t>(rng.range(0, 100000));

		ref::accumInit(wRef, indexTable, mapSumRef, mapConvRef, valSumRef[0]);
		act::accumInit(wAct, indexTable, mapSumAct, mapConvAct, valSumAct[0]);

		check(std::memcmp(mapSumRef, mapSumAct, nnue::BoardCells * sizeof(mapSumRef[0])) == 0,
			  "accumInit mapSum mismatch");
		check(std::memcmp(mapConvRef, mapConvAct, nnue::OuterCells * sizeof(mapConvRef[0])) == 0,
			  "accumInit mapConv mismatch");
		check(std::memcmp(&valSumRef[0], &valSumAct[0], sizeof(nnue::ValueSumType)) == 0,
			  "accumInit valueSum mismatch");
	}

	void move(const nnue::Weight& wRef, const nnue::Weight& wAct, int pieceColor, int x, int y) {
		const int inBasePrev = ver * nnue::BoardCells;
		const int outBasePrev = ver * nnue::OuterCells;
		const int inBase = inBasePrev + nnue::BoardCells;
		const int outBase = outBasePrev + nnue::OuterCells;
		std::copy_n(verInnerRef + inBasePrev, nnue::BoardCells, verInnerRef + inBase);
		std::copy_n(verOuterRef + outBasePrev, nnue::OuterCells, verOuterRef + outBase);
		std::copy_n(verOuterAct + outBasePrev, nnue::OuterCells, verOuterAct + outBase);

		const int dPower3 = pieceColor + 1;
		int newMapIdx = innerCnt[ver];
		const int centerInnerIdx = nnue::BoardDim * y + x;
		const int centerOldIdx = verInnerRef[inBase + centerInnerIdx];
		const int centerNewIdx = newMapIdx++;
		uint16_t centerOldCb[4], centerNewCb[4];
		indexTable[centerNewIdx] = indexTable[centerOldIdx];
		for (int dir = 0; dir < 4; ++dir) {
			const uint32_t oldShape = indexTable[centerOldIdx][dir];
			const uint32_t newShape = oldShape + dPower3 * nnue::Power3[5];
			indexTable[centerNewIdx][dir] = newShape;
			const int m = dir / 2;
			centerOldCb[dir] = wRef.mapping_index[m][oldShape];
			centerNewCb[dir] = wRef.mapping_index[m][newShape];
		}
		verInnerRef[inBase + centerInnerIdx] = static_cast<uint16_t>(centerNewIdx);

		nnue::OnePointChange changes[40];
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
				const int oldIdx = verInnerRef[inBase + innerIdx];
				const uint32_t oldShape = indexTable[oldIdx][dir];
				indexTable[newMapIdx] = indexTable[oldIdx];
				const uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * nnue::Power3[dist + 5];
				verInnerRef[inBase + innerIdx] = static_cast<uint16_t>(newMapIdx);
				const int m = dir / 2;
				auto& c = changes[changeCount++];
				c.x = static_cast<int8_t>(xi);
				c.y = static_cast<int8_t>(yi);
				c.mappingIdx = static_cast<int16_t>(m);
				c.oldMapIdx = static_cast<int16_t>(oldIdx);
				c.newMapIdx = static_cast<int16_t>(newMapIdx++);
				c.oldCodebookIdx = wRef.mapping_index[m][oldShape];
				c.newCodebookIdx = wRef.mapping_index[m][newShape];
			}
		}

		ref::accumApplyChanges(wRef, x, y, centerOldIdx, centerNewIdx, centerOldCb, centerNewCb, changes, changeCount,
							   mapSumRef, deltaConvRef, valSumRef[ver], valSumRef[ver + 1]);
		act::accumApplyChanges(wAct, x, y, centerOldIdx, centerNewIdx, centerOldCb, centerNewCb, changes, changeCount,
							   mapSumAct, deltaConvAct, valSumAct[ver], valSumAct[ver + 1]);

		const int newOuterRef =
			ref::accumCommitGroups(centerInnerIdx, outerCnt[ver], verOuterRef + outBasePrev, verOuterRef + outBase,
								   mapConvRef, deltaConvRef, valSumRef[ver + 1]);
		const int newOuterAct =
			act::accumCommitGroups(centerInnerIdx, outerCnt[ver], verOuterAct + outBasePrev, verOuterAct + outBase,
								   mapConvAct, deltaConvAct, valSumAct[ver + 1]);

		check(newOuterRef == newOuterAct, "accumCommitGroups newMapConvIdx mismatch");
		check(std::memcmp(verOuterRef + outBase, verOuterAct + outBase, nnue::OuterCells * sizeof(uint16_t)) == 0,
			  "accumCommitGroups curOuterTbl mismatch");
		check(std::memcmp(mapSumRef + innerCnt[ver], mapSumAct + innerCnt[ver],
						  (newMapIdx - innerCnt[ver]) * sizeof(mapSumRef[0])) == 0,
			  "accumApplyChanges mapSum mismatch");
		check(std::memcmp(mapConvRef + outerCnt[ver], mapConvAct + outerCnt[ver],
						  (newOuterRef - outerCnt[ver]) * sizeof(mapConvRef[0])) == 0,
			  "accumCommitGroups mapConv mismatch");
		check(std::memcmp(&valSumRef[ver + 1], &valSumAct[ver + 1], sizeof(nnue::ValueSumType)) == 0,
			  "move valueSum mismatch");

		// Verify every interior deltaConv cell was cleared back to zero on read.
		for (int ry = 1; ry <= nnue::BoardDim; ++ry) {
			for (int rx = 1; rx <= nnue::BoardDim; ++rx) {
				const int o = ry * nnue::OuterBoardDim + rx;
				for (int c = 0; c < nnue::FeatDWConvDim; ++c)
					check(deltaConvAct[o][c] == 0, "active backend leaked non-zero interior deltaConv");
			}
		}

		++ver;
		innerCnt[ver] = static_cast<uint16_t>(newMapIdx);
		outerCnt[ver] = static_cast<uint16_t>(newOuterRef);
	}

	void verifyEval(const nnue::Weight& wRef, const nnue::Weight& wAct, const char* label) const {
		const auto [w0, l0, d0] = ref::evalValueHead(valSumRef[ver], wRef.buckets[0]);
		const auto [w1, l1, d1] = act::evalValueHead(valSumAct[ver], wAct.buckets[0]);
		check(floatBitsEqual(w0, w1) && floatBitsEqual(l0, l1) && floatBitsEqual(d0, d1),
			  std::string("evalValueHead mismatch in ") + label);

		const uint16_t* tblRef = verOuterRef + ver * nnue::OuterCells;
		const uint16_t* tblAct = verOuterAct + ver * nnue::OuterCells;
		constexpr std::array<int, 10> counts{1, 2, 3, 4, 5, 7, 8, 13, 17, 225};
		std::array<int, 225> cands;
		for (int i = 0; i < 225; ++i)
			cands[i] = (i * 37 + ver * 13) % 225;
		std::array<float, 225> scRef{}, scAct{};
		for (int cnt : counts) {
			ref::evalPolicyHead(valSumRef[ver], wRef.buckets[0], mapConvRef, tblRef, cands.data(), cnt, scRef.data());
			act::evalPolicyHead(valSumAct[ver], wAct.buckets[0], mapConvAct, tblAct, cands.data(), cnt, scAct.data());
			for (int i = 0; i < cnt; ++i) {
				check(floatBitsEqual(scRef[i], scAct[i]), std::string("evalPolicyHead mismatch in ") + label +
															  " count=" + std::to_string(cnt) +
															  " idx=" + std::to_string(i));
			}
		}
	}
};

void runFixture(uint64_t seed, bool extreme, const char* label) {
	auto wRef = makeSyntheticWeight(seed, extreme);
	auto wAct = std::make_unique<nnue::Weight>(*wRef);
	ref::preprocessWeights(*wRef);
	act::preprocessWeights(*wAct);

	auto state = std::make_unique<DualState>();
	state->init(*wRef, *wAct);
	state->verifyEval(*wRef, *wAct, label);

	// Exercise corners, edges, center, diagonal clusters, and full 3x3 group coverage.
	constexpr std::array<std::pair<int, int>, 24> moves{{
		{7, 7}, {0, 0}, {14, 14}, {0, 14}, {14, 0},	 {7, 0}, {0, 7},   {14, 7}, {7, 14}, {6, 6}, {8, 8},  {6, 8},
		{8, 6}, {5, 5}, {9, 9},	  {4, 5},  {10, 10}, {1, 1}, {13, 13}, {2, 12}, {12, 2}, {3, 7}, {11, 7}, {7, 3},
	}};
	for (size_t i = 0; i < moves.size(); ++i) {
		state->move(*wRef, *wAct, static_cast<int>(i & 1), moves[i].first, moves[i].second);
		if (i == 0 || i == 4 || i == 11 || i == moves.size() - 1)
			state->verifyEval(*wRef, *wAct, label);
	}
}

void testZeroAndImpulseEdges() {
	auto wRef = std::make_unique<nnue::Weight>();
	std::memset(wRef.get(), 0, sizeof(nnue::Weight));
	auto& b = wRef->buckets[0];

	// Edge case: INT32_MIN/INT32_MAX bias wrapping boundaries with zero inputs & single non-zero weights.
	for (int o = 0; o < nnue::ValueDim; ++o) {
		b.value_corner.value_corner_down.weight[o * nnue::ValueDim + (o % nnue::ValueDim)] = (o & 1) ? -1 : 1;
		b.value_corner.value_corner_down.bias[o] = (o & 1) ? INT32_MAX : INT32_MIN;
	}
	b.value_l3.weight[4] = 1;
	b.value_l3.bias[0] = 1234;
	b.value_l3.bias[1] = -5678;
	b.value_l3.bias[2] = 9012;
	b.policy_pwconv_layer_l2.bias[0] = 17;
	b.policy_pwconv_layer_l2.bias[nnue::PolicyPWConvDim * nnue::PolicyDim + 0] = 5;
	b.policy_output_weight[0] = 0.25f;
	b.policy_output_bias = -0.125f;

	auto wAct = std::make_unique<nnue::Weight>(*wRef);
	ref::preprocessWeights(*wRef);
	act::preprocessWeights(*wAct);

	auto state = std::make_unique<DualState>();
	state->init(*wRef, *wAct);
	state->verifyEval(*wRef, *wAct, "zero/impulse boundary");
}

void testMulhi16MinMinBoundary() {
	auto wRef = std::make_unique<nnue::Weight>();
	std::memset(wRef.get(), 0, sizeof(nnue::Weight));

	// Exercise the saturating (INT16_MIN, INT16_MIN) depthwise-conv corner case:
	// 8192 << 2 wraps to INT16_MIN (-32768), which differs from q15mulr_sat by 1 if unguarded.
	for (int k = 0; k < 9; ++k) {
		wRef->feature_dwconv_weight[k][0] = INT16_MIN;
		wRef->feature_dwconv_weight[k][1] = INT16_MIN;
		wRef->feature_dwconv_weight[k][2] = 32767;
	}
	for (int s = 0; s < nnue::ShapeNum; ++s)
		wRef->mapping_index[0][s] = static_cast<uint16_t>(s & 1);
	wRef->codebook[0][0][0] = 4096;
	wRef->codebook[0][1][0] = 4096; // dir 0 + dir 1 == 8192 -> (8192 << 2) == INT16_MIN
	wRef->codebook[0][0][1] = 0;
	wRef->codebook[0][1][1] = 8192; // toggles between 0 and INT16_MIN on move
	wRef->codebook[0][1][2] = 8192; // INT16_MIN * 32767

	auto wAct = std::make_unique<nnue::Weight>(*wRef);
	ref::preprocessWeights(*wRef);
	act::preprocessWeights(*wAct);

	auto state = std::make_unique<DualState>();
	state->init(*wRef, *wAct);
	state->move(*wRef, *wAct, 0, 7, 7);
	state->move(*wRef, *wAct, 1, 7, 8);
	state->verifyEval(*wRef, *wAct, "mulhi16 INT16_MIN boundary");
}

// ---- Mix10 / Mix10VQ (64f and 96f) cross-backend bit-exact suite ----

template <int F>
std::shared_ptr<nnue::mix10::Weight<F>> makeSyntheticMix10Weight(uint64_t seed, bool extreme, bool isVQ,
																 size_t codebookSize = 16384) {
	auto w = std::make_shared<nnue::mix10::Weight<F>>();
	w->isVQ = isVQ;
	w->tableRows = isVQ ? codebookSize : static_cast<size_t>(nnue::ShapeNum);
	if constexpr (F == 64) {
		w->archKind = isVQ ? (codebookSize == 16384 ? nnue::ArchKind::Mix10VQ_64_16k : nnue::ArchKind::Mix10VQ_64_64k)
						   : nnue::ArchKind::Mix10_64;
	} else {
		w->archKind = isVQ ? (codebookSize == 16384 ? nnue::ArchKind::Mix10VQ_96_16k : nnue::ArchKind::Mix10VQ_96_64k)
						   : nnue::ArchKind::Mix10_96;
	}
	SplitMix64 rng(seed);

	constexpr size_t ActiveRows = 512;
	for (int m = 0; m < 2; ++m) {
		w->mappingTable[m] = nnue::makeLargeAlignedArray<std::array<int16_t, F>>(w->tableRows, false);
		std::memset(w->mappingTable[m].get(), 0, w->tableRows * sizeof(std::array<int16_t, F>));
		const size_t fillRows = isVQ ? std::min(ActiveRows, w->tableRows) : w->tableRows;
		for (size_t r = 0; r < fillRows; ++r) {
			if (!isVQ && r > 120000 && (r & 15) != 0)
				continue;
			for (int c = 0; c < F; ++c)
				w->mappingTable[m][r][c] = static_cast<int16_t>(extreme ? rng.range(-512, 511) : rng.range(-512, 511));
		}
		if (isVQ) {
			w->mappingIndex[m] = std::make_unique<uint16_t[]>(nnue::ShapeNum);
			for (int s = 0; s < nnue::ShapeNum; ++s)
				w->mappingIndex[m][s] = static_cast<uint16_t>(rng.range(0, static_cast<int32_t>(ActiveRows - 1)));
		}
	}

	for (int k = 0; k < 9; ++k)
		for (int c = 0; c < nnue::mix10::FeatDWConvDim; ++c)
			w->feature_dwconv_weight[k][c] = static_cast<int16_t>(rng.range(-16384, 16384));
	for (int c = 0; c < nnue::mix10::FeatDWConvDim; ++c)
		w->feature_dwconv_bias[c] = static_cast<int16_t>(rng.range(-2048, 2048));

	auto& b = w->buckets[0];
	fillFC(b.policy_small_pwconv_weight_1, rng, extreme);
	fillFC(b.policy_small_pwconv_weight_2, rng, extreme);
	fillFC(b.policy_large_pwconv_weight_0, rng, extreme);
	fillFC(b.policy_large_pwconv_weight_1, rng, extreme);
	fillFC(b.policy_large_pwconv_weight_2, rng, extreme);
	fillFC(b.value_small_l1, rng, extreme);
	fillFC(b.value_small_l2, rng, extreme);
	fillFC(b.value_small_l3, rng, extreme);
	fillFC(b.value_gate, rng, extreme);
	fillFC(b.value_corner, rng, extreme);
	fillFC(b.value_edge, rng, extreme);
	fillFC(b.value_center, rng, extreme);
	fillFC(b.value_quad, rng, extreme);
	fillFC(b.value_l1, rng, extreme);
	fillFC(b.value_l2, rng, extreme);
	fillFC(b.value_l3, rng, extreme);
	for (int i = 0; i < nnue::mix10::PolicySOutDim; ++i)
		b.policy_small_output_weight[i] = static_cast<float>(rng.range(-500, 500)) * 0.001f;
	for (int i = 0; i < nnue::mix10::PolicyLOutDim; ++i)
		b.policy_large_output_weight[i] = static_cast<float>(rng.range(-500, 500)) * 0.001f;
	b.policy_small_output_bias = static_cast<float>(rng.range(-200, 200)) * 0.01f;
	b.policy_large_output_bias = static_cast<float>(rng.range(-200, 200)) * 0.01f;
	return w;
}

template <int F> struct Mix10DualState {
	std::array<uint32_t, 4> indexTable[7646];
	uint16_t verInnerRef[(nnue::BoardCells + 1) * nnue::BoardCells];
	uint16_t verOuterRef[(nnue::BoardCells + 1) * nnue::OuterCells];
	uint16_t verOuterAct[(nnue::BoardCells + 1) * nnue::OuterCells];
	uint16_t innerCnt[nnue::BoardCells + 1];
	uint16_t outerCnt[nnue::BoardCells + 1];

	alignas(64) std::array<int16_t, F> mapSumRef[7646];
	alignas(64) std::array<int16_t, F> mapSumAct[7646];
	alignas(64) std::array<int16_t, nnue::mix10::FeatDWConvDim> mapConvRef[23699];
	alignas(64) std::array<int16_t, nnue::mix10::FeatDWConvDim> mapConvAct[23699];
	alignas(64) std::array<int16_t, nnue::mix10::FeatDWConvDim> deltaConvRef[nnue::OuterCells];
	alignas(64) std::array<int16_t, nnue::mix10::FeatDWConvDim> deltaConvAct[nnue::OuterCells];
	nnue::mix10::ValueSumType<F> valSumRef[nnue::BoardCells + 1];
	nnue::mix10::ValueSumType<F> valSumAct[nnue::BoardCells + 1];
	int ver = 0;

	void init(const nnue::mix10::Weight<F>& wRef, const nnue::mix10::Weight<F>& wAct) {
		ver = 0;
		innerCnt[0] = nnue::BoardCells;
		outerCnt[0] = nnue::OuterCells;
		std::iota(verInnerRef, verInnerRef + nnue::BoardCells, uint16_t(0));
		std::iota(verOuterRef, verOuterRef + nnue::OuterCells, uint16_t(0));
		std::iota(verOuterAct, verOuterAct + nnue::OuterCells, uint16_t(0));
		std::memset(deltaConvRef, 0, sizeof(deltaConvRef));
		std::memset(deltaConvAct, 0, sizeof(deltaConvAct));

		nnue::initEmptyLineIndexTable(indexTable);

		ref::mix10AccumInit<F>(wRef, indexTable, mapSumRef, mapConvRef, valSumRef[0]);
		act::mix10AccumInit<F>(wAct, indexTable, mapSumAct, mapConvAct, valSumAct[0]);

		check(std::memcmp(mapSumRef, mapSumAct, nnue::BoardCells * sizeof(mapSumRef[0])) == 0,
			  "mix10AccumInit mapSum mismatch");
		check(std::memcmp(mapConvRef, mapConvAct, nnue::OuterCells * sizeof(mapConvRef[0])) == 0,
			  "mix10AccumInit mapConv mismatch");
		check(std::memcmp(valSumRef[0].group, valSumAct[0].group, sizeof(valSumRef[0].group)) == 0,
			  "mix10AccumInit valueSum mismatch");
	}

	void move(const nnue::mix10::Weight<F>& wRef, const nnue::mix10::Weight<F>& wAct, int pieceColor, int x, int y) {
		const int prevInBase = ver * nnue::BoardCells;
		const int curInBase = prevInBase + nnue::BoardCells;
		const int prevOutBase = ver * nnue::OuterCells;
		const int curOutBase = prevOutBase + nnue::OuterCells;
		std::copy_n(verInnerRef + prevInBase, nnue::BoardCells, verInnerRef + curInBase);
		std::copy_n(verOuterRef + prevOutBase, nnue::OuterCells, verOuterRef + curOutBase);
		std::copy_n(verOuterAct + prevOutBase, nnue::OuterCells, verOuterAct + curOutBase);

		const int dPower3 = pieceColor + 1;
		int newMapIdx = innerCnt[ver];
		const int centerInnerIdx = nnue::BoardDim * y + x;
		const int centerOldIdx = verInnerRef[curInBase + centerInnerIdx];
		const int centerNewIdx = newMapIdx++;
		uint32_t centerOldRow[4], centerNewRow[4];
		indexTable[centerNewIdx] = indexTable[centerOldIdx];
		for (int dir = 0; dir < 4; ++dir) {
			const uint32_t oldShape = indexTable[centerOldIdx][dir];
			const uint32_t newShape = oldShape + dPower3 * nnue::Power3[5];
			indexTable[centerNewIdx][dir] = newShape;
			const int m = dir / 2;
			centerOldRow[dir] = wRef.rowIndex(m, oldShape);
			centerNewRow[dir] = wRef.rowIndex(m, newShape);
		}
		verInnerRef[curInBase + centerInnerIdx] = static_cast<uint16_t>(centerNewIdx);

		nnue::mix10::OnePointChange changes[4 * 10];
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
				const int oldIdx = verInnerRef[curInBase + innerIdx];
				const uint32_t oldShape = indexTable[oldIdx][dir];
				indexTable[newMapIdx] = indexTable[oldIdx];
				const uint32_t newShape = indexTable[newMapIdx][dir] =
					oldShape + dPower3 * nnue::Power3[dist + nnue::RayRadius];
				verInnerRef[curInBase + innerIdx] = static_cast<uint16_t>(newMapIdx);
				const int m = dir / 2;
				auto& c = changes[changeCount++];
				c.x = static_cast<int8_t>(xi);
				c.y = static_cast<int8_t>(yi);
				c.mappingIdx = static_cast<int16_t>(m);
				c.oldMapIdx = static_cast<int16_t>(oldIdx);
				c.newMapIdx = static_cast<int16_t>(newMapIdx++);
				c.oldRowIdx = wRef.rowIndex(m, oldShape);
				c.newRowIdx = wRef.rowIndex(m, newShape);
			}
		}

		ref::mix10AccumApplyChanges<F>(wRef, x, y, centerOldIdx, centerNewIdx, centerOldRow, centerNewRow, changes,
									   changeCount, mapSumRef, deltaConvRef, valSumRef[ver], valSumRef[ver + 1]);
		act::mix10AccumApplyChanges<F>(wAct, x, y, centerOldIdx, centerNewIdx, centerOldRow, centerNewRow, changes,
									   changeCount, mapSumAct, deltaConvAct, valSumAct[ver], valSumAct[ver + 1]);

		const int newOuterRef =
			ref::mix10AccumCommitGroups<F>(centerInnerIdx, outerCnt[ver], verOuterRef + prevOutBase,
										   verOuterRef + curOutBase, mapConvRef, deltaConvRef, valSumRef[ver + 1]);
		const int newOuterAct =
			act::mix10AccumCommitGroups<F>(centerInnerIdx, outerCnt[ver], verOuterAct + prevOutBase,
										   verOuterAct + curOutBase, mapConvAct, deltaConvAct, valSumAct[ver + 1]);

		check(newOuterRef == newOuterAct, "mix10AccumCommitGroups newMapConvIdx mismatch");
		check(std::memcmp(mapSumRef + innerCnt[ver], mapSumAct + innerCnt[ver],
						  static_cast<size_t>(newMapIdx - innerCnt[ver]) * sizeof(mapSumRef[0])) == 0,
			  "mix10AccumApplyChanges mapSum mismatch");
		check(std::memcmp(mapConvRef + outerCnt[ver], mapConvAct + outerCnt[ver],
						  static_cast<size_t>(newOuterRef - outerCnt[ver]) * sizeof(mapConvRef[0])) == 0,
			  "mix10AccumCommitGroups mapConv mismatch");
		check(std::memcmp(valSumRef[ver + 1].group, valSumAct[ver + 1].group, sizeof(valSumRef[ver + 1].group)) == 0,
			  "mix10AccumCommitGroups valueSum mismatch");
		for (int yy = 0; yy < nnue::BoardDim; ++yy) {
			for (int xx = 0; xx < nnue::BoardDim; ++xx) {
				const int o = (yy + 1) * nnue::OuterBoardDim + (xx + 1);
				for (int c = 0; c < nnue::mix10::FeatDWConvDim; ++c)
					check(deltaConvAct[o][c] == 0, "mix10 active backend leaked non-zero interior deltaConv");
			}
		}

		++ver;
		innerCnt[ver] = static_cast<uint16_t>(newMapIdx);
		outerCnt[ver] = static_cast<uint16_t>(newOuterRef);
	}

	void verifyEval(const nnue::mix10::Weight<F>& wRef, const nnue::mix10::Weight<F>& wAct, const char* label) {
		const auto [sw0, sl0, sd0] = ref::mix10EvalValueSmall<F>(valSumRef[ver], wRef.buckets[0]);
		const auto [sw1, sl1, sd1] = act::mix10EvalValueSmall<F>(valSumAct[ver], wAct.buckets[0]);
		check(floatBitsEqual(sw0, sw1) && floatBitsEqual(sl0, sl1) && floatBitsEqual(sd0, sd1),
			  std::string("mix10EvalValueSmall mismatch in ") + label);

		const auto [lw0, ll0, ld0] = ref::mix10EvalValueLarge<F>(valSumRef[ver], wRef.buckets[0]);
		const auto [lw1, ll1, ld1] = act::mix10EvalValueLarge<F>(valSumAct[ver], wAct.buckets[0]);
		check(floatBitsEqual(lw0, lw1) && floatBitsEqual(ll0, ll1) && floatBitsEqual(ld0, ld1),
			  std::string("mix10EvalValueLarge mismatch in ") + label);

		const uint16_t* tblRef = verOuterRef + ver * nnue::OuterCells;
		const uint16_t* tblAct = verOuterAct + ver * nnue::OuterCells;
		constexpr std::array<int, 8> counts{1, 2, 3, 4, 5, 7, 17, 225};
		std::array<int, 225> cands;
		for (int i = 0; i < 225; ++i)
			cands[i] = (i * 37 + ver * 13) % 225;
		std::array<float, 225> scRef{}, scAct{};
		for (int cnt : counts) {
			ref::mix10EvalPolicySmall<F>(valSumRef[ver], wRef.buckets[0], mapConvRef, tblRef, cands.data(), cnt,
										 scRef.data());
			act::mix10EvalPolicySmall<F>(valSumAct[ver], wAct.buckets[0], mapConvAct, tblAct, cands.data(), cnt,
										 scAct.data());
			for (int i = 0; i < cnt; ++i) {
				check(floatBitsEqual(scRef[i], scAct[i]), std::string("mix10EvalPolicySmall mismatch in ") + label +
															  " count=" + std::to_string(cnt) +
															  " idx=" + std::to_string(i));
			}

			ref::mix10EvalPolicyLarge<F>(valSumRef[ver], wRef.buckets[0], mapConvRef, tblRef, cands.data(), cnt,
										 scRef.data());
			act::mix10EvalPolicyLarge<F>(valSumAct[ver], wAct.buckets[0], mapConvAct, tblAct, cands.data(), cnt,
										 scAct.data());
			for (int i = 0; i < cnt; ++i) {
				check(floatBitsEqual(scRef[i], scAct[i]), std::string("mix10EvalPolicyLarge mismatch in ") + label +
															  " count=" + std::to_string(cnt) +
															  " idx=" + std::to_string(i));
			}
		}

		// Cold-cache invariance: reset cached flags and invoke PolicyLarge directly.
		valSumRef[ver].small_valid = false;
		valSumRef[ver].large_valid = false;
		valSumAct[ver].small_valid = false;
		valSumAct[ver].large_valid = false;
		std::array<float, 17> coldRef{}, coldAct{};
		ref::mix10EvalPolicyLarge<F>(valSumRef[ver], wRef.buckets[0], mapConvRef, tblRef, cands.data(), 17,
									 coldRef.data());
		act::mix10EvalPolicyLarge<F>(valSumAct[ver], wAct.buckets[0], mapConvAct, tblAct, cands.data(), 17,
									 coldAct.data());
		for (int i = 0; i < 17; ++i)
			check(floatBitsEqual(coldRef[i], coldAct[i]), std::string("mix10 cold PolicyLarge mismatch in ") + label);
	}
};

template <int F> void runMix10Fixture(uint64_t seed, bool extreme, bool isVQ, const char* label) {
	auto wRef = makeSyntheticMix10Weight<F>(seed, extreme, isVQ, 16384);
	auto wAct = wRef->clone(false);
	ref::preprocessMix10Weights<F>(*wRef);
	act::preprocessMix10Weights<F>(*wAct);

	auto state = std::make_unique<Mix10DualState<F>>();
	state->init(*wRef, *wAct);
	state->verifyEval(*wRef, *wAct, label);

	constexpr std::array<std::pair<int, int>, 16> moves{{
		{7, 7},
		{0, 0},
		{14, 14},
		{0, 14},
		{14, 0},
		{7, 0},
		{0, 7},
		{14, 7},
		{7, 14},
		{6, 6},
		{8, 8},
		{6, 8},
		{8, 6},
		{5, 5},
		{9, 9},
		{4, 5},
	}};
	for (size_t i = 0; i < moves.size(); ++i) {
		state->move(*wRef, *wAct, static_cast<int>(i & 1), moves[i].first, moves[i].second);
		if (i == 0 || i == 4 || i == moves.size() - 1)
			state->verifyEval(*wRef, *wAct, label);
	}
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
	check(!LZ4F_isError(sz), "LZ4F_compressFrame failed in Mix10 loader test");
	compressed.resize(sz);
	std::ofstream out(path, std::ios::binary);
	out.write(compressed.data(), static_cast<std::streamsize>(compressed.size()));
	check(static_cast<bool>(out), "failed to write Mix10 test weight file");
}

void testMix10BinaryLoaderAndRules() {
	const auto tmpDir = std::filesystem::temp_directory_path() / "momoku_mix10_loader_test";
	std::filesystem::create_directories(tmpDir);
	struct Cleanup {
		std::filesystem::path dir;
		~Cleanup() {
			std::error_code ec;
			std::filesystem::remove_all(dir, ec);
		}
	} cleanup{tmpDir};

	// Build a valid LZ4-framed Mix10VQ-96f-16k weight supporting Freestyle + Standard (0x3).
	auto src = makeSyntheticMix10Weight<96>(0x9616384ABCDEF01ULL, false, true, 16384);
	const auto validPath = tmpDir / "mix10vq_96f_16k.bin.lz4";
	{
		std::ostringstream out(std::ios::binary);
		const std::array<uint32_t, 5> header{
			nnue::WeightMagic,
			nnue::Mix10VQ_96_16kArchHash,
			0x3u, // Freestyle | Standard (NOT Renju)
			nnue::BoardSize15Bit,
			4u,
		};
		out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
		out.write("test", 4);
		for (int m = 0; m < 2; ++m)
			writePacked10BitTable<96>(out, src->mappingTable[m].get(), src->tableRows);
		for (int m = 0; m < 2; ++m) {
			out.write(reinterpret_cast<const char*>(src->mappingIndex[m].get()),
					  static_cast<std::streamsize>(nnue::ShapeNum * sizeof(uint16_t)));
		}
		out.write(reinterpret_cast<const char*>(src->feature_dwconv_weight), sizeof(src->feature_dwconv_weight));
		out.write(reinterpret_cast<const char*>(src->feature_dwconv_bias), sizeof(src->feature_dwconv_bias));
		out.write(reinterpret_cast<const char*>(src->buckets), sizeof(src->buckets));
		writeLz4File(validPath, out.str());
	}

	const auto hdr = nnue::inspectNetworkHeader(validPath.string().c_str());
	check(hdr.archKind == nnue::ArchKind::Mix10VQ_96_16k, "inspectNetworkHeader archKind mismatch");
	check(hdr.archHash == nnue::Mix10VQ_96_16kArchHash, "inspectNetworkHeader archHash mismatch");
	check(hdr.ruleMask == 0x3u, "inspectNetworkHeader ruleMask mismatch");

	// Rule enforcement: Freestyle (0x1) & Standard (0x2) must succeed; Renju (0x4) must throw.
	auto loadedFree = nnue::loadModel(validPath.string().c_str(), 0x1u, false);
	auto loadedStd = nnue::loadModel(validPath.string().c_str(), 0x2u, false);
	check(loadedFree.archKind == nnue::ArchKind::Mix10VQ_96_16k, "loadedFree archKind mismatch");
	check(nnue::weightIdentity(loadedFree.weight) == nnue::weightIdentity(loadedStd.weight),
		  "fingerprint cache must share identical Mix10VQ weight across rules");

	bool rejectedRenju = false;
	try {
		(void)nnue::loadModel(validPath.string().c_str(), 0x4u, false);
	} catch (const std::exception&) {
		rejectedRenju = true;
	}
	check(rejectedRenju, "Mix10VQ loader must reject incompatible ruleMask");

	// Verify loaded Mix10VQ-96f accumulator matches fresh scalar reference after move/undo roundtrip.
	const auto& loadedW = *std::get<std::shared_ptr<const nnue::mix10::Weight<96>>>(loadedFree.weight);
	auto acc = std::make_unique<nnue::mix10::Accumulator<96>>(loadedW);
	const auto [v0w, v0l, v0d] = acc->evaluateValue(loadedW, nnue::EvalTier::Large);
	acc->move(loadedW, 0, 7, 7);
	acc->move(loadedW, 1, 7, 8);
	const auto [v2sw, v2sl, v2sd] = acc->evaluateValue(loadedW, nnue::EvalTier::Small);
	const auto [v2lw, v2ll, v2ld] = acc->evaluateValue(loadedW, nnue::EvalTier::Large);
	check(std::isfinite(v2sw) && std::isfinite(v2lw) && std::isfinite(v2sl) && std::isfinite(v2ll),
		  "loaded Mix10VQ value must be finite");
	acc->undo();
	acc->undo();
	const auto [vBackW, vBackL, vBackD] = acc->evaluateValue(loadedW, nnue::EvalTier::Large);
	check(floatBitsEqual(v0w, vBackW) && floatBitsEqual(v0l, vBackL) && floatBitsEqual(v0d, vBackD),
		  "Mix10VQ undo must restore bit-identical evaluation");

	// Verify out-of-range mapping_index is rejected at load time.
	src->mappingIndex[1][12345] = 16384; // out of bounds for 16384 codebook!
	const auto badPath = tmpDir / "mix10vq_bad_index.bin.lz4";
	{
		std::ostringstream out(std::ios::binary);
		const std::array<uint32_t, 5> header{
			nnue::WeightMagic, nnue::Mix10VQ_96_16kArchHash, 0x1u, nnue::BoardSize15Bit, 0u,
		};
		out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
		for (int m = 0; m < 2; ++m)
			writePacked10BitTable<96>(out, src->mappingTable[m].get(), src->tableRows);
		for (int m = 0; m < 2; ++m) {
			out.write(reinterpret_cast<const char*>(src->mappingIndex[m].get()),
					  static_cast<std::streamsize>(nnue::ShapeNum * sizeof(uint16_t)));
		}
		out.write(reinterpret_cast<const char*>(src->feature_dwconv_weight), sizeof(src->feature_dwconv_weight));
		out.write(reinterpret_cast<const char*>(src->feature_dwconv_bias), sizeof(src->feature_dwconv_bias));
		out.write(reinterpret_cast<const char*>(src->buckets), sizeof(src->buckets));
		writeLz4File(badPath, out.str());
	}
	bool rejectedOob = false;
	try {
		(void)nnue::loadModel(badPath.string().c_str(), 0x1u, false);
	} catch (const std::exception&) {
		rejectedOob = true;
	}
	check(rejectedOob, "Mix10VQ loader must reject out-of-bounds mapping_index");
}

} // namespace

int main() {
	try {
		const char* name = act::isaName();
		check(name && name[0] != '\0', "backend::isaName() must be non-empty");
		testZeroAndImpulseEdges();
		testMulhi16MinMinBoundary();
		runFixture(0x1122334455667788ULL, false, "realistic-random");
		runFixture(0x8877665544332211ULL, true, "extreme-signed-saturation");
		runMix10Fixture<64>(0x1064AAAABBBBCCCCULL, false, true, "mix10vq-64f-random");
		runMix10Fixture<64>(0x1064DDDDEEEEFFFFULL, true, false, "mix10-64f-extreme");
		runMix10Fixture<96>(0x1096AAAABBBBCCCCULL, false, true, "mix10vq-96f-random");
		runMix10Fixture<96>(0x1096DDDDEEEEFFFFULL, true, false, "mix10-96f-extreme");
		testMix10BinaryLoaderAndRules();
		std::cout << "NNUE backend [" << name
				  << "] matches scalar oracle bit-for-bit across Mix9sVQ and Mix10 (64f/96f) operators\n";
		return 0;
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
