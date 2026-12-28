// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "backend.h"
#include "nnue_accumulator.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace Momoku::NNUE {

std::tuple<float, float, float> Accumulator::evaluateValue(const Weight& w) const {
	return backend::evalValueHead(valueSumTable[currentVersion], w.buckets[0]);
}

void Accumulator::evaluatePolicy(const Weight& w, const int* candidates, int count, float* scores) const {
	const uint16_t* curOuterTbl = versionOuterIndexTable + currentVersion * outerCells;
	backend::evalPolicyHead(valueSumTable[currentVersion], w.buckets[0], mapConv, curOuterTbl, candidates, count,
							scores);
}

const Mix10Accumulator::HeadCache& Mix10Accumulator::ensureLargeHead(const Mix10Weight& w) const {
	HeadCache& cache = headCache[currentVersion];
	if (!cache.valid || cache.weight != &w) {
		const int bucketIdx = mix10BucketIndex(w.numBuckets, currentVersion);
		backend::mix10EvalLargeHead(valueSumTable[currentVersion], w.buckets[bucketIdx], cache.largeFeature,
									cache.valueL3);
		cache.weight = &w;
		cache.valid = true;
	}
	return cache;
}

std::tuple<float, float, float> Mix10Accumulator::evaluateValue(const Mix10Weight& w) const {
	const HeadCache& cache = ensureLargeHead(w);
	constexpr float scale = 1.0f / (128 * 128);
	return {cache.valueL3[0] * scale, cache.valueL3[1] * scale, cache.valueL3[2] * scale};
}

std::array<float, 4> Mix10Accumulator::evaluateValueWithGauge(const Mix10Weight& w) const {
	const HeadCache& cache = ensureLargeHead(w);
	constexpr float scale = 1.0f / (128 * 128);
	return {cache.valueL3[0] * scale, cache.valueL3[1] * scale, cache.valueL3[2] * scale,
			w.hasPolicyGauge ? (cache.valueL3[3] * scale) : 0.0f};
}

void Mix10Accumulator::evaluatePolicy(const Mix10Weight& w, const int* candidates, int count, float* scores,
									  int ttCandidate) const {
	if (count <= 0)
		return;
	const HeadCache& cache = ensureLargeHead(w);
	const int bucketIdx = mix10BucketIndex(w.numBuckets, currentVersion);
	const uint16_t* curOuterTbl = versionOuterIndexTable + currentVersion * outerCells;

	if (!w.hasPolicyGauge) {
		backend::mix10EvalPolicyHead(cache.largeFeature, w.buckets[bucketIdx], mapConv, curOuterTbl, candidates, count,
									 scores);
		return;
	}

	bool appendTt = false;
	if (ttCandidate >= 0 && ttCandidate < BoardCells) {
		appendTt = true;
		for (int i = 0; i < count; ++i) {
			if (candidates[i] == ttCandidate) {
				appendTt = false;
				break;
			}
		}
	}

	const int evalCount = count + (appendTt ? 1 : 0);
	int stackCands[BoardCells + 1];
	float stackScores[BoardCells + 1];
	std::vector<int> heapCands;
	std::vector<float> heapScores;
	const int* evalPtr = candidates;
	float* rawScores = stackScores;

	if (evalCount > BoardCells + 1) {
		heapScores.resize(static_cast<size_t>(evalCount));
		rawScores = heapScores.data();
		if (appendTt) {
			heapCands.resize(static_cast<size_t>(evalCount));
			std::memcpy(heapCands.data(), candidates, static_cast<size_t>(count) * sizeof(int));
			heapCands[static_cast<size_t>(count)] = ttCandidate;
			evalPtr = heapCands.data();
		}
	} else if (appendTt) {
		std::memcpy(stackCands, candidates, static_cast<size_t>(count) * sizeof(int));
		stackCands[count] = ttCandidate;
		evalPtr = stackCands;
	}

	backend::mix10EvalPolicyHead(cache.largeFeature, w.buckets[bucketIdx], mapConv, curOuterTbl, evalPtr, evalCount,
								 rawScores);

	float maxZ = rawScores[0];
	for (int i = 1; i < evalCount; ++i) {
		if (rawScores[i] > maxZ)
			maxZ = rawScores[i];
	}
	float sumExp = 0.0f;
	for (int i = 0; i < evalCount; ++i)
		sumExp += std::exp(rawScores[i] - maxZ);
	const float lse = maxZ + std::log(sumExp);
	const float gauge = static_cast<float>(cache.valueL3[3]) * (1.0f / 16384.0f);
	for (int i = 0; i < count; ++i)
		scores[i] = rawScores[i] - lse + gauge;
}

const Mix10Accumulator::HeadCache& Mix10Accumulator::ensureStarLargeHead(const Mix10StarWeight& w) const {
	HeadCache& cache = headCache[currentVersion];
	if (!cache.valid || cache.weight != &w) {
		backend::mix10StarEvalLargeHead(valueSumTable[currentVersion], w.buckets[0], cache.largeFeature, cache.valueL3);
		cache.weight = &w;
		cache.valid = true;
	}
	return cache;
}

std::tuple<float, float, float> Mix10Accumulator::evaluateValue(const Mix10StarWeight& w) const {
	const HeadCache& cache = ensureStarLargeHead(w);
	constexpr float scale = 1.0f / (128 * 128);
	return {cache.valueL3[0] * scale, cache.valueL3[1] * scale, cache.valueL3[2] * scale};
}

std::array<float, 4> Mix10Accumulator::evaluateValueWithGauge(const Mix10StarWeight& w) const {
	const HeadCache& cache = ensureStarLargeHead(w);
	constexpr float scale = 1.0f / (128 * 128);
	return {cache.valueL3[0] * scale, cache.valueL3[1] * scale, cache.valueL3[2] * scale, 0.0f};
}

void Mix10Accumulator::evaluatePolicy(const Mix10StarWeight& w, const int* candidates, int count, float* scores,
									  int /*ttCandidate*/) const {
	if (count <= 0)
		return;
	const HeadCache& cache = ensureStarLargeHead(w);
	const uint16_t* curOuterTbl = versionOuterIndexTable + currentVersion * outerCells;
	backend::mix10StarEvalPolicyHead(cache.largeFeature, w.buckets[0], mapConv, curOuterTbl, candidates, count, scores);
}

} // namespace Momoku::NNUE
