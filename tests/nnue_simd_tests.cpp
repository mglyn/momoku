// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2024-2026 Momoku contributors

#include "nnue/layers/linear.h"
#include "nnue/layers/vec.h"

#include <climits>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace simd = Momoku::NNUE::simd;

template <int OutSize, int InSize> void test_signed_linear_prebiased() {
	alignas(64) int8_t rawWeight[OutSize * InSize];
	alignas(64) int8_t procWeight[OutSize * InSize];
	alignas(64) int32_t rawBias[OutSize];
	alignas(64) int32_t procBias[OutSize];
	alignas(64) int8_t input[InSize];
	alignas(64) int32_t output[OutSize];

	auto verifyCase = [&](const char* label) {
		std::memcpy(procWeight, rawWeight, sizeof(rawWeight));
		std::memcpy(procBias, rawBias, sizeof(rawBias));
		simd::preprocessLinearSigned<OutSize, InSize>(procWeight, procBias);
		simd::linear<OutSize, InSize, true, true, false, false, simd::NativeAlignment, simd::NativeInstType, int32_t,
					 int8_t, simd::UsePrebiasedSignedVnni>(output, input, procWeight, procBias);

		for (int o = 0; o < OutSize; ++o) {
			uint32_t expected = static_cast<uint32_t>(rawBias[o]);
			for (int k = 0; k < InSize; ++k) {
				const int32_t prod = static_cast<int32_t>(input[k]) * static_cast<int32_t>(rawWeight[o * InSize + k]);
				expected += static_cast<uint32_t>(prod);
			}
			if (output[o] != static_cast<int32_t>(expected))
				throw std::runtime_error(std::string("Prebiased signed linear mismatch in ") + label);
		}
	};

	// Case 1: INT32_MIN / INT32_MAX bias wrapping boundaries with zero input (must not UB in UBSan).
	std::memset(rawWeight, 0, sizeof(rawWeight));
	std::memset(input, 0, sizeof(input));
	for (int o = 0; o < OutSize; ++o) {
		if (o % 2 == 0) {
			rawWeight[o * InSize] = 1;
			rawBias[o] = INT32_MIN;
		} else {
			rawWeight[o * InSize] = -1;
			rawBias[o] = INT32_MAX;
		}
	}
	verifyCase("int32 min/max zero-input boundary");

	// Case 2: All-zero input, all-one weights, zero bias (catches un-prebiased 4-output path).
	std::memset(rawWeight, 1, sizeof(rawWeight));
	std::memset(rawBias, 0, sizeof(rawBias));
	std::memset(input, 0, sizeof(input));
	verifyCase("all-one weights zero input");

	// Case 2b: Single non-zero weight at weight[0][4] = 1 with zero input and zero bias
	// (catches delegated 128-bit fallback missing ChunkSize weight scrambling).
	std::memset(rawWeight, 0, sizeof(rawWeight));
	std::memset(rawBias, 0, sizeof(rawBias));
	std::memset(input, 0, sizeof(input));
	rawWeight[4] = 1;
	verifyCase("single weight[0][4]=1 zero input");
	input[4] = 7;
	verifyCase("single weight[0][4]=1 active input");

	// Case 3: Extreme signed inputs and weights with boundary biases.
	for (int o = 0; o < OutSize; ++o) {
		rawBias[o] = (o % 3 == 0) ? INT32_MIN : (o % 3 == 1 ? INT32_MAX : -12345);
		for (int k = 0; k < InSize; ++k)
			rawWeight[o * InSize + k] = static_cast<int8_t>(((o * 31 + k * 17) & 1) ? -128 : 127);
	}
	for (int k = 0; k < InSize; ++k)
		input[k] = static_cast<int8_t>((k & 1) ? 127 : -128);
	verifyCase("extreme signed values");

	// Case 4: Mixed signed lanes across multiple seeds.
	for (int seed = 0; seed < 8; ++seed) {
		for (int o = 0; o < OutSize; ++o) {
			rawBias[o] = (seed * 1000003 + o * 9176) - 500000;
			for (int k = 0; k < InSize; ++k)
				rawWeight[o * InSize + k] = static_cast<int8_t>((seed * 53 + o * 29 + k * 71) % 256 - 128);
		}
		for (int k = 0; k < InSize; ++k)
			input[k] = static_cast<int8_t>((seed * 97 + k * 41) % 256 - 128);
		verifyCase("mixed signed values");
	}
}

void test_signed_linear_batch_prebiased() {
	constexpr int OutSize = 64;
	constexpr int InSize = 64;
	alignas(64) int8_t rawWeight[OutSize * InSize];
	alignas(64) int8_t procWeight[OutSize * InSize];
	alignas(64) int32_t rawBias[OutSize];
	alignas(64) int32_t procBias[OutSize];
	alignas(64) int8_t inputs[4][InSize];
	alignas(64) int32_t outputs[4][OutSize];

	for (int o = 0; o < OutSize; ++o) {
		rawBias[o] = (o % 2 == 0) ? INT32_MIN : INT32_MAX;
		for (int k = 0; k < InSize; ++k)
			rawWeight[o * InSize + k] = static_cast<int8_t>((o * 37 + k * 19) % 256 - 128);
	}
	for (int b = 0; b < 4; ++b)
		for (int k = 0; k < InSize; ++k)
			inputs[b][k] = (b == 0) ? int8_t(0) : static_cast<int8_t>((b * 83 + k * 23) % 256 - 128);

	std::memcpy(procWeight, rawWeight, sizeof(rawWeight));
	std::memcpy(procBias, rawBias, sizeof(rawBias));
	simd::preprocessLinearSigned<OutSize, InSize>(procWeight, procBias);

	int32_t* const outPtrs[4] = {outputs[0], outputs[1], outputs[2], outputs[3]};
	const int8_t* const inPtrs[4] = {inputs[0], inputs[1], inputs[2], inputs[3]};
	simd::linearBatch<4, OutSize, InSize, true, true, false, false, simd::UsePrebiasedSignedVnni>(outPtrs, inPtrs,
																								  procWeight, procBias);

	for (int b = 0; b < 4; ++b) {
		for (int o = 0; o < OutSize; ++o) {
			uint32_t expected = static_cast<uint32_t>(rawBias[o]);
			for (int k = 0; k < InSize; ++k) {
				const int32_t prod =
					static_cast<int32_t>(inputs[b][k]) * static_cast<int32_t>(rawWeight[o * InSize + k]);
				expected += static_cast<uint32_t>(prod);
			}
			if (outputs[b][o] != static_cast<int32_t>(expected))
				throw std::runtime_error("Prebiased signed linearBatch mismatch");
		}
	}
}

template <simd::InstructionType Inst> void test_dot_products() {
	using I8 = simd::detail::VecOp<int8_t, Inst>;
	using I32 = simd::detail::VecOp<int32_t, Inst>;
	using LS8 = simd::detail::VecLoadStore<int8_t, 64, Inst>;
	using LS32 = simd::detail::VecLoadStore<int32_t, 64, Inst>;
	constexpr int width = sizeof(typename I8::R);
	alignas(64) int8_t input[width], weight[width];
	alignas(64) int32_t output[width / 4];
	constexpr int bias = 123456;
	auto check = [&](bool signedInput) {
		auto acc = I32::set1(bias);
		if (signedInput)
			I8::dot4_i8i8_accum(acc, LS8::load(input), LS8::load(weight));
		else
			I8::dot4_u7i8_accum(acc, LS8::load(input), LS8::load(weight));
		LS32::store(output, acc);
		for (int lane = 0; lane < width / 4; ++lane) {
			int expected = bias;
			for (int j = 0; j < 4; ++j)
				expected += int(input[4 * lane + j]) * int(weight[4 * lane + j]);
			if (output[lane] != expected)
				throw std::runtime_error("SIMD dot product differs from scalar arithmetic");
		}
	};
	// Exhaust every signed byte pair, including -128 and same-sign saturation edges.
	for (int a = -128; a <= 127; ++a)
		for (int b = -128; b <= 127; ++b) {
			for (int lane = 0; lane < width; ++lane) {
				input[lane] = int8_t(a);
				weight[lane] = int8_t(b);
			}
			check(true);
			if (a >= 0)
				check(false);
		}
	// Mixed lanes exercise cancellation and lane grouping independently of broadcast cases.
	for (int seed = 0; seed < 512; ++seed) {
		for (int lane = 0; lane < width; ++lane) {
			input[lane] = int8_t((seed * 37 + lane * 59) % 256 - 128);
			weight[lane] = int8_t((seed * 83 + lane * 13) % 256 - 128);
		}
		check(true);
		for (auto& value : input)
			value = int8_t(uint8_t(value) & 127);
		check(false);
	}
}

int main() {
	try {
		test_dot_products<simd::SSE>();
#ifdef USE_AVX2
		test_dot_products<simd::AVX2>();
#endif
#ifdef USE_AVX512
		test_dot_products<simd::AVX512>();
#endif
		test_signed_linear_prebiased<64, 64>();
		test_signed_linear_prebiased<4, 64>();
		test_signed_linear_prebiased<4, 32>();
		test_signed_linear_prebiased<8, 32>();
		test_signed_linear_prebiased<4, 16>();
		test_signed_linear_batch_prebiased();
		std::cout << "NNUE SIMD dot products and prebiased linear layers match scalar arithmetic\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
