// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2024-2026 Momoku contributors

#include "nnue/layers/vec.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace simd = Momoku::NNUE::simd;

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
		std::cout << "NNUE SIMD dot products match scalar arithmetic\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
