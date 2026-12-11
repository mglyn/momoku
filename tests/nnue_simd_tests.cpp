// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2024-2026 Momoku contributors

#include "nnue/layers/activation.h"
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

template <int BatchN, int OutSize, int InSize> void test_signed_linear_batch_shape() {
	alignas(64) int8_t rawWeight[OutSize * InSize];
	alignas(64) int8_t procWeight[OutSize * InSize];
	alignas(64) int32_t rawBias[OutSize];
	alignas(64) int32_t procBias[OutSize];
	alignas(64) int8_t inputs[BatchN][InSize];
	alignas(64) int32_t outputs[BatchN][OutSize];

	for (int o = 0; o < OutSize; ++o) {
		rawBias[o] = (o % 2 == 0) ? INT32_MIN : INT32_MAX;
		for (int k = 0; k < InSize; ++k)
			rawWeight[o * InSize + k] = static_cast<int8_t>((o * 37 + k * 19) % 256 - 128);
	}
	for (int b = 0; b < BatchN; ++b)
		for (int k = 0; k < InSize; ++k)
			inputs[b][k] = (b == 0) ? int8_t(0) : static_cast<int8_t>((b * 83 + k * 23) % 256 - 128);

	std::memcpy(procWeight, rawWeight, sizeof(rawWeight));
	std::memcpy(procBias, rawBias, sizeof(rawBias));
	simd::preprocessLinearSigned<OutSize, InSize>(procWeight, procBias);

	int32_t* outPtrs[BatchN];
	const int8_t* inPtrs[BatchN];
	for (int b = 0; b < BatchN; ++b) {
		outPtrs[b] = outputs[b];
		inPtrs[b] = inputs[b];
	}
	simd::linearBatch<BatchN, OutSize, InSize, true, true, false, false, simd::UsePrebiasedSigned<>>(
		outPtrs, inPtrs, procWeight, procBias);

	for (int b = 0; b < BatchN; ++b) {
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

template <int BatchN, int OutSize, int InSize> void test_unsigned_linear_batch_shape() {
	alignas(64) int8_t rawWeight[OutSize * InSize];
	alignas(64) int8_t procWeight[OutSize * InSize];
	alignas(64) int32_t bias[OutSize];
	alignas(64) int8_t inputs[BatchN][InSize];
	alignas(64) int32_t outputs[BatchN][OutSize];

	for (int o = 0; o < OutSize; ++o) {
		bias[o] = o * 91 - 1234;
		for (int k = 0; k < InSize; ++k)
			rawWeight[o * InSize + k] = static_cast<int8_t>((o * 41 + k * 17) % 256 - 128);
	}
	for (int b = 0; b < BatchN; ++b)
		for (int k = 0; k < InSize; ++k)
			inputs[b][k] = static_cast<int8_t>((b * 53 + k * 29) & 127);

	std::memcpy(procWeight, rawWeight, sizeof(rawWeight));
	simd::preprocessLinear<OutSize, InSize>(procWeight);

	int32_t* outPtrs[BatchN];
	const int8_t* inPtrs[BatchN];
	for (int b = 0; b < BatchN; ++b) {
		outPtrs[b] = outputs[b];
		inPtrs[b] = inputs[b];
	}
	simd::linearBatch<BatchN, OutSize, InSize>(outPtrs, inPtrs, procWeight, bias);

	for (int b = 0; b < BatchN; ++b) {
		for (int o = 0; o < OutSize; ++o) {
			int32_t expected = bias[o];
			for (int k = 0; k < InSize; ++k)
				expected += static_cast<int32_t>(inputs[b][k]) * static_cast<int32_t>(rawWeight[o * InSize + k]);
			if (outputs[b][o] != expected)
				throw std::runtime_error("Unsigned linearBatch mismatch");
		}
	}
}

void test_unaligned_linear_batch() {
	constexpr int OutSize = 16;
	constexpr int InSize = 32;

	// int8 linearBatch with Alignment=1 and input buffers offset by 1 byte.
	{
		alignas(64) int8_t rawWeight[OutSize * InSize];
		alignas(64) int8_t procWeight[OutSize * InSize];
		alignas(64) int32_t rawBias[OutSize];
		alignas(64) int32_t procBias[OutSize];
		alignas(64) int8_t inStorage[2][InSize + 4]{};
		alignas(64) int32_t outputs[2][OutSize];

		for (int o = 0; o < OutSize; ++o) {
			rawBias[o] = o * 77 - 500;
			for (int k = 0; k < InSize; ++k)
				rawWeight[o * InSize + k] = static_cast<int8_t>((o * 23 + k * 13) % 256 - 128);
		}
		for (int b = 0; b < 2; ++b)
			for (int k = 0; k < InSize; ++k)
				inStorage[b][1 + k] = static_cast<int8_t>((b * 59 + k * 29) % 256 - 128);

		std::memcpy(procWeight, rawWeight, sizeof(rawWeight));
		std::memcpy(procBias, rawBias, sizeof(rawBias));
		simd::preprocessLinearSigned<OutSize, InSize, 1>(procWeight, procBias);

		int32_t* const outPtrs[2] = {outputs[0], outputs[1]};
		const int8_t* const inPtrs[2] = {inStorage[0] + 1, inStorage[1] + 1};
		simd::linearBatch<2, OutSize, InSize, true, true, false, false, simd::UsePrebiasedSigned<>, 1>(
			outPtrs, inPtrs, procWeight, procBias);

		for (int b = 0; b < 2; ++b) {
			for (int o = 0; o < OutSize; ++o) {
				uint32_t expected = static_cast<uint32_t>(rawBias[o]);
				for (int k = 0; k < InSize; ++k)
					expected += static_cast<uint32_t>(static_cast<int32_t>(inPtrs[b][k]) *
													  static_cast<int32_t>(rawWeight[o * InSize + k]));
				if (outputs[b][o] != static_cast<int32_t>(expected))
					throw std::runtime_error("Unaligned int8 linearBatch mismatch");
			}
		}
	}

	// int16 linearBatch16 with Alignment=2 and input buffers offset by 1 int16_t.
	{
		alignas(64) int16_t rawWeight[OutSize * InSize];
		alignas(64) int16_t procWeight[OutSize * InSize];
		alignas(64) int32_t bias[OutSize];
		alignas(64) int16_t inStorage[2][InSize + 4]{};
		alignas(64) int32_t outputs[2][OutSize];

		for (int o = 0; o < OutSize; ++o) {
			bias[o] = o * 313 - 1000;
			for (int k = 0; k < InSize; ++k)
				rawWeight[o * InSize + k] = static_cast<int16_t>((o * 41 + k * 17) % 512 - 256);
		}
		for (int b = 0; b < 2; ++b)
			for (int k = 0; k < InSize; ++k)
				inStorage[b][1 + k] = static_cast<int16_t>((b * 71 + k * 37) % 512 - 256);

		std::memcpy(procWeight, rawWeight, sizeof(rawWeight));
		simd::preprocessLinear<OutSize, InSize, 2, simd::NativeInstType, int16_t>(procWeight);

		int32_t* const outPtrs[2] = {outputs[0], outputs[1]};
		const int16_t* const inPtrs[2] = {inStorage[0] + 1, inStorage[1] + 1};
		simd::linearBatch16<2, OutSize, InSize, true, true, false, 2>(outPtrs, inPtrs, procWeight, bias);

		for (int b = 0; b < 2; ++b) {
			for (int o = 0; o < OutSize; ++o) {
				int32_t expected = bias[o];
				for (int k = 0; k < InSize; ++k) {
					const int32_t v = inPtrs[b][k] > 0 ? int32_t(inPtrs[b][k]) : 0;
					expected += v * int32_t(rawWeight[o * InSize + k]);
				}
				if (outputs[b][o] != expected)
					throw std::runtime_error("Unaligned int16 linearBatch16 mismatch");
			}
		}
	}
}

void test_scalar_signed_linear() {
	static_assert(!simd::UsePrebiasedSigned<simd::SCALAR>, "SCALAR kernel must not enable VNNI prebiasing");
	constexpr int OutSize = 4;
	constexpr int InSize = 16;
	alignas(16) int8_t weight[OutSize * InSize]{};
	alignas(16) int32_t bias[OutSize]{};
	alignas(16) int8_t input[InSize]{};
	alignas(16) int32_t output[OutSize]{};

	weight[0] = 1;
	simd::preprocessLinearSigned<OutSize, InSize, 16, simd::SCALAR>(weight, bias);
	simd::linear<OutSize, InSize, true, true, false, false, 16, simd::SCALAR, int32_t, int8_t,
				 simd::UsePrebiasedSigned<simd::SCALAR>>(output, input, weight, bias);
	for (int o = 0; o < OutSize; ++o) {
		if (output[o] != 0)
			throw std::runtime_error("SCALAR signed linear zero-input mismatch");
	}
	input[0] = 5;
	simd::linear<OutSize, InSize, true, true, false, false, 16, simd::SCALAR, int32_t, int8_t,
				 simd::UsePrebiasedSigned<simd::SCALAR>>(output, input, weight, bias);
	if (output[0] != 5 || output[1] != 0 || output[2] != 0 || output[3] != 0)
		throw std::runtime_error("SCALAR signed linear active-input mismatch");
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

template <simd::InstructionType Inst> void test_nopermute_activations_and_dynamic_pack() {
	constexpr int Align = (Inst == simd::AVX512) ? 64 : (Inst == simd::AVX2 ? 32 : 16);

	// 1. crelu(NoPermute=true) + preprocessCreluInputCols must match permuted crelu + linear.
	{
		constexpr int InSize = 64;
		constexpr int OutSize = 64;
		alignas(64) int32_t rawIn[InSize];
		alignas(64) int8_t refAct[InSize], noPermAct[InSize];
		alignas(64) int8_t refW[OutSize * InSize], noPermW[OutSize * InSize];
		alignas(64) int32_t bias[OutSize], refOut[OutSize], noPermOut[OutSize];

		for (int i = 0; i < InSize; ++i)
			rawIn[i] = ((i * 193 - 5120) % 24000);
		for (int o = 0; o < OutSize; ++o) {
			bias[o] = o * 73 - 900;
			for (int k = 0; k < InSize; ++k)
				refW[o * InSize + k] = static_cast<int8_t>((o * 31 + k * 47) % 256 - 128);
		}
		std::memcpy(noPermW, refW, sizeof(refW));

		simd::crelu<InSize, 128, false, Align, Inst, false>(refAct, rawIn);
		simd::crelu<InSize, 128, false, Align, Inst, true>(noPermAct, rawIn);

		simd::preprocessLinear<OutSize, InSize, Align, Inst>(refW);
		simd::preprocessCreluInputCols<OutSize, InSize, Inst>(noPermW);
		simd::preprocessLinear<OutSize, InSize, Align, Inst>(noPermW);

		simd::linear<OutSize, InSize, false, true, false, false, Align, Inst>(refOut, refAct, refW, bias);
		simd::linear<OutSize, InSize, false, true, false, false, Align, Inst>(noPermOut, noPermAct, noPermW, bias);
		for (int o = 0; o < OutSize; ++o) {
			if (refOut[o] != noPermOut[o])
				throw std::runtime_error("NoPermute crelu + preprocessCreluInputCols mismatch");
		}
	}

	// 2. Unpermuted crelu + dot2(NoPermute=true) + preprocessDot2InputCols must match permuted path.
	{
		constexpr int MidSize = 128;
		constexpr int OutSize = 64;
		alignas(64) int32_t rawUp1[MidSize], rawUp2[MidSize];
		alignas(64) int8_t refU1[MidSize], refU2[MidSize], npU1[MidSize], npU2[MidSize];
		alignas(64) int8_t refDot[OutSize], npDot[OutSize];
		alignas(64) int8_t refW[OutSize * OutSize], npW[OutSize * OutSize];
		alignas(64) int32_t refB[OutSize], npB[OutSize], refOut[OutSize], npOut[OutSize];

		for (int i = 0; i < MidSize; ++i) {
			rawUp1[i] = ((i * 257 - 7000) % 26000);
			rawUp2[i] = ((i * 311 - 11000) % 26000);
		}
		for (int o = 0; o < OutSize; ++o) {
			refB[o] = npB[o] = o * 59 - 1500;
			for (int k = 0; k < OutSize; ++k)
				refW[o * OutSize + k] = static_cast<int8_t>((o * 23 + k * 61) % 256 - 128);
		}
		std::memcpy(npW, refW, sizeof(refW));

		simd::crelu<MidSize, 128, false, Align, Inst, false>(refU1, rawUp1);
		simd::crelu<MidSize, 128, true, Align, Inst, false>(refU2, rawUp2);
		simd::dot2<OutSize, 128, Align, Inst, false>(refDot, refU1, refU2);

		simd::crelu<MidSize, 128, false, Align, Inst, true>(npU1, rawUp1);
		simd::crelu<MidSize, 128, true, Align, Inst, true>(npU2, rawUp2);
		simd::dot2<OutSize, 128, Align, Inst, true>(npDot, npU1, npU2);

		simd::preprocessLinearSigned<OutSize, OutSize, Align, Inst>(refW, refB);
		simd::preprocessDot2InputCols<OutSize, OutSize, Inst>(npW);
		simd::preprocessLinearSigned<OutSize, OutSize, Align, Inst>(npW, npB);

		constexpr bool Preb = simd::UsePrebiasedSigned<Inst>;
		simd::linear<OutSize, OutSize, true, true, false, false, Align, Inst, int32_t, int8_t, Preb>(refOut, refDot,
																									 refW, refB);
		simd::linear<OutSize, OutSize, true, true, false, false, Align, Inst, int32_t, int8_t, Preb>(npOut, npDot, npW,
																									 npB);
		for (int o = 0; o < OutSize; ++o) {
			if (refOut[o] != npOut[o])
				throw std::runtime_error("NoPermute dot2 + preprocessDot2InputCols mismatch");
		}
	}

	// 3. preprocessDynamicPack32 + unpermuted packs must match crelu<..., 1, true> int16 output.
	{
		constexpr int DynSize = 64;
		constexpr int HyperIn = 32;
		alignas(64) int8_t in[HyperIn];
		alignas(64) int8_t refW[DynSize * HyperIn], npW[DynSize * HyperIn];
		alignas(64) int32_t refB[DynSize], npB[DynSize];
		alignas(64) int32_t refL2[DynSize], npL2[DynSize];
		alignas(64) int16_t refI16[DynSize], npI16[DynSize];

		for (int k = 0; k < HyperIn; ++k)
			in[k] = static_cast<int8_t>((k * 17) & 127);
		for (int o = 0; o < DynSize; ++o) {
			refB[o] = npB[o] = o * 211 - 4000;
			for (int k = 0; k < HyperIn; ++k)
				refW[o * HyperIn + k] = static_cast<int8_t>((o * 43 + k * 29) % 256 - 128);
		}
		std::memcpy(npW, refW, sizeof(refW));

		simd::preprocessLinear<DynSize, HyperIn, Align, Inst>(refW);
		simd::preprocessDynamicPack32<DynSize, HyperIn, Inst>(npW, npB);
		simd::preprocessLinear<DynSize, HyperIn, Align, Inst>(npW);

		simd::linear<DynSize, HyperIn, false, true, false, false, Align, Inst>(refL2, in, refW, refB);
		simd::linear<DynSize, HyperIn, false, true, false, false, Align, Inst>(npL2, in, npW, npB);

		simd::crelu<DynSize, 1, true, Align, Inst>(refI16, refL2);
		using InB = simd::detail::VecBatch<DynSize, int32_t, Inst>;
		using OutB = simd::detail::VecBatch<DynSize, int16_t, Inst>;
		using I32LS = simd::detail::VecLoadStore<int32_t, Align, Inst>;
		using I16LS = simd::detail::VecLoadStore<int16_t, Align, Inst>;
		using I32Pack = simd::detail::VecPack<int32_t, int16_t, Inst>;
		for (int b = 0; b < OutB::NumBatch; ++b) {
			auto a = I32LS::load(npL2 + (b * 2 + 0) * InB::RegWidth);
			auto c = I32LS::load(npL2 + (b * 2 + 1) * InB::RegWidth);
			I16LS::store(npI16 + b * OutB::RegWidth, I32Pack::packs(a, c));
		}
		for (int o = 0; o < DynSize; ++o) {
			if (refI16[o] != npI16[o])
				throw std::runtime_error("preprocessDynamicPack32 + packs mismatch");
		}
	}
}

int main() {
	try {
		test_dot_products<simd::SSE>();
		test_nopermute_activations_and_dynamic_pack<simd::SSE>();
#ifdef USE_AVX2
		test_dot_products<simd::AVX2>();
		test_nopermute_activations_and_dynamic_pack<simd::AVX2>();
#endif
#ifdef USE_AVX512
		test_dot_products<simd::AVX512>();
		test_nopermute_activations_and_dynamic_pack<simd::AVX512>();
#endif
		test_signed_linear_prebiased<64, 64>();
		test_signed_linear_prebiased<4, 64>();
		test_signed_linear_prebiased<4, 32>();
		test_signed_linear_prebiased<8, 32>();
		test_signed_linear_prebiased<4, 16>();
		test_signed_linear_batch_shape<4, 64, 64>();
		test_signed_linear_batch_shape<4, 80, 64>();
		test_signed_linear_batch_shape<4, 128, 64>();
		test_signed_linear_batch_shape<4, 72, 64>();
		test_unsigned_linear_batch_shape<4, 64, 64>();
		test_unsigned_linear_batch_shape<4, 80, 64>();
		test_unsigned_linear_batch_shape<4, 128, 64>();
		test_unsigned_linear_batch_shape<4, 72, 64>();
		test_signed_linear_batch_shape<2, 4, 64>();
		test_signed_linear_batch_shape<2, 4, 32>();
		test_signed_linear_batch_shape<2, 8, 32>();
		test_signed_linear_batch_shape<2, 4, 16>();
		test_unaligned_linear_batch();
		test_scalar_signed_linear();
		std::cout << "NNUE SIMD dot products and prebiased linear layers match scalar arithmetic\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
