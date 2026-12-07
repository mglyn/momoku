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

#include "nnue_accumulator.h"
#include "layers/linear.h"
#include "layers/activation.h"

namespace Momoku::NNUE {
namespace {
// We can only use alignment 16 here due to a bug in the weight layout:
// policy_output_weight is only aligned to a 16-byte boundary.
using F32LSAlign16 = simd::detail::VecLoadStore<float, 16, IT>;

template <int OutSize, int InSize>
inline void
starBlock(int8_t output[OutSize], int8_t input[InSize], const StarBlockWeight<OutSize, InSize> &w)
{
    alignas(Alignment) int32_t upi32[OutSize * 2];
    alignas(Alignment) int8_t  up1[OutSize * 2], up2[OutSize * 2];
    simd::linear<OutSize * 2, InSize>(upi32,
                                      input,
                                      w.value_corner_up1.weight,
                                      w.value_corner_up1.bias);
    simd::crelu<OutSize * 2, 128>(up1, upi32);

    simd::linear<OutSize * 2, InSize>(upi32,
                                      input,
                                      w.value_corner_up2.weight,
                                      w.value_corner_up2.bias);
    simd::crelu<OutSize * 2, 128, true>(up2, upi32);

    alignas(Alignment) int8_t dotsum[OutSize];
    simd::dot2<OutSize, 128>(dotsum, up1, up2);

    alignas(Alignment) int32_t outputi32[OutSize];
    simd::linear<OutSize, OutSize, true, true, false, false, Alignment, IT, int32_t, int8_t,
                 simd::UsePrebiasedSignedVnni>(outputi32,
                                               dotsum,
                                               w.value_corner_down.weight,
                                               w.value_corner_down.bias);
    simd::crelu<OutSize, 128>(output, outputi32);
}

template <int OutSize, int InSize>
inline void starBlock4(int8_t *out0,
                       int8_t *out1,
                       int8_t *out2,
                       int8_t *out3,
                       int8_t *in0,
                       int8_t *in1,
                       int8_t *in2,
                       int8_t *in3,
                       const StarBlockWeight<OutSize, InSize> &w)
{
    if constexpr (IT == simd::AVX512 || (IT == simd::AVX2 && simd::HasVnni)) {
        alignas(Alignment) int32_t upi32[4][OutSize * 2];
        alignas(Alignment) int8_t  up1[4][OutSize * 2];
        alignas(Alignment) int8_t  up2[4][OutSize * 2];

        int32_t *const      upOut[4] = {upi32[0], upi32[1], upi32[2], upi32[3]};
        const int8_t *const inAll[4] = {in0, in1, in2, in3};

        simd::linearBatch<4, OutSize * 2, InSize>(upOut, inAll, w.value_corner_up1.weight,
                                                  w.value_corner_up1.bias);
        for (int k = 0; k < 4; ++k)
            simd::crelu<OutSize * 2, 128>(up1[k], upi32[k]);

        simd::linearBatch<4, OutSize * 2, InSize>(upOut, inAll, w.value_corner_up2.weight,
                                                  w.value_corner_up2.bias);
        for (int k = 0; k < 4; ++k)
            simd::crelu<OutSize * 2, 128, true>(up2[k], upi32[k]);

        alignas(Alignment) int8_t dotsum[4][OutSize];
        for (int k = 0; k < 4; ++k)
            simd::dot2<OutSize, 128>(dotsum[k], up1[k], up2[k]);

        alignas(Alignment) int32_t outputi32[4][OutSize];
        int32_t *const      downOut[4] = {outputi32[0], outputi32[1], outputi32[2], outputi32[3]};
        const int8_t *const downIn[4]  = {dotsum[0], dotsum[1], dotsum[2], dotsum[3]};
        simd::linearBatch<4, OutSize, OutSize, true, true, false, false, simd::UsePrebiasedSignedVnni>(
            downOut, downIn, w.value_corner_down.weight, w.value_corner_down.bias);

        simd::crelu<OutSize, 128>(out0, outputi32[0]);
        simd::crelu<OutSize, 128>(out1, outputi32[1]);
        simd::crelu<OutSize, 128>(out2, outputi32[2]);
        simd::crelu<OutSize, 128>(out3, outputi32[3]);
    } else if constexpr (IT == simd::AVX2) {
        alignas(Alignment) int32_t upi32[2][OutSize * 2];
        alignas(Alignment) int8_t  up1[4][OutSize * 2];
        alignas(Alignment) int8_t  up2[4][OutSize * 2];

        int32_t *const      upOut[2] = {upi32[0], upi32[1]};
        const int8_t *const inA[2]   = {in0, in1};
        const int8_t *const inB[2]   = {in2, in3};

        simd::linearBatch<2, OutSize * 2, InSize>(upOut, inA, w.value_corner_up1.weight,
                                                  w.value_corner_up1.bias);
        simd::crelu<OutSize * 2, 128>(up1[0], upi32[0]);
        simd::crelu<OutSize * 2, 128>(up1[1], upi32[1]);
        simd::linearBatch<2, OutSize * 2, InSize>(upOut, inB, w.value_corner_up1.weight,
                                                  w.value_corner_up1.bias);
        simd::crelu<OutSize * 2, 128>(up1[2], upi32[0]);
        simd::crelu<OutSize * 2, 128>(up1[3], upi32[1]);

        simd::linearBatch<2, OutSize * 2, InSize>(upOut, inA, w.value_corner_up2.weight,
                                                  w.value_corner_up2.bias);
        simd::crelu<OutSize * 2, 128, true>(up2[0], upi32[0]);
        simd::crelu<OutSize * 2, 128, true>(up2[1], upi32[1]);
        simd::linearBatch<2, OutSize * 2, InSize>(upOut, inB, w.value_corner_up2.weight,
                                                  w.value_corner_up2.bias);
        simd::crelu<OutSize * 2, 128, true>(up2[2], upi32[0]);
        simd::crelu<OutSize * 2, 128, true>(up2[3], upi32[1]);

        int8_t *const outs[4] = {out0, out1, out2, out3};
        for (int k = 0; k < 4; ++k) {
            alignas(Alignment) int8_t  dotsum[OutSize];
            alignas(Alignment) int32_t outputi32[OutSize];
            simd::dot2<OutSize, 128>(dotsum, up1[k], up2[k]);
            simd::linear<OutSize, OutSize, true, true, false, false, Alignment, IT, int32_t, int8_t,
                         simd::UsePrebiasedSignedVnni>(outputi32, dotsum, w.value_corner_down.weight,
                                                       w.value_corner_down.bias);
            simd::crelu<OutSize, 128>(outs[k], outputi32);
        }
    } else {
        starBlock<OutSize, InSize>(out0, in0, w);
        starBlock<OutSize, InSize>(out1, in1, w);
        starBlock<OutSize, InSize>(out2, in2, w);
        starBlock<OutSize, InSize>(out3, in3, w);
    }
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType &valueSum)
{
    typedef Batch<FeatureDim, int32_t> VSumB;
    for (int b = 0; b < VSumB::NumBatch; b++) {
        const int off = b * VSumB::RegWidth;
        auto      acc = I32LS::load(valueSum.group[0][0].data() + off);
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[0][1].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[0][2].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[1][0].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[1][1].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[1][2].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[2][0].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[2][1].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[2][2].data() + off));
        I32LS::store(global + off, acc);
    }
}

}  // namespace

std::tuple<float, float, float> Accumulator::evaluateValue(const Weight &w) const
{
    const auto &valueSum = valueSumTable[currentVersion];
    const auto &bucket   = w.buckets[0];

    // convert value sum from int32 to int8
    // global feature sum (derived from the 9 group sums, which are read below)
    alignas(Alignment) int32_t globalSum[FeatureDim];
    sumValueGroups(globalSum, valueSum);
    alignas(Alignment) int8_t layer0[FeatureDim + ValueDim * 4];
    simd::crelu<FeatureDim, 256, true>(layer0, globalSum);
    // group feature sum
    alignas(Alignment) int8_t group0[ValueSumType::NGroup][ValueSumType::NGroup][FeatureDim];
    for (int i = 0; i < ValueSumType::NGroup; i++)
        for (int j = 0; j < ValueSumType::NGroup; j++)
            simd::crelu<FeatureDim, 32, true>(group0[i][j], valueSum.group[i][j].data());

    // group linear layer
    alignas(Alignment) int8_t group1[ValueSumType::NGroup][ValueSumType::NGroup][ValueDim];

    starBlock4<ValueDim, FeatureDim>(group1[0][0], group1[0][2], group1[2][0], group1[2][2],
                                     group0[0][0], group0[0][2], group0[2][0], group0[2][2],
                                     bucket.value_corner);

    starBlock4<ValueDim, FeatureDim>(group1[0][1], group1[1][0], group1[1][2], group1[2][1],
                                     group0[0][1], group0[1][0], group0[1][2], group0[2][1],
                                     bucket.value_edge);

    starBlock<ValueDim, FeatureDim>(group1[1][1], group0[1][1], bucket.value_center);

    // average pooling
    alignas(Alignment) int8_t group2[2][2][ValueDim];
    using I8B = Batch<ValueDim, int8_t>;
    for (int b = 0; b < I8B::NumBatch; b++) {
        auto v00 = I8LS::load(group1[0][0] + b * I8B::RegWidth);
        auto v01 = I8LS::load(group1[0][1] + b * I8B::RegWidth);
        auto v02 = I8LS::load(group1[0][2] + b * I8B::RegWidth);
        auto v10 = I8LS::load(group1[1][0] + b * I8B::RegWidth);
        auto v11 = I8LS::load(group1[1][1] + b * I8B::RegWidth);
        auto v12 = I8LS::load(group1[1][2] + b * I8B::RegWidth);
        auto v20 = I8LS::load(group1[2][0] + b * I8B::RegWidth);
        auto v21 = I8LS::load(group1[2][1] + b * I8B::RegWidth);
        auto v22 = I8LS::load(group1[2][2] + b * I8B::RegWidth);

        auto q00 = I8Op::avg(I8Op::avg(v00, v01), I8Op::avg(v10, v11));
        auto q01 = I8Op::avg(I8Op::avg(v01, v02), I8Op::avg(v11, v12));
        auto q10 = I8Op::avg(I8Op::avg(v10, v11), I8Op::avg(v20, v21));
        auto q11 = I8Op::avg(I8Op::avg(v11, v12), I8Op::avg(v21, v22));

        I8LS::store(group2[0][0] + b * I8B::RegWidth, q00);
        I8LS::store(group2[0][1] + b * I8B::RegWidth, q01);
        I8LS::store(group2[1][0] + b * I8B::RegWidth, q10);
        I8LS::store(group2[1][1] + b * I8B::RegWidth, q11);
    }

    // quadrant linear layer
    starBlock4<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim,
                                   layer0 + FeatureDim + 1 * ValueDim,
                                   layer0 + FeatureDim + 2 * ValueDim,
                                   layer0 + FeatureDim + 3 * ValueDim,
                                   group2[0][0],
                                   group2[0][1],
                                   group2[1][0],
                                   group2[1][1],
                                   bucket.value_quad);

    // linear 1
    alignas(Alignment) int32_t layer1i32[ValueDim];
    alignas(Alignment) int8_t  layer1[ValueDim];
    simd::linear<ValueDim, FeatureDim + ValueDim * 4>(layer1i32,
                                                      layer0,
                                                      bucket.value_l1.weight,
                                                      bucket.value_l1.bias);
    simd::crelu<ValueDim, 128>(layer1, layer1i32);

    // linear 2
    alignas(Alignment) int32_t layer2i32[ValueDim];
    alignas(Alignment) int8_t  layer2[ValueDim];
    simd::linear<ValueDim, ValueDim>(layer2i32,
                                     layer1,
                                     bucket.value_l2.weight,
                                     bucket.value_l2.bias);
    simd::crelu<ValueDim, 128>(layer2, layer2i32);

    // linear 3 final
    alignas(Alignment) int32_t layer3i32[4];
    simd::linear<4, ValueDim>(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

    const float scale = 1.0f / (128 * 128);
    return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

void Accumulator::evaluatePolicy(const Weight &w, const int *candidates, int count, float *scores) const
{
    const auto &valueSum = valueSumTable[currentVersion];
    const auto &bucket   = w.buckets[0];

    alignas(Alignment) int32_t globalSum[FeatureDim];
    sumValueGroups(globalSum, valueSum);
    alignas(Alignment) int8_t layer0[FeatureDim];
    simd::crelu<FeatureDim, 256, true>(layer0, globalSum);

    // policy pwconv weight layer
    alignas(Alignment) int32_t layer1i32[PolicyDim * 2];
    alignas(Alignment) int8_t  layer1[PolicyDim * 2];
    simd::linear<PolicyDim * 2, FeatureDim>(layer1i32,
                                            layer0,
                                            bucket.policy_pwconv_layer_l1.weight,
                                            bucket.policy_pwconv_layer_l1.bias);
    simd::crelu<PolicyDim * 2, 128>(layer1, layer1i32);

    alignas(Alignment) int32_t layer2i32[PolicyPWConvDim * PolicyDim + PolicyPWConvDim];
    alignas(Alignment) int16_t pwconvWeighti16[PolicyPWConvDim * PolicyDim];
    alignas(Alignment) int32_t pwconvBiasi32[PolicyPWConvDim];
    simd::linear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
        layer2i32,
        layer1,
        bucket.policy_pwconv_layer_l2.weight,
        bucket.policy_pwconv_layer_l2.bias);
    simd::crelu<PolicyPWConvDim * PolicyDim, 1, true>(pwconvWeighti16, layer2i32);
    // To get pwconv bias, we need to scale the output of layer2 by 128
    {
        typedef Batch<PolicyPWConvDim, int32_t> B;
        for (int i = 0; i < B::NumBatch; i++) {
            auto data = I32LS::load(layer2i32 + PolicyPWConvDim * PolicyDim + i * B::RegWidth);
            data      = I32Op::slli<7>(data);  // scale by 128
            I32LS::store(pwconvBiasi32 + i * B::RegWidth, data);
        }
    }

    const int outerVersionIdxBase = currentVersion * outerBoardSize * outerBoardSize;
    typedef Batch<PolicyPWConvDim, float> PWConvB;
    F32Op::R outputWReg[PWConvB::NumBatch];
    for (int b = 0; b < PWConvB::NumBatch; b++)
        outputWReg[b] = F32LSAlign16::load(bucket.policy_output_weight + b * PWConvB::RegWidth);

    auto scorePolicyOutput = [&](const int32_t *policyLayer1i32) -> float {
        auto policyAccum = F32Op::setzero();
        for (int b = 0; b < PWConvB::NumBatch; b++) {
            auto featI32 = I32LS::load(policyLayer1i32 + b * PWConvB::RegWidth);
            featI32      = I32Op::max(featI32, I32Op::setzero());
            auto featF32 = Convert<int32_t, float>::convert1(featI32);
            policyAccum  = F32Op::fmadd(featF32, outputWReg[b], policyAccum);
        }
        return F32Op::reduceadd(policyAccum) + bucket.policy_output_bias;
    };

    static_assert(PolicyDim <= FeatDWConvDim,
                  "Assume PolicyDim <= FeatDWConvDim in evaluatePolicy()!");
    int i = 0;
    if constexpr (IT == simd::AVX512 || IT == simd::AVX2) {
        alignas(Alignment) int32_t policyLayer1i32[4][PolicyPWConvDim];
        int32_t *const             batchOut[4] = {
            policyLayer1i32[0], policyLayer1i32[1], policyLayer1i32[2], policyLayer1i32[3]};
        for (; i + 3 < count; i += 4) {
            const int16_t *batchIn[4];
            for (int k = 0; k < 4; ++k) {
                const int cell       = candidates[i + k];
                const int outerIdx   = (cell / boardSize + 1) * outerBoardSize + cell % boardSize + 1;
                const int mapConvIdx = versionOuterIndexTable[outerVersionIdxBase + outerIdx];
                batchIn[k]           = mapConv[mapConvIdx].data();
            }
            simd::linearBatch16<4, PolicyPWConvDim, PolicyDim, true, true, false>(
                batchOut, batchIn, pwconvWeighti16, pwconvBiasi32);
            for (int k = 0; k < 4; ++k)
                scores[i + k] = scorePolicyOutput(policyLayer1i32[k]);
        }
    }
    for (; i < count; ++i) {
        const int cell       = candidates[i];
        const int outerIdx   = (cell / boardSize + 1) * outerBoardSize + cell % boardSize + 1;
        const int mapConvIdx = versionOuterIndexTable[outerVersionIdxBase + outerIdx];

        alignas(Alignment) int32_t policyLayer1i32[PolicyPWConvDim];
        simd::linear<PolicyPWConvDim, PolicyDim, false, true, true>(policyLayer1i32,
                                                                    mapConv[mapConvIdx].data(),
                                                                    pwconvWeighti16,
                                                                    pwconvBiasi32);
        scores[i] = scorePolicyOutput(policyLayer1i32);
    }
}

}  // namespace Momoku::NNUE
