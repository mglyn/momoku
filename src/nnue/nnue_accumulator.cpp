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
#include "layers/activation.h"

#include <numeric>

namespace Momoku::NNUE {
namespace {
inline void prefetchFeature(const int16_t *row)
{
    for (size_t offset = 0; offset < FeatureDim * sizeof(*row); offset += 64)
        _mm_prefetch(reinterpret_cast<const char *>(row) + offset, _MM_HINT_T0);
}
}  // namespace

/// Init the line-shape codes of all cells for an empty board (version 0).
void Accumulator::initIndexTable()
{
    constexpr int length = 11;  // length of line shape
    constexpr int half   = length / 2;

    /// Get an empty line encoding with the given border distance.
    /// @param left The distance to the left border, in range [0, length/2].
    /// @param right The distance to the right border, in range [0, length/2].
    auto get_border_encoding = [=](int left, int right) -> uint32_t {
        assert(0 <= left && left <= half);
        assert(0 <= right && right <= half);

        if (left == half && right == half)
            return 0;
        else if (right == half)  // (left < half)
        {
            uint32_t code      = 2 * Power3[length];
            int      left_dist = half - left;
            for (int i = 1; i < left_dist; i++)
                code += 1 * Power3[length - i];
            return code;
        }
        else  // (right < half && left <= half)
        {
            uint32_t code       = 1 * Power3[length];
            int      left_dist  = half - left;
            int      right_dist = half - right;
            int      right_twos = std::min(left_dist, right_dist);
            int      left_twos  = std::min(left_dist, right_dist - 1);

            for (int i = 0; i < right_twos; i++)
                code += 2 * Power3[i];
            for (int i = 0; i < left_twos; i++)
                code += 2 * Power3[length - 1 - i];

            for (int i = right_twos; i < right_dist - 1; i++)
                code += 1 * Power3[i];
            for (int i = left_twos; i < left_dist - 1; i++)
                code += 1 * Power3[length - 1 - i];

            return code;
        }
    };

    for (int y = 0; y < boardSize; y++)
        for (int x = 0; x < boardSize; x++) {
            auto &idxs   = indexTable[y * boardSize + x];
            int   distx0 = std::min(x - 0, half);
            int   distx1 = std::min(boardSize - 1 - x, half);
            int   disty0 = std::min(y - 0, half);
            int   disty1 = std::min(boardSize - 1 - y, half);

            // DX[0]=1, DY[0]=0
            idxs[0] = get_border_encoding(distx0, distx1);
            // DX[1]=0, DY[1]=1
            idxs[1] = get_border_encoding(disty0, disty1);
            // DX[2]=1, DY[2]=-1
            idxs[2] = get_border_encoding(std::min(distx0, disty1), std::min(distx1, disty0));
            // DX[3]=1, DY[3]=1
            idxs[3] = get_border_encoding(std::min(distx0, disty0), std::min(distx1, disty1));

            assert(idxs[0] < ShapeNum);
            assert(idxs[1] < ShapeNum);
            assert(idxs[2] < ShapeNum);
            assert(idxs[3] < ShapeNum);
        }
}
Accumulator::Accumulator(const Weight &w)
{
    clear(w);
}

void Accumulator::clear(const Weight &w)
{
    currentVersion = 0;
    for (int i = 0; i < boardSize; ++i)
        groupIndex[i] = i / 5;
    versionChangeNumTable[0] = {cells, outerCells};
    std::iota(versionInnerIndexTable, versionInnerIndexTable + cells, 0);
    std::iota(versionOuterIndexTable, versionOuterIndexTable + outerCells, 0);
    initIndexTable();

    // Init mapConv to bias
    for (int i = 0; i < outerBoardSize * outerBoardSize; i++)
        simd::copy<FeatDWConvDim>(mapConv[i].data(), w.feature_dwconv_bias);
    // Init valueSum to zeros
    auto &valueSum = valueSumTable[0];
    simd::zero<FeatureDim>(valueSum.global.data());
    for (int i = 0; i < ValueSumType::NGroup; i++)
        for (int j = 0; j < ValueSumType::NGroup; j++)
            simd::zero<FeatureDim>(valueSum.group[i][j].data());

    typedef Batch<FeatureDim, int16_t>    FeatB;
    typedef Batch<FeatDWConvDim, int16_t> ConvB;
    typedef Batch<FeatureDim, int32_t>    VSumB;

    for (int y = 0, innerIdx = 0; y < boardSize; y++) {
        for (int x = 0; x < boardSize; x++, innerIdx++) {
            // Init mapSum from four directions
            simd::zero<FeatureDim>(mapSum[innerIdx].data());
            for (int dir = 0; dir < 4; dir++) {
                int mappingIdx  = dir / 2;
                int shapeIdx    = indexTable[innerIdx][dir];
                int codebookIdx = w.mapping_index[mappingIdx][shapeIdx];
                simd::add<FeatureDim>(mapSum[innerIdx].data(),
                                      mapSum[innerIdx].data(),
                                      w.codebook[mappingIdx][codebookIdx]);
            }

            // Init mapConv from mapSum
            for (int b = 0; b < ConvB::NumBatch; b++) {
                auto feature = I16LS::load(mapSum[innerIdx].data() + b * FeatB::RegWidth);
                feature      = I16Op::max(feature, I16Op::setzero());
                feature      = I16Op::slli<2>(feature);  // mul 4
                // Apply feature depthwise conv
                for (int dy = 0; dy <= 2; dy++) {
                    int yi = y + dy;
                    for (int dx = 0; dx <= 2; dx++) {
                        int xi       = x + dx;
                        int outerIdx = xi + yi * outerBoardSize;

                        auto *convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
                        auto  convW     = I16LS::load(convWeightBase + b * ConvB::RegWidth);
                        auto  deltaFeat = I16Op::mulhi(convW, feature);
                        auto  convPtr   = mapConv[outerIdx].data() + b * FeatB::RegWidth;
                        auto  convFeat  = I16LS::load(convPtr);
                        convFeat        = I16Op::add(convFeat, deltaFeat);
                        I16LS::store(convPtr, convFeat);
                    }
                }
            }

            // Add map feature to map value sum
            for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
                auto feature  = I16LS::load(mapSum[innerIdx].data() + b * FeatB::RegWidth);
                feature       = I16Op::max(feature, I16Op::setzero());
                auto [v0, v1] = Convert<int16_t, int32_t>::convert(feature);

                auto addToAccumulator =
                    [&, v0_ = v0, v1_ = v1](std::array<int32_t, FeatureDim> &vSum) {
                        auto vSumPtr = vSum.data() + b * 2 * VSumB::RegWidth;
                        auto vSum0   = I32LS::load(vSumPtr);
                        auto vSum1   = I32LS::load(vSumPtr + VSumB::RegWidth);
                        vSum0        = I32Op::add(vSum0, v0_);
                        vSum1        = I32Op::add(vSum1, v1_);
                        I32LS::store(vSumPtr, vSum0);
                        I32LS::store(vSumPtr + VSumB::RegWidth, vSum1);
                    };
                addToAccumulator(valueSum.global);
                addToAccumulator(valueSum.group[groupIndex[y]][groupIndex[x]]);
            }
        }
    }

    // Init valueSum by adding all dwconv value features
    for (int y = 0, outerIdx = outerBoardSize + 1; y < boardSize; y++, outerIdx += 2) {
        for (int x = 0; x < boardSize; x++, outerIdx++) {
            for (int b = 0; b < ConvB::NumBatch; b++) {
                auto feature  = I16LS::load(mapConv[outerIdx].data() + b * ConvB::RegWidth);
                feature       = I16Op::max(feature, I16Op::setzero());  // relu
                auto [v0, v1] = Convert<int16_t, int32_t>::convert(feature);

                auto addToAccumulator =
                    [&, v0_ = v0, v1_ = v1](std::array<int32_t, FeatureDim> &vSum) {
                        auto vSumPtr = vSum.data() + b * 2 * VSumB::RegWidth;
                        auto vSum0   = I32LS::load(vSumPtr);
                        auto vSum1   = I32LS::load(vSumPtr + VSumB::RegWidth);
                        vSum0        = I32Op::add(vSum0, v0_);
                        vSum1        = I32Op::add(vSum1, v1_);
                        I32LS::store(vSumPtr, vSum0);
                        I32LS::store(vSumPtr + VSumB::RegWidth, vSum1);
                    };
                addToAccumulator(valueSum.global);
                addToAccumulator(valueSum.group[groupIndex[y]][groupIndex[x]]);
            }
        }
    }
}

void Accumulator::move(const Weight &w, int pieceColor, int x, int y)
{
    assert(pieceColor == 0 || pieceColor == 1);

    // Copy version info to the next ply
    const int       innerBoardSizeSqr       = boardSize * boardSize;
    const int       outerBoardSizeSqr       = outerBoardSize * outerBoardSize;
    const int       innerVersionIdxBasePrev = currentVersion * innerBoardSizeSqr;
    const int       outerVersionIdxBasePrev = currentVersion * outerBoardSizeSqr;
    const int       innerVersionIdxBase     = innerVersionIdxBasePrev + innerBoardSizeSqr;
    const int       outerVersionIdxBase     = outerVersionIdxBasePrev + outerBoardSizeSqr;
    const ChangeNum changeNum               = versionChangeNumTable[currentVersion];
    std::copy_n(versionInnerIndexTable + innerVersionIdxBasePrev,
                innerBoardSizeSqr,
                versionInnerIndexTable + innerVersionIdxBase);
    std::copy_n(versionOuterIndexTable + outerVersionIdxBasePrev,
                outerBoardSizeSqr,
                versionOuterIndexTable + outerVersionIdxBase);

    typedef Batch<FeatureDim, int16_t>    FeatB;
    typedef Batch<FeatDWConvDim, int16_t> ConvB;
    typedef Batch<FeatureDim, int32_t>    VSumB;

    // Subtract value feature sum
    int x0            = std::max(x - 6 + 1, 1);
    int y0            = std::max(y - 6 + 1, 1);
    int x1            = std::min(x + 6 + 1, boardSize);
    int y1            = std::min(y + 6 + 1, boardSize);
    int newMapConvIdx = changeNum.outer;
    for (int yi = y0, outerIdxBase = y0 * outerBoardSize; yi <= y1;
         yi++, outerIdxBase += outerBoardSize) {
        for (int xi = x0; xi <= x1; xi++) {
            int outerIdx                                           = xi + outerIdxBase;
            versionOuterIndexTable[outerVersionIdxBase + outerIdx] = newMapConvIdx;
            for (int b = 0; b < ConvB::NumBatch; b++)
                I16LS::store(mapConv[newMapConvIdx].data() + b * ConvB::RegWidth, I16Op::setzero());
            newMapConvIdx++;
        }
    }

    struct OnePointChange
    {
        int8_t   x;
        int8_t   y;
        int16_t  mappingIdx;
        int16_t  oldMapIdx;
        int16_t  newMapIdx;
        uint16_t oldCodebookIdx;
        uint16_t newCodebookIdx;
    } changeTable[4 * 11];
    int changeCount = 0;
    int dPower3     = pieceColor + 1;

    // Update shape table and record changes
    const int boardSizeSub1 = boardSize - 1;
    int       newMapIdx     = changeNum.inner;
    for (int dir = 0; dir < 4; dir++) {
        for (int dist = -5; dist <= 5; dist++) {
            int xi = x + dist * DX[dir];
            int yi = y + dist * DY[dir];

            // branchless test: xi < 0 || xi >= boardSize || yi < 0 || yi >= boardSize
            if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
                continue;

            int             innerIdx = boardSize * yi + xi;
            OnePointChange &c        = changeTable[changeCount++];
            c.x                      = xi;
            c.y                      = yi;
            c.mappingIdx             = dir / 2;  // 0,1 -> 0; 2,3 -> 1
            c.oldMapIdx              = versionInnerIndexTable[innerVersionIdxBase + innerIdx];
            c.newMapIdx              = newMapIdx;

            uint32_t oldShape     = indexTable[c.oldMapIdx][dir];
            indexTable[newMapIdx] = indexTable[c.oldMapIdx];
            uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * Power3[dist + 5];
            assert(newShape < ShapeNum);

            c.oldCodebookIdx = w.mapping_index[c.mappingIdx][oldShape];
            c.newCodebookIdx = w.mapping_index[c.mappingIdx][newShape];

            versionInnerIndexTable[innerVersionIdxBase + innerIdx] = newMapIdx++;
        }
    }

    // Init value sum accumulator. Only per-group sums are accumulated here; the global sum is the
    // invariant total of the 9 groups and is computed from them once at the end of the move.
    I32Op::R vSumGroup[ValueSumType::NGroup][ValueSumType::NGroup][VSumB::NumBatch];
    for (int i = 0; i < ValueSumType::NGroup; i++)
        for (int j = 0; j < ValueSumType::NGroup; j++)
            for (int b = 0; b < VSumB::NumBatch; b++)
                vSumGroup[i][j][b] = I32Op::setzero();

    // Incremental update feature sum
    for (int i = 0; i < changeCount; i++) {
        const OnePointChange &c = changeTable[i];
        if (i + 1 < changeCount) {
            const auto &next = changeTable[i + 1];
            prefetchFeature(w.codebook[next.mappingIdx][next.oldCodebookIdx]);
            prefetchFeature(w.codebook[next.mappingIdx][next.newCodebookIdx]);
        }
        // Update mapSum
        I16Op::R oldFeats[FeatB::NumBatch];
        I16Op::R newFeats[FeatB::NumBatch];
        for (int b = 0; b < FeatB::NumBatch; b++) {
            auto oldMapFeat =
                I16LS::load(w.codebook[c.mappingIdx][c.oldCodebookIdx] + b * FeatB::RegWidth);
            auto newMapFeat =
                I16LS::load(w.codebook[c.mappingIdx][c.newCodebookIdx] + b * FeatB::RegWidth);
            oldFeats[b] = I16LS::load(mapSum[c.oldMapIdx].data() + b * FeatB::RegWidth);
            newFeats[b] = I16Op::sub(oldFeats[b], oldMapFeat);
            newFeats[b] = I16Op::add(newFeats[b], newMapFeat);
            I16LS::store(mapSum[c.newMapIdx].data() + b * FeatB::RegWidth, newFeats[b]);
            oldFeats[b] = I16Op::max(oldFeats[b], I16Op::setzero());
            newFeats[b] = I16Op::max(newFeats[b], I16Op::setzero());
        }

        // Update mapConv
        for (int b = 0; b < ConvB::NumBatch; b++) {
            oldFeats[b] = I16Op::slli<2>(oldFeats[b]);  // mul 4
            newFeats[b] = I16Op::slli<2>(newFeats[b]);  // mul 4
        }
        for (int dy = 0, outerIdxBase = c.y * outerBoardSize + c.x; dy <= 2;
             dy++, outerIdxBase += outerBoardSize) {
            for (int dx = 0; dx <= 2; dx++) {
                int   outerIdx       = dx + outerIdxBase;
                int   mapConvIdx     = versionOuterIndexTable[outerVersionIdxBase + outerIdx];
                auto *convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
                auto *convBase       = mapConv[mapConvIdx].data();

                for (int b = 0; b < ConvB::NumBatch; b++) {
                    auto convW      = I16LS::load(convWeightBase + b * ConvB::RegWidth);
                    auto deltaConvF = I16Op::sub(I16Op::mulhi(convW, newFeats[b]),
                                                 I16Op::mulhi(convW, oldFeats[b]));

                    auto convPtr  = convBase + b * ConvB::RegWidth;
                    auto oldConvF = I16LS::load(convPtr);
                    auto newConvF = I16Op::add(oldConvF, deltaConvF);
                    I16LS::store(convPtr, newConvF);
                }
            }
        }

        // Update valueSum
        for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
            auto deltaF             = I16Op::sub(newFeats[b], oldFeats[b]);
            auto [deltaF0, deltaF1] = Convert<int16_t, int32_t>::convert(deltaF);

            const int offset   = 2 * b;
            auto     &vGroup   = vSumGroup[groupIndex[c.y]][groupIndex[c.x]];
            vGroup[offset + 0] = I32Op::add(vGroup[offset + 0], deltaF0);
            vGroup[offset + 1] = I32Op::add(vGroup[offset + 1], deltaF1);
        }
    }

    // Add value feature sum
    newMapConvIdx = changeNum.outer;
    for (int yi = y0, outerIdxBase = y0 * outerBoardSize; yi <= y1;
         yi++, outerIdxBase += outerBoardSize) {
        int i = groupIndex[yi - 1];
        for (int xi = x0; xi <= x1; xi++) {
            int j             = groupIndex[xi - 1];
            int outerIdx      = xi + outerIdxBase;
            int oldMapConvIdx = versionOuterIndexTable[outerVersionIdxBasePrev + outerIdx];
            for (int b = 0; b < ConvB::NumBatch; b++) {
                auto oldConvF   = I16LS::load(mapConv[oldMapConvIdx].data() + b * ConvB::RegWidth);
                auto deltaConvF = I16LS::load(mapConv[newMapConvIdx].data() + b * ConvB::RegWidth);
                auto newConvF   = I16Op::add(oldConvF, deltaConvF);
                I16LS::store(mapConv[newMapConvIdx].data() + b * ConvB::RegWidth, newConvF);
                oldConvF      = I16Op::max(oldConvF, I16Op::setzero());  // relu
                newConvF      = I16Op::max(newConvF, I16Op::setzero());  // relu
                auto deltaF   = I16Op::sub(newConvF, oldConvF);
                auto [v0, v1] = Convert<int16_t, int32_t>::convert(deltaF);

                const int offset            = 2 * b;
                vSumGroup[i][j][offset + 0] = I32Op::add(vSumGroup[i][j][offset + 0], v0);
                vSumGroup[i][j][offset + 1] = I32Op::add(vSumGroup[i][j][offset + 1], v1);
            }
            newMapConvIdx++;
        }
    }

    // Move to next version
    currentVersion++;
    versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), uint16_t(newMapConvIdx)};

    // Store value sum: first the per-group sums, then set the global sum to their total. The global
    // sum is the invariant sum of the 9 groups, so deriving it here once is bit-identical to (and
    // cheaper than) propagating a separate global accumulator per changed cell above.
    auto &valueSumOld = valueSumTable[currentVersion - 1];
    auto &valueSumNew = valueSumTable[currentVersion];
    for (int i = 0; i < ValueSumType::NGroup; i++)
        for (int j = 0; j < ValueSumType::NGroup; j++)
            for (int b = 0; b < VSumB::NumBatch; b++) {
                auto vOld = I32LS::load(valueSumOld.group[i][j].data() + b * VSumB::RegWidth);
                auto vNew = I32Op::add(vOld, vSumGroup[i][j][b]);
                I32LS::store(valueSumNew.group[i][j].data() + b * VSumB::RegWidth, vNew);
            }
    for (int b = 0; b < VSumB::NumBatch; b++) {
        auto acc = I32Op::setzero();
        for (int i = 0; i < ValueSumType::NGroup; i++)
            for (int j = 0; j < ValueSumType::NGroup; j++)
                acc = I32Op::add(acc,
                                 I32LS::load(valueSumNew.group[i][j].data() + b * VSumB::RegWidth));
        I32LS::store(valueSumNew.global.data() + b * VSumB::RegWidth, acc);
    }
}


}  // namespace Momoku::NNUE
