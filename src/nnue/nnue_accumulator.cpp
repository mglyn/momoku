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

#include <bit>
#include <cstring>
#include <numeric>

namespace Momoku::NNUE {
namespace {
inline void prefetchFeature(const int16_t *row)
{
    for (size_t offset = 0; offset < FeatureDim * sizeof(*row); offset += 64)
        _mm_prefetch(reinterpret_cast<const char *>(row) + offset, _MM_HINT_T0);
}

constexpr int BoardDim       = 15;
constexpr int OuterBoardDim  = BoardDim + 2;
constexpr int ValueGroupGrid = ValueSumType::NGroup;
constexpr int ValueGroupSpan = BoardDim / ValueGroupGrid;
constexpr int NumValueGroups = ValueGroupGrid * ValueGroupGrid;
constexpr int GroupCells     = ValueGroupSpan * ValueGroupSpan;
constexpr int RayRadius      = 5;
constexpr int ConvBoxRadius  = RayRadius + 1;
constexpr int ConvBoxSpan    = 2 * ConvBoxRadius + 1;
static_assert(BoardDim % ValueGroupGrid == 0);
static_assert(GroupCells <= 32);

// Cells in the 13x13 local delta box that can be reached by the 3x3 depthwise
// convolution of any cell along the 4 star rays of radius 5 around the move.
constexpr auto TouchedConvMask = []() {
    std::array<uint16_t, ConvBoxSpan> mask{};
    for (int ly = 0; ly < ConvBoxSpan; ++ly) {
        const int ry = ly - ConvBoxRadius;
        uint16_t  m  = 0;
        for (int lx = 0; lx < ConvBoxSpan; ++lx) {
            const int rx = lx - ConvBoxRadius;
            const int ax = rx < 0 ? -rx : rx;
            const int ay = ry < 0 ? -ry : ry;
            const int ad = (rx - ry) < 0 ? (ry - rx) : (rx - ry);
            const int as = (rx + ry) < 0 ? -(rx + ry) : (rx + ry);
            if (ax <= 1 || ay <= 1 || ad <= 2 || as <= 2)
                m |= uint16_t(1u << lx);
        }
        mask[ly] = m;
    }
    return mask;
}();

// Precomputed 25-bit reachability masks per 5x5 value-sum group for every 15x15 move square.
// Packing all 5 rows of a group into one uint32_t lets the commit loop visit each group in a
// single tight bit-scan instead of nesting short row loops.
constexpr auto TouchedGroupMasks = []() {
    std::array<std::array<uint32_t, NumValueGroups>, BoardDim * BoardDim> tbl{};
    for (int y = 0; y < BoardDim; ++y) {
        for (int x = 0; x < BoardDim; ++x) {
            const int bx0 = x - RayRadius;
            const int by0 = y - RayRadius;
            for (int gi = 0; gi < ValueGroupGrid; ++gi) {
                for (int gj = 0; gj < ValueGroupGrid; ++gj) {
                    uint32_t mask = 0;
                    for (int dy = 0; dy < ValueGroupSpan; ++dy) {
                        const int yi = gi * ValueGroupSpan + 1 + dy;
                        const int ly = yi - by0;
                        if (ly < 0 || ly >= ConvBoxSpan)
                            continue;
                        for (int dx = 0; dx < ValueGroupSpan; ++dx) {
                            const int xi = gj * ValueGroupSpan + 1 + dx;
                            const int lx = xi - bx0;
                            if (lx < 0 || lx >= ConvBoxSpan)
                                continue;
                            if (TouchedConvMask[ly] & (1u << lx))
                                mask |= (1u << (dy * ValueGroupSpan + dx));
                        }
                    }
                    tbl[y * BoardDim + x][gi * ValueGroupGrid + gj] = mask;
                }
            }
        }
    }
    return tbl;
}();

constexpr auto GroupBitToOuterOff = []() {
    std::array<uint8_t, GroupCells> off{};
    for (int dy = 0; dy < ValueGroupSpan; ++dy)
        for (int dx = 0; dx < ValueGroupSpan; ++dx)
            off[dy * ValueGroupSpan + dx] = static_cast<uint8_t>(dy * OuterBoardDim + dx);
    return off;
}();

constexpr auto GroupBaseOuter = []() {
    std::array<int, NumValueGroups> base{};
    for (int gi = 0; gi < ValueGroupGrid; ++gi)
        for (int gj = 0; gj < ValueGroupGrid; ++gj)
            base[gi * ValueGroupGrid + gj] =
                (gi * ValueGroupSpan + 1) * OuterBoardDim + (gj * ValueGroupSpan + 1);
    return base;
}();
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
    for (int i = 0; i < boardSize; ++i)
        groupIndex[i] = i / 5;
    versionChangeNumTable[0] = {cells, outerCells};
    std::iota(versionInnerIndexTable, versionInnerIndexTable + cells, 0);
    std::iota(versionOuterIndexTable, versionOuterIndexTable + outerCells, 0);
    initIndexTable();
    std::memset(deltaConv, 0, sizeof(deltaConv));

    // Init mapConv to bias
    for (int i = 0; i < outerBoardSize * outerBoardSize; i++)
        simd::copy<FeatDWConvDim>(mapConv[i].data(), w.feature_dwconv_bias);
    // Init valueSum to zeros
    auto &valueSum = valueSumTable[0];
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

    // Persistent deltaConv[outerCells] stays zero on all interior cells [1..boardSize]^2 between
    // moves because commit visits every reachable interior cell and clears it on read; outer
    // border padding (row/col 0 and boardSize+1) is write-only and never read.
    static_assert(boardSize == BoardDim && outerBoardSize == OuterBoardDim
                  && ValueSumType::NGroup == ValueGroupGrid);

    struct OnePointChange
    {
        int8_t   x;
        int8_t   y;
        int16_t  mappingIdx;
        int16_t  oldMapIdx;
        int16_t  newMapIdx;
        uint16_t oldCodebookIdx;
        uint16_t newCodebookIdx;
    } changeTable[4 * 10];
    int changeCount = 0;
    const int dPower3 = pieceColor + 1;

    // Update shape table and record changes. Handle the center cell (x, y) once
    // across all 4 directions, and skip unchanged codebook entries on the rays.
    const int boardSizeSub1 = boardSize - 1;
    int       newMapIdx     = changeNum.inner;

    const int centerInnerIdx = boardSize * y + x;
    const int centerOldIdx   = versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx];
    const int centerNewIdx   = newMapIdx++;
    uint16_t  centerOldCb[4];
    uint16_t  centerNewCb[4];
    indexTable[centerNewIdx] = indexTable[centerOldIdx];
    for (int dir = 0; dir < 4; dir++) {
        const uint32_t oldShape = indexTable[centerOldIdx][dir];
        const uint32_t newShape = oldShape + dPower3 * Power3[5];
        assert(newShape < ShapeNum);
        indexTable[centerNewIdx][dir] = newShape;
        const int mappingIdx          = dir / 2;
        centerOldCb[dir]              = w.mapping_index[mappingIdx][oldShape];
        centerNewCb[dir]              = w.mapping_index[mappingIdx][newShape];
    }
    versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx] = centerNewIdx;

    struct RayShape
    {
        uint32_t oldShape;
        uint32_t newShape;
    } rayShapes[4 * 10];

    // Interleave the four ray directions by distance so consecutive updates
    // reduce overlapping 3x3 deltaConv patches and valueSum groups, breaking
    // back-to-back store-to-load forwarding chains along each ray.
    for (int dist = -5; dist <= 5; dist++) {
        if (dist == 0)
            continue;
        for (int dir = 0; dir < 4; dir++) {
            const int mappingIdx = dir / 2;  // 0,1 -> 0; 2,3 -> 1

            const int xi = x + dist * DX[dir];
            const int yi = y + dist * DY[dir];

            // branchless test: xi < 0 || xi >= boardSize || yi < 0 || yi >= boardSize
            if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
                continue;

            const int      innerIdx = boardSize * yi + xi;
            const int      oldIdx   = versionInnerIndexTable[innerVersionIdxBase + innerIdx];
            const uint32_t oldShape = indexTable[oldIdx][dir];
            indexTable[newMapIdx]   = indexTable[oldIdx];
            const uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * Power3[dist + 5];
            assert(newShape < ShapeNum);

            _mm_prefetch(reinterpret_cast<const char *>(&w.mapping_index[mappingIdx][oldShape]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(&w.mapping_index[mappingIdx][newShape]), _MM_HINT_T0);

            versionInnerIndexTable[innerVersionIdxBase + innerIdx] = newMapIdx;
            rayShapes[changeCount]                                 = {oldShape, newShape};
            OnePointChange &c                                      = changeTable[changeCount++];
            c.x                                                    = xi;
            c.y                                                    = yi;
            c.mappingIdx                                           = mappingIdx;
            c.oldMapIdx                                            = oldIdx;
            c.newMapIdx                                            = newMapIdx++;
        }
    }
    for (int i = 0; i < changeCount; i++) {
        OnePointChange &c = changeTable[i];
        c.oldCodebookIdx  = w.mapping_index[c.mappingIdx][rayShapes[i].oldShape];
        c.newCodebookIdx  = w.mapping_index[c.mappingIdx][rayShapes[i].newShape];
    }

    // Copy previous ply's 9 group value sums into the next version so ray and conv updates can
    // accumulate directly without maintaining a 2.3 KB stack mirror or a final merge pass.
    auto &valueSumOld = valueSumTable[currentVersion];
    auto &valueSumNew = valueSumTable[currentVersion + 1];
    for (int gi = 0; gi < ValueSumType::NGroup; gi++)
        for (int gj = 0; gj < ValueSumType::NGroup; gj++)
            for (int b = 0; b < VSumB::NumBatch; b++) {
                const int off = b * VSumB::RegWidth;
                I32LS::store(valueSumNew.group[gi][gj].data() + off,
                             I32LS::load(valueSumOld.group[gi][gj].data() + off));
            }

    // On 512-bit SIMD (ConvB::NumBatch == 1), all 9 depthwise conv weights fit in registers.
    [[maybe_unused]] I16Op::R convWReg[9];
    if constexpr (ConvB::NumBatch == 1) {
        for (int k = 0; k < 9; ++k)
            convWReg[k] = I16LS::load(w.feature_dwconv_weight[k]);
    }

    auto accumulateConvAndValue = [&](int cx, int cy, I16Op::R oldFeats[FeatB::NumBatch],
                                      I16Op::R newFeats[FeatB::NumBatch]) {
        for (int b = 0; b < ConvB::NumBatch; b++) {
            oldFeats[b] = I16Op::slli<2>(oldFeats[b]);  // mul 4
            newFeats[b] = I16Op::slli<2>(newFeats[b]);  // mul 4
        }
        const int outerBase = cy * outerBoardSize + cx;
        for (int dy = 0, rowOff = outerBase; dy <= 2; dy++, rowOff += outerBoardSize) {
            for (int dx = 0; dx <= 2; dx++) {
                const int wIdx    = 8 - dy * 3 - dx;
                auto     *convPtr = deltaConv[rowOff + dx].data();
                if constexpr (ConvB::NumBatch == 1) {
                    auto deltaConvF = I16Op::sub(I16Op::mulhi(convWReg[wIdx], newFeats[0]),
                                                 I16Op::mulhi(convWReg[wIdx], oldFeats[0]));
                    auto oldConvF   = I16LS::load(convPtr);
                    I16LS::store(convPtr, I16Op::add(oldConvF, deltaConvF));
                } else {
                    auto *convWeightBase = w.feature_dwconv_weight[wIdx];
                    for (int b = 0; b < ConvB::NumBatch; b++) {
                        auto convW      = I16LS::load(convWeightBase + b * ConvB::RegWidth);
                        auto deltaConvF = I16Op::sub(I16Op::mulhi(convW, newFeats[b]),
                                                     I16Op::mulhi(convW, oldFeats[b]));
                        auto ptr        = convPtr + b * ConvB::RegWidth;
                        auto oldConvF   = I16LS::load(ptr);
                        I16LS::store(ptr, I16Op::add(oldConvF, deltaConvF));
                    }
                }
            }
        }

        // Update upper (non-dwconv) channels of valueSumNew directly
        auto *vGroup = valueSumNew.group[groupIndex[cy]][groupIndex[cx]].data();
        for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
            auto deltaF             = I16Op::sub(newFeats[b], oldFeats[b]);
            auto [deltaF0, deltaF1] = Convert<int16_t, int32_t>::convert(deltaF);
            const int off0          = (2 * b + 0) * VSumB::RegWidth;
            const int off1          = (2 * b + 1) * VSumB::RegWidth;
            I32LS::store(vGroup + off0, I32Op::add(I32LS::load(vGroup + off0), deltaF0));
            I32LS::store(vGroup + off1, I32Op::add(I32LS::load(vGroup + off1), deltaF1));
        }
    };

    // Update merged center cell (x, y) once for all 4 directions
    {
        I16Op::R oldFeats[FeatB::NumBatch];
        I16Op::R newFeats[FeatB::NumBatch];
        for (int b = 0; b < FeatB::NumBatch; b++) {
            const int off = b * FeatB::RegWidth;
            oldFeats[b]   = I16LS::load(mapSum[centerOldIdx].data() + off);
            auto cur      = oldFeats[b];
            for (int dir = 0; dir < 4; dir++) {
                if (centerOldCb[dir] != centerNewCb[dir]) {
                    const int m = dir / 2;
                    auto oldM   = I16LS::load(w.codebook[m][centerOldCb[dir]] + off);
                    auto newM   = I16LS::load(w.codebook[m][centerNewCb[dir]] + off);
                    cur         = I16Op::add(I16Op::sub(cur, oldM), newM);
                }
            }
            I16LS::store(mapSum[centerNewIdx].data() + off, cur);
            oldFeats[b] = I16Op::max(oldFeats[b], I16Op::setzero());
            newFeats[b] = I16Op::max(cur, I16Op::setzero());
        }
        accumulateConvAndValue(x, y, oldFeats, newFeats);
    }

    // Prefetch first few codebook and mapSum entries before entering the ray loop
    constexpr int PrefetchAhead = 6;
    for (int p = 0; p < std::min(changeCount, PrefetchAhead); ++p) {
        const auto &c = changeTable[p];
        prefetchFeature(w.codebook[c.mappingIdx][c.oldCodebookIdx]);
        prefetchFeature(w.codebook[c.mappingIdx][c.newCodebookIdx]);
        prefetchFeature(mapSum[c.oldMapIdx].data());
    }

    // Incremental update feature sum along the 4 rays
    for (int i = 0; i < changeCount; i++) {
        const OnePointChange &c = changeTable[i];
        if (i + PrefetchAhead < changeCount) {
            const auto &next = changeTable[i + PrefetchAhead];
            prefetchFeature(w.codebook[next.mappingIdx][next.oldCodebookIdx]);
            prefetchFeature(w.codebook[next.mappingIdx][next.newCodebookIdx]);
            prefetchFeature(mapSum[next.oldMapIdx].data());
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
        accumulateConvAndValue(c.x, c.y, oldFeats, newFeats);
    }

    // Commit touched mapConv cells grouped by 5x5 value-sum block using precomputed 25-bit masks
    // and 2-way unrolling so each group's lower-32 int32 accumulators stay in registers without
    // short nested row-loop exits.
    int             newMapConvIdx = changeNum.outer;
    const auto     &gMasks        = TouchedGroupMasks[centerInnerIdx];
    const uint16_t *prevOuterTbl  = versionOuterIndexTable + outerVersionIdxBasePrev;
    uint16_t       *curOuterTbl   = versionOuterIndexTable + outerVersionIdxBase;
    const auto      zero16        = I16Op::setzero();

    for (int g = 0; g < ValueSumType::NGroup * ValueSumType::NGroup; ++g) {
        uint32_t mask = gMasks[g];
        if (!mask)
            continue;

        auto    *vGroup = valueSumNew.group[g / ValueSumType::NGroup][g % ValueSumType::NGroup].data();
        I32Op::R acc[ConvB::NumBatch * 2];
        for (int b = 0; b < ConvB::NumBatch; b++) {
            acc[2 * b + 0] = I32LS::load(vGroup + (2 * b + 0) * VSumB::RegWidth);
            acc[2 * b + 1] = I32LS::load(vGroup + (2 * b + 1) * VSumB::RegWidth);
        }

        const int baseOuter    = GroupBaseOuter[g];
        auto      commitSingle = [&](int bit) {
            const int outerIdx      = baseOuter + GroupBitToOuterOff[bit];
            const int oldMapConvIdx = prevOuterTbl[outerIdx];
            curOuterTbl[outerIdx]   = static_cast<uint16_t>(newMapConvIdx);
            for (int b = 0; b < ConvB::NumBatch; b++) {
                const int off        = b * ConvB::RegWidth;
                auto      oldConvF   = I16LS::load(mapConv[oldMapConvIdx].data() + off);
                auto      deltaConvF = I16LS::load(deltaConv[outerIdx].data() + off);
                I16LS::store(deltaConv[outerIdx].data() + off, zero16);
                auto newConvF  = I16Op::add(oldConvF, deltaConvF);
                I16LS::store(mapConv[newMapConvIdx].data() + off, newConvF);
                auto deltaF    = I16Op::sub(I16Op::max(newConvF, zero16), I16Op::max(oldConvF, zero16));
                auto [v0, v1]  = Convert<int16_t, int32_t>::convert(deltaF);
                acc[2 * b + 0] = I32Op::add(acc[2 * b + 0], v0);
                acc[2 * b + 1] = I32Op::add(acc[2 * b + 1], v1);
            }
            newMapConvIdx++;
        };

        // Limit 2-way unrolling to 256/512-bit paths where acc[] fits comfortably in vector
        // registers; SSE4.1 (NumBatch == 4, 8 acc XMMs) avoids commit-loop spills with 1-way.
        if constexpr (ConvB::NumBatch <= 2) {
            while (mask & (mask - 1)) {
                const int b0 = std::countr_zero(mask);
                mask &= mask - 1;
                const int b1 = std::countr_zero(mask);
                mask &= mask - 1;
                const int o0    = baseOuter + GroupBitToOuterOff[b0];
                const int o1    = baseOuter + GroupBitToOuterOff[b1];
                const int old0  = prevOuterTbl[o0];
                const int old1  = prevOuterTbl[o1];
                curOuterTbl[o0] = static_cast<uint16_t>(newMapConvIdx);
                curOuterTbl[o1] = static_cast<uint16_t>(newMapConvIdx + 1);
                for (int b = 0; b < ConvB::NumBatch; b++) {
                    const int off   = b * ConvB::RegWidth;
                    auto      oldF0 = I16LS::load(mapConv[old0].data() + off);
                    auto      oldF1 = I16LS::load(mapConv[old1].data() + off);
                    auto      delF0 = I16LS::load(deltaConv[o0].data() + off);
                    auto      delF1 = I16LS::load(deltaConv[o1].data() + off);
                    I16LS::store(deltaConv[o0].data() + off, zero16);
                    I16LS::store(deltaConv[o1].data() + off, zero16);
                    auto newF0 = I16Op::add(oldF0, delF0);
                    auto newF1 = I16Op::add(oldF1, delF1);
                    I16LS::store(mapConv[newMapConvIdx].data() + off, newF0);
                    I16LS::store(mapConv[newMapConvIdx + 1].data() + off, newF1);
                    auto df0        = I16Op::sub(I16Op::max(newF0, zero16), I16Op::max(oldF0, zero16));
                    auto df1        = I16Op::sub(I16Op::max(newF1, zero16), I16Op::max(oldF1, zero16));
                    auto [v00, v01] = Convert<int16_t, int32_t>::convert(df0);
                    auto [v10, v11] = Convert<int16_t, int32_t>::convert(df1);
                    acc[2 * b + 0]  = I32Op::add(acc[2 * b + 0], I32Op::add(v00, v10));
                    acc[2 * b + 1]  = I32Op::add(acc[2 * b + 1], I32Op::add(v01, v11));
                }
                newMapConvIdx += 2;
            }
            if (mask)
                commitSingle(std::countr_zero(mask));
        } else {
            while (mask) {
                commitSingle(std::countr_zero(mask));
                mask &= mask - 1;
            }
        }

        for (int b = 0; b < ConvB::NumBatch; b++) {
            I32LS::store(vGroup + (2 * b + 0) * VSumB::RegWidth, acc[2 * b + 0]);
            I32LS::store(vGroup + (2 * b + 1) * VSumB::RegWidth, acc[2 * b + 1]);
        }
    }

    // Move to next version
    currentVersion++;
    versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), uint16_t(newMapConvIdx)};
}


}  // namespace Momoku::NNUE
