#include "move.h"
#include "position.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern uint64_t Zobrist[SIDE_NUM][BOARD_LENGTH * BOARD_LENGTH];

namespace {

static_assert(RULE_BOARD_SIZE * RULE_BOARD_SIZE <= std::numeric_limits<uint8_t>::max(),
              "The 15x15 rule must fit StateInfo::cntT.");

struct PositionSnapshot {
    int gameSize = 0;
    int moveCount = 0;
    Piece sideToMove = Empty;
    std::array<uint64_t, BOARD_LENGTH> codeLR{};
    std::array<uint64_t, BOARD_LENGTH> codeUD{};
    std::array<uint64_t, 2 * BOARD_LENGTH - 1> codeMain{};
    std::array<uint64_t, 2 * BOARD_LENGTH - 1> codeVice{};
    std::array<Piece, BOARD_SIZE> content{};
    std::array<uint8_t, BOARD_SIZE> candidates{};
    std::array<Unit, BOARD_SIZE> units{};
    StateInfo state{};
};

class TestFailure : public std::runtime_error {
public:
    explicit TestFailure(const std::string& message) : std::runtime_error(message) {}
};

void check(bool condition, const std::string& message) {
    if (!condition)
        throw TestFailure(message);
}

int raw_index(Square square) {
    return static_cast<int>(square);
}

std::string square_name(Square square) {
    return "(" + std::to_string(square.x()) + "," + std::to_string(square.y()) + ")";
}

uint64_t piece_code(Piece piece) {
    switch (piece) {
    case P1: return C_P1;
    case P2: return C_P2;
    case Empty: return C_Empty;
    case Invalid: return C_Invalid;
    }
    throw TestFailure("unknown piece code");
}

bool same_unit(const Unit& lhs, const Unit& rhs) {
    for (int direction = 0; direction < 4; ++direction) {
        if (lhs.line[direction].lineP1 != rhs.line[direction].lineP1
            || lhs.line[direction].lineP2 != rhs.line[direction].lineP2)
            return false;
    }
    for (int side = P1; side < SIDE_NUM; ++side) {
        if (lhs.cp[side].type != rhs.cp[side].type || lhs.cp[side].value != rhs.cp[side].value)
            return false;
    }
    return true;
}

bool same_state(const StateInfo& lhs, const StateInfo& rhs) {
    for (int type = 0; type < FTYPE_NUM; ++type)
        for (int side = P1; side < SIDE_NUM; ++side)
            if (lhs.cntT[type][side] != rhs.cntT[type][side])
                return false;

    return lhs.valueP1 == rhs.valueP1
        && lhs.T5Square == rhs.T5Square
        && lhs.move == rhs.move
        && lhs.key == rhs.key
        && lhs.range.x1 == rhs.range.x1
        && lhs.range.y1 == rhs.range.y1
        && lhs.range.x2 == rhs.range.x2
        && lhs.range.y2 == rhs.range.y2;
}

}  // namespace

class PositionTestAccess {
public:
    static PositionSnapshot snapshot(const Position& position) {
        PositionSnapshot result;
        result.gameSize = position._gameSize;
        result.moveCount = position._cntMove;
        result.sideToMove = position._side_to_move;

        std::copy(std::begin(position.codeLR), std::end(position.codeLR), result.codeLR.begin());
        std::copy(std::begin(position.codeUD), std::end(position.codeUD), result.codeUD.begin());
        std::copy(std::begin(position.codeMain), std::end(position.codeMain), result.codeMain.begin());
        std::copy(std::begin(position.codeVice), std::end(position.codeVice), result.codeVice.begin());
        std::copy(std::begin(position.content), std::end(position.content), result.content.begin());
        std::copy(std::begin(position._cand), std::end(position._cand), result.candidates.begin());
        std::copy(std::begin(position.units), std::end(position.units), result.units.begin());
        result.state = position._st[position._cntMove];
        return result;
    }

    static void set_t5_square(Position& position, Square square) {
        position._st[position._cntMove].T5Square = square;
    }
};

namespace {

class ReferenceBoard {
public:
    explicit ReferenceBoard(int boardSize = RULE_BOARD_SIZE) : size_(boardSize), cells_(boardSize * boardSize, Empty) {}

    int size() const { return size_; }
    int move_count() const { return static_cast<int>(history_.size()); }
    Piece side_to_move() const { return sideToMove_; }
    const std::vector<Square>& history() const { return history_; }

    Piece at(int x, int y) const {
        if (x < 0 || y < 0 || x >= size_ || y >= size_)
            return Invalid;
        return cells_[index(x, y)];
    }

    void play(Square square) {
        check(square.x() >= 0 && square.y() >= 0 && square.x() < size_ && square.y() < size_,
              "reference move outside board " + square_name(square));
        check(at(square.x(), square.y()) == Empty, "reference move on occupied square " + square_name(square));
        cells_[index(square.x(), square.y())] = sideToMove_;
        history_.push_back(square);
        sideToMove_ = ~sideToMove_;
    }

    void undo() {
        check(!history_.empty(), "reference undo on empty history");
        sideToMove_ = ~sideToMove_;
        const Square square = history_.back();
        cells_[index(square.x(), square.y())] = Empty;
        history_.pop_back();
    }

    std::vector<Square> empty_squares() const {
        std::vector<Square> result;
        result.reserve(size_ * size_ - static_cast<int>(history_.size()));
        for (int x = 0; x < size_; ++x)
            for (int y = 0; y < size_; ++y)
                if (at(x, y) == Empty)
                    result.emplace_back(x, y);
        return result;
    }

private:
    int index(int x, int y) const { return x * size_ + y; }

    int size_;
    std::vector<Piece> cells_;
    std::vector<Square> history_;
    Piece sideToMove_ = P1;
};

struct ReferenceDerived {
    std::array<uint64_t, BOARD_LENGTH> codeLR{};
    std::array<uint64_t, BOARD_LENGTH> codeUD{};
    std::array<uint64_t, 2 * BOARD_LENGTH - 1> codeMain{};
    std::array<uint64_t, 2 * BOARD_LENGTH - 1> codeVice{};
    std::array<Piece, BOARD_SIZE> content{};
    std::array<uint16_t, BOARD_SIZE> candidates{};
    std::array<std::array<int, SIDE_NUM>, FTYPE_NUM> typeCount{};
    int64_t valueP1 = 0;
    Key key = 5211314;
    Range range{};
};

Piece internal_at(const ReferenceBoard& board, int absoluteX, int absoluteY) {
    return board.at(absoluteX - BOARD_BOUNDARY, absoluteY - BOARD_BOUNDARY);
}

int internal_index(int x, int y) {
    return ((x + BOARD_BOUNDARY) << 5) | (y + BOARD_BOUNDARY);
}

Eval::Line reference_line(const ReferenceBoard& board, int x, int y, int dx, int dy) {
    uint64_t code = 0;
    for (int offset = -4; offset <= 4; ++offset) {
        if (offset == 0)
            continue;

        // decodeLine() receives a nine-cell window with the candidate square
        // still occupying bits 8..9. It removes that center slot internally.
        const int packedIndex = offset + 4;
        code |= piece_code(board.at(x + offset * dx, y + offset * dy)) << (2 * packedIndex);
    }
    return Eval::decodeLine(code);
}

ReferenceDerived derive(const ReferenceBoard& board) {
    ReferenceDerived result;

    for (int absoluteX = 0; absoluteX < BOARD_LENGTH; ++absoluteX) {
        for (int absoluteY = 0; absoluteY < BOARD_LENGTH; ++absoluteY) {
            const Piece piece = internal_at(board, absoluteX, absoluteY);
            const uint64_t code = piece_code(piece);
            const int raw = (absoluteX << 5) | absoluteY;
            result.content[raw] = piece;
            result.codeLR[absoluteX] |= code << (2 * absoluteY);
            result.codeUD[absoluteY] |= code << (2 * absoluteX);
            result.codeMain[absoluteX - absoluteY + BOARD_LENGTH - 1] |= code << (2 * absoluteY);
            result.codeVice[absoluteX + absoluteY] |= code << (2 * absoluteY);
        }
    }

    constexpr std::array<std::array<int, 2>, 4> directions{{{{0, 1}}, {{1, 0}}, {{1, 1}}, {{-1, 1}}}};
    for (int x = 0; x < board.size(); ++x) {
        for (int y = 0; y < board.size(); ++y) {
            const Piece piece = board.at(x, y);
            if (piece == Empty)
                continue;

            for (const auto& direction : directions) {
                for (int offset = -4; offset <= 4; ++offset) {
                    if (offset == 0)
                        continue;
                    const int targetX = x + offset * direction[0];
                    const int targetY = y + offset * direction[1];
                    if (board.at(targetX, targetY) == Empty)
                        ++result.candidates[internal_index(targetX, targetY)];
                }
            }
        }
    }

    for (size_t ply = 0; ply < board.history().size(); ++ply) {
        Square mutableMove = board.history()[ply];
        const Square& move = mutableMove;
        const Piece side = ply % 2 == 0 ? P1 : P2;
        result.key ^= Zobrist[side][raw_index(mutableMove)];

        result.range.x1 = std::max(0, std::min(result.range.x1, move.x() - CAND_RANGE));
        result.range.y1 = std::max(0, std::min(result.range.y1, move.y() - CAND_RANGE));
        result.range.x2 = std::min(board.size() - 1, std::max(result.range.x2, move.x() + CAND_RANGE));
        result.range.y2 = std::min(board.size() - 1, std::max(result.range.y2, move.y() + CAND_RANGE));
    }

    for (int x = 0; x < board.size(); ++x) {
        for (int y = 0; y < board.size(); ++y) {
            if (board.at(x, y) != Empty)
                continue;

            const Eval::Line lines[4] = {
                reference_line(board, x, y, 0, 1),
                reference_line(board, x, y, 1, 0),
                reference_line(board, x, y, 1, 1),
                reference_line(board, x, y, -1, 1),
            };

            const Eval::CombPattern p1 = Eval::decodeComb(lines[0].lineP1, lines[1].lineP1,
                                                           lines[2].lineP1, lines[3].lineP1);
            const Eval::CombPattern p2 = Eval::decodeComb(lines[0].lineP2, lines[1].lineP2,
                                                           lines[2].lineP2, lines[3].lineP2);
            result.valueP1 += static_cast<int>(p1.value) - static_cast<int>(p2.value);
            ++result.typeCount[p1.type][P1];
            ++result.typeCount[p2.type][P2];
        }
    }

    return result;
}

void check_snapshot_equal(const PositionSnapshot& actual,
                          const PositionSnapshot& expected,
                          std::string_view context) {
    const std::string prefix(context);
    check(actual.gameSize == expected.gameSize, prefix + ": game size changed after undo");
    check(actual.moveCount == expected.moveCount, prefix + ": move count changed after undo");
    check(actual.sideToMove == expected.sideToMove, prefix + ": side to move changed after undo");
    check(actual.codeLR == expected.codeLR, prefix + ": horizontal code changed after undo");
    check(actual.codeUD == expected.codeUD, prefix + ": vertical code changed after undo");
    check(actual.codeMain == expected.codeMain, prefix + ": main diagonal code changed after undo");
    check(actual.codeVice == expected.codeVice, prefix + ": anti diagonal code changed after undo");
    check(actual.content == expected.content, prefix + ": board content changed after undo");
    check(actual.candidates == expected.candidates, prefix + ": candidate cache changed after undo");
    check(same_state(actual.state, expected.state), prefix + ": StateInfo changed after undo");
    for (int raw = 0; raw < BOARD_SIZE; ++raw)
        check(same_unit(actual.units[raw], expected.units[raw]), prefix + ": Unit changed after undo at raw " + std::to_string(raw));
}

void validate_position(const Position& position, const ReferenceBoard& board, std::string_view context) {
    const PositionSnapshot snapshot = PositionTestAccess::snapshot(position);
    const ReferenceDerived expected = derive(board);
    const std::string prefix(context);

    check(position.gameSize() == RULE_BOARD_SIZE, prefix + ": wrong rule board size");
    check(position.cntMove() == board.move_count(), prefix + ": wrong move count");
    check(position.side_to_move() == board.side_to_move(), prefix + ": wrong side to move");
    check(snapshot.content == expected.content, prefix + ": content differs from reference board");
    check(snapshot.codeLR == expected.codeLR, prefix + ": horizontal packed code differs from reference");
    check(snapshot.codeUD == expected.codeUD, prefix + ": vertical packed code differs from reference");
    check(snapshot.codeMain == expected.codeMain, prefix + ": main diagonal packed code differs from reference");
    check(snapshot.codeVice == expected.codeVice, prefix + ": anti diagonal packed code differs from reference");
    check(position.key() == expected.key, prefix + ": Zobrist key differs from replay reference");
    check(snapshot.state.range.x1 == expected.range.x1 && snapshot.state.range.y1 == expected.range.y1
          && snapshot.state.range.x2 == expected.range.x2 && snapshot.state.range.y2 == expected.range.y2,
          prefix + ": candidate range differs from reference");
    check(snapshot.state.valueP1 == expected.valueP1, prefix + ": incremental evaluation differs from full scan");
    check(expected.valueP1 >= std::numeric_limits<int32_t>::min()
              && expected.valueP1 <= std::numeric_limits<int32_t>::max(),
          prefix + ": reference evaluation exceeds StateInfo::valueP1 range");

    for (int type = 0; type < FTYPE_NUM; ++type) {
        for (int side = P1; side < SIDE_NUM; ++side) {
            check(snapshot.state.cntT[type][side] == expected.typeCount[type][side],
                  prefix + ": threat count differs for type " + std::to_string(type)
                      + ", side " + std::to_string(side));
        }
    }

    for (int x = 0; x < board.size(); ++x) {
        for (int y = 0; y < board.size(); ++y) {
            const Square square(x, y);
            const int raw = raw_index(square);
            if (board.at(x, y) != Empty)
                continue;

            const Eval::Line lines[4] = {
                reference_line(board, x, y, 0, 1),
                reference_line(board, x, y, 1, 0),
                reference_line(board, x, y, 1, 1),
                reference_line(board, x, y, -1, 1),
            };
            const Eval::CombPattern expectedP1 = Eval::decodeComb(lines[0].lineP1, lines[1].lineP1,
                                                                    lines[2].lineP1, lines[3].lineP1);
            const Eval::CombPattern expectedP2 = Eval::decodeComb(lines[0].lineP2, lines[1].lineP2,
                                                                    lines[2].lineP2, lines[3].lineP2);

            check(snapshot.units[raw].line[0].lineP1 == lines[0].lineP1
                  && snapshot.units[raw].line[0].lineP2 == lines[0].lineP2
                  && snapshot.units[raw].line[1].lineP1 == lines[1].lineP1
                  && snapshot.units[raw].line[1].lineP2 == lines[1].lineP2
                  && snapshot.units[raw].line[2].lineP1 == lines[2].lineP1
                  && snapshot.units[raw].line[2].lineP2 == lines[2].lineP2
                  && snapshot.units[raw].line[3].lineP1 == lines[3].lineP1
                  && snapshot.units[raw].line[3].lineP2 == lines[3].lineP2,
                  prefix + ": per-square line cache differs at " + square_name(square));
            check(position.type(P1, square) == expectedP1.type && position.value(P1, square) == expectedP1.value,
                  prefix + ": P1 evaluation differs at " + square_name(square));
            check(position.type(P2, square) == expectedP2.type && position.value(P2, square) == expectedP2.value,
                  prefix + ": P2 evaluation differs at " + square_name(square));
            check(snapshot.candidates[raw] == expected.candidates[raw],
                  prefix + ": candidate count differs at " + square_name(square));
        }
    }

    const Piece opponent = ~position.side_to_move();
    // T5Square is a witness cache only for the normal forced-defense path.
    // If we already have T5, checkMate() returns an immediate win first; if
    // the opponent has multiple T5s, it returns a forced loss. Neither path
    // consumes this cache.
    const Piece us = position.side_to_move();
    if (snapshot.state.cntT[T5][us] == 0 && snapshot.state.cntT[T5][opponent] == 1) {
        const Square cached = snapshot.state.T5Square;
        check(!position.notin(cached) && position[cached] == Empty && position.type(opponent, cached) == T5,
              prefix + ": T5 cache is not a valid opponent winning point");
    }
}

uint64_t swap_colors(uint64_t code) {
    uint64_t result = 0;
    for (int index = 0; index < 8; ++index) {
        uint64_t cell = (code >> (2 * index)) & 0x3;
        if (cell == C_P1)
            cell = C_P2;
        else if (cell == C_P2)
            cell = C_P1;
        result |= cell << (2 * index);
    }
    return result;
}

void test_eval_lookup_color_symmetry() {
    check(Eval::decodeLine(0).lineP1 == 0 && Eval::decodeLine(0).lineP2 == 0,
          "empty line must have no material id");

    for (uint64_t code = 0; code < Eval::NUMCODE; ++code) {
        const Eval::Line normal = Eval::decodeLine(code);
        const Eval::Line swapped = Eval::decodeLine(swap_colors(code));
        check(normal.lineP1 == swapped.lineP2 && normal.lineP2 == swapped.lineP1,
              "evaluation lookup violates color symmetry at code " + std::to_string(code));
    }
}

void validate_candidate_contract(const Position& position, std::string_view context);

void run_round_trip(uint32_t seed, int moveCount) {
    Position position(RULE_BOARD_SIZE);
    ReferenceBoard board;
    std::mt19937 rng(seed);
    std::vector<PositionSnapshot> snapshots;
    snapshots.push_back(PositionTestAccess::snapshot(position));
    validate_position(position, board, "initial seed " + std::to_string(seed));

    validate_candidate_contract(position, "initial candidate contract, seed " + std::to_string(seed));

    for (int ply = 0; ply < moveCount; ++ply) {
        std::vector<Square> legal = board.empty_squares();
        check(!legal.empty(), "test requested more moves than fit on the board");
        const Square move = legal[std::uniform_int_distribution<size_t>(0, legal.size() - 1)(rng)];
        position.make_move(move);
        board.play(move);
        validate_position(position, board, "after ply " + std::to_string(ply + 1) + ", seed " + std::to_string(seed));
        validate_candidate_contract(position, "candidate contract after ply " + std::to_string(ply + 1)
                                                        + ", seed " + std::to_string(seed));
        snapshots.push_back(PositionTestAccess::snapshot(position));
    }

    for (int ply = moveCount; ply > 0; --ply) {
        position.undo();
        board.undo();
        check_snapshot_equal(PositionTestAccess::snapshot(position), snapshots[ply - 1],
                             "after undo to ply " + std::to_string(ply - 1) + ", seed " + std::to_string(seed));
        validate_position(position, board, "validated undo to ply " + std::to_string(ply - 1) + ", seed " + std::to_string(seed));
        validate_candidate_contract(position, "candidate contract after undo to ply " + std::to_string(ply - 1)
                                                         + ", seed " + std::to_string(seed));
    }
}

std::set<int> move_set(const std::vector<Square>& moves) {
    std::set<int> result;
    for (Square move : moves)
        result.insert(raw_index(move));
    return result;
}

std::vector<Square> expected_candidate_moves(const Position& position) {
    const StateInfo& state = position.st();
    const Piece us = position.side_to_move();
    const Piece opponent = ~us;
    std::vector<Square> expected;

    if (position.cntMove() == 0) {
        expected.emplace_back(RULE_BOARD_SIZE / 2, RULE_BOARD_SIZE / 2);
        return expected;
    }

    auto collect = [&](auto predicate) {
        for (int x = state.range.x1; x <= state.range.x2; ++x) {
            for (int y = state.range.y1; y <= state.range.y2; ++y) {
                const Square square(x, y);
                if (position[square] == Empty && predicate(square))
                    expected.push_back(square);
            }
        }
    };

    if (state.cntT[T5][us]) {
        collect([&](Square square) { return position.type(us, square) == T5; });
    }
    else if (state.cntT[T5][opponent]) {
        const Square cached = state.T5Square;
        if (!position.notin(cached) && position[cached] == Empty && position.type(opponent, cached) == T5)
            expected.push_back(cached);
        else
            collect([&](Square square) { return position.type(opponent, square) == T5; });
    }
    else if (state.cntT[TH4][us]) {
        collect([&](Square square) { return position.type(us, square) == TH4; });
    }
    else if (state.cntT[TH4][opponent]) {
        collect([&](Square square) {
            return position.type(us, square) >= T4 || position.type(opponent, square) >= T4;
        });
    }
    else {
        collect([&](Square square) { return position.cand(square); });
    }

    return expected;
}

void validate_candidate_contract(const Position& position, std::string_view context) {
    const std::string prefix(context);
    const std::vector<Square> expected = expected_candidate_moves(position);
    const std::vector<Square> rootMoves = genRootMove(position);

    MovePicker picker(P_main, position, nullptr, nullptr, Square::NONE);
    std::vector<Square> pickerMoves;
    for (Square move = picker.nextMove(); move != Square::NONE; move = picker.nextMove())
        pickerMoves.push_back(move);

    for (const Square move : rootMoves) {
        check(!position.notin(move) && position[move] == Empty,
              prefix + ": root generator returned invalid move " + square_name(move));
    }
    for (const Square move : pickerMoves) {
        check(!position.notin(move) && position[move] == Empty,
              prefix + ": MovePicker returned invalid move " + square_name(move));
    }

    const std::set<int> expectedSet = move_set(expected);
    const std::set<int> rootSet = move_set(rootMoves);
    const std::set<int> pickerSet = move_set(pickerMoves);
    check(rootSet.size() == rootMoves.size(), prefix + ": root generator returned duplicate moves");
    check(pickerSet.size() == pickerMoves.size(), prefix + ": MovePicker returned duplicate moves");
    check(rootSet == expectedSet, prefix + ": root candidate set violates its tactical contract");
    check(pickerSet == expectedSet, prefix + ": MovePicker candidate set violates its tactical contract");
}

void test_single_t5_cache_contract_and_fallback() {
    Position position(RULE_BOARD_SIZE);
    ReferenceBoard board;
    const std::array<Square, 7> sequence{
        Square(0, 7), Square(14, 0), Square(1, 7), Square(14, 1),
        Square(2, 7), Square(14, 2), Square(3, 7),
    };

    for (Square move : sequence) {
        position.make_move(move);
        board.play(move);
    }
    validate_position(position, board, "single-T5 cache fixture before stale cache injection");
    check(position.side_to_move() == P2, "single-T5 fixture must leave P2 to move");
    check(position.st().cntT[T5][P2] == 0, "single-T5 fixture must not give the defender its own T5");
    check(position.st().cntT[T5][P1] == 1, "single-T5 fixture must create exactly one opponent T5 point");
    check(position.st().T5Square == Square(4, 7), "single-T5 cache must identify the edge winning point");

    MovePicker ttPicker(P_main, position, nullptr, nullptr, Square(4, 7));
    check(ttPicker.nextMove() == Square(4, 7), "TT move must be returned before generated moves");
    check(ttPicker.nextMove() == Square::NONE,
          "single-T5 cache equal to TT move must not be generated twice");

    const Square deliberatelyStale(0, 7);
    check(position[deliberatelyStale] == P1, "single-T5 stale-cache fixture square must be occupied");
    PositionTestAccess::set_t5_square(position, deliberatelyStale);

    const std::vector<Square> expected = genRootMove(position);
    check(move_set(expected) == move_set({ Square(4, 7) }),
          "root generator did not recover the single T5 defense from a stale cache");

    MovePicker picker(P_main, position, nullptr, nullptr, Square::NONE);
    std::vector<Square> actual;
    for (Square move = picker.nextMove(); move != Square::NONE; move = picker.nextMove()) {
        check(!position.notin(move) && position[move] == Empty,
              "MovePicker returned non-empty single-T5 fallback move " + square_name(move));
        actual.push_back(move);
    }
    check(move_set(actual) == move_set(expected),
          "MovePicker single-T5 fallback differs from root generator when cache is stale");
}

void test_multiple_t5_cache_fallback() {
    Position position(RULE_BOARD_SIZE);
    ReferenceBoard board;
    const std::array<Square, 7> sequence{
        Square(3, 7), Square(0, 0), Square(4, 7), Square(0, 1),
        Square(5, 7), Square(0, 2), Square(6, 7),
    };

    for (Square move : sequence) {
        position.make_move(move);
        board.play(move);
    }
    validate_position(position, board, "multiple-T5 fallback fixture before stale cache injection");
    check(position.side_to_move() == P2, "multiple-T5 fixture must leave P2 to move");
    check(position.st().cntT[T5][P1] == 2, "multiple-T5 fixture must create two opponent T5 points");

    const Square deliberatelyStale(3, 7);
    check(position[deliberatelyStale] == P1, "stale-cache fixture square must be occupied");
    PositionTestAccess::set_t5_square(position, deliberatelyStale);

    const std::vector<Square> expected = genRootMove(position);
    check(!expected.empty(), "root generator found no defense for opponent T5");

    MovePicker picker(P_main, position, nullptr, nullptr, Square::NONE);
    std::vector<Square> actual;
    for (Square move = picker.nextMove(); move != Square::NONE; move = picker.nextMove()) {
        check(!position.notin(move) && position[move] == Empty,
              "MovePicker returned non-empty fallback move " + square_name(move));
        actual.push_back(move);
    }

    check(move_set(actual) == move_set(expected),
          "MovePicker fallback set differs from root generator when T5 cache is stale");
}

void run_test(std::string_view name, void (*test)()) {
    std::cout << "[ RUN      ] " << name << '\n';
    test();
    std::cout << "[       OK ] " << name << '\n';
}

}  // namespace

int main() {
    try {
        run_test("eval_lookup_color_symmetry", test_eval_lookup_color_symmetry);
        run_test("position_round_trip_seed_0", [] { run_round_trip(0x00000000U, 225); });
        run_test("position_round_trip_seed_1", [] { run_round_trip(0xC0FFEEU, 225); });
        run_test("position_round_trip_seed_2", [] { run_round_trip(0xA11CEU, 160); });
        run_test("position_round_trip_seed_3", [] { run_round_trip(0x5EEDU, 96); });
        run_test("single_t5_cache_contract_and_fallback", test_single_t5_cache_contract_and_fallback);
        run_test("multiple_t5_cache_fallback", test_multiple_t5_cache_fallback);
    }
    catch (const std::exception& error) {
        std::cerr << "[  FAILED  ] " << error.what() << '\n';
        return 1;
    }

    std::cout << "[  PASSED  ] position core verification\n";
    return 0;
}
