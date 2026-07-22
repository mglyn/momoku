#include "engine.h"
#include "move.h"
#include "tt.h"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

constexpr std::size_t TEST_HASH_BYTES = 16ULL * 1024ULL * 1024ULL;

void check(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

std::string square_name(Square square) {
    return std::to_string(square.x()) + ',' + std::to_string(square.y());
}

std::set<int> move_set(const std::vector<Square>& moves) {
    std::set<int> result;
    for (Square move : moves)
        result.insert(move._sq);
    return result;
}

void play(Position& position, const std::vector<Square>& moves) {
    for (Square move : moves)
        position.make_move(move);
}

void test_position_key_transposition() {
    // The two sequences reach the same coloured board and side-to-move through
    // different independent move orders. This is the minimum Zobrist/TT
    // transposition contract, not merely a make/undo round trip.
    const std::vector<Square> first{
        Square(7, 7), Square(8, 8), Square(7, 8), Square(8, 7),
    };
    const std::vector<Square> second{
        Square(7, 8), Square(8, 7), Square(7, 7), Square(8, 8),
    };

    Position left(RULE_BOARD_SIZE);
    Position right(RULE_BOARD_SIZE);
    play(left, first);
    play(right, second);

    check(left.side_to_move() == right.side_to_move(), "transposed positions disagree on side to move");
    check(left.key() == right.key(), "Zobrist key depends on move order");
    check(left.st().valueP1 == right.st().valueP1, "incremental evaluation depends on move order");
    for (int type = 0; type < FTYPE_NUM; ++type)
        for (int side = P1; side < SIDE_NUM; ++side)
            check(left.st().cntT[type][side] == right.st().cntT[type][side],
                  "threat count depends on move order");

    check(move_set(genRootMove(left)) == move_set(genRootMove(right)),
          "root candidate set depends on move order");
}

void test_transposition_table_probe_and_cluster() {
    TranspositionTable table;
    table.resize(TEST_HASH_BYTES);
    table.clear();

    constexpr Key key = 0xA1B2C3D4E5F6BEEFULL;
    auto [initialHit, initialData, initialWriter] = table.probe(key);
    check(!initialHit, "empty TT unexpectedly reports a hit");
    check(initialData.move == Square::NONE && initialData.value == VALUE_NONE,
          "empty TT returned non-empty data");

    initialWriter.write(key, 137, true, BOUND_EXACT, 9, Square(7, 7), -21, table.generation());
    auto [writtenHit, writtenData, unusedWriter] = table.probe(key);
    check(writtenHit, "TT misses immediately after write");
    check(writtenData.move == Square(7, 7), "TT move differs after write");
    check(writtenData.value == 137 && writtenData.eval == -21 && writtenData.depth == 9,
          "TT score fields differ after write");
    check(writtenData.bound == BOUND_EXACT && writtenData.is_pv,
          "TT bound/PV fields differ after write");

    // Find three keys with different low 16 bits in one cluster. They must all
    // coexist, because a cluster has exactly three entries.
    const TTEntry* const bucket = table.first_entry(key);
    std::vector<Key> keys{ key };
    std::set<uint16_t> lowKeys{ uint16_t(key) };
    PRNG rng(0xC0FFEE1234ULL);
    for (int attempts = 0; keys.size() < 3 && attempts < 2'000'000; ++attempts) {
        const Key candidate = rng.rand<Key>();
        if (uint16_t(candidate) == 0 || lowKeys.contains(uint16_t(candidate)))
            continue;
        if (table.first_entry(candidate) == bucket) {
            keys.push_back(candidate);
            lowKeys.insert(uint16_t(candidate));
        }
    }
    check(keys.size() == 3, "failed to construct a three-entry TT cluster fixture");

    for (std::size_t index = 1; index < keys.size(); ++index) {
        auto [hit, data, writer] = table.probe(keys[index]);
        check(!hit, "fresh key in TT cluster unexpectedly hits");
        writer.write(keys[index], Value(200 + index), false, BOUND_LOWER, 5 + int(index),
                     Square(int(index), int(index + 1)), Value(-30 - int(index)), table.generation());
    }
    for (std::size_t index = 0; index < keys.size(); ++index) {
        auto [hit, data, writer] = table.probe(keys[index]);
        check(hit, "TT cluster lost a freshly written entry");
    }

    table.new_search();
    auto [agedHit, agedData, agedWriter] = table.probe(key);
    check(agedHit && agedData.move == Square(7, 7), "TT generation advance erased a live entry");

    table.clear();
    auto [clearedHit, clearedData, clearedWriter] = table.probe(key);
    check(!clearedHit, "TT clear did not remove entry");
}

struct SearchResult {
    bool gotBestmove = false;
    bool noMoves = false;
    Square bestMove = Square::NONE;
    Value score = VALUE_NONE;
    uint64_t nodes = 0;
    std::vector<Square> pv;
};

class SearchHarness {
    std::mutex mutex;
    SearchResult result;
    Engine engine;

    void reset_result() {
        std::lock_guard lock(mutex);
        result = {};
    }

public:
    SearchHarness() : engine(TEST_HASH_BYTES) {
        engine.set_on_update_no_moves([this](const InfoShort& info) {
            std::lock_guard lock(mutex);
            result.noMoves = true;
            result.score = info.score;
        });
        engine.set_on_update_full([this](const InfoFull& info) {
            if (info.multiPV != 1)
                return;
            std::lock_guard lock(mutex);
            result.score = info.score;
        });
        engine.set_on_iter([](const InfoIteration&) {});
        engine.set_on_bestmove([this](const std::vector<RootMove>& rootMoves) {
            std::lock_guard lock(mutex);
            result.gotBestmove = true;
            if (!rootMoves.empty() && !rootMoves.front().pv.empty()) {
                result.bestMove = rootMoves.front().pv.front();
                result.score = rootMoves.front().uciScore;
                result.pv = rootMoves.front().pv;
            }
        });

        check(engine.set_options("Threads", 1), "failed to set single-thread search");
        check(engine.set_options("timeout_turn", 0), "failed to disable time limit for search tests");
    }

    void clear() { engine.search_clear(); }

    SearchResult run(const std::vector<Square>& moves, std::size_t nodeLimit, bool clearBeforeSearch) {
        if (clearBeforeSearch)
            clear();
        reset_result();
        check(engine.set_options("nodes_limit", nodeLimit), "failed to set test node limit");
        engine.go(RULE_BOARD_SIZE, moves);
        engine.wait_for_search_finished();

        std::lock_guard lock(mutex);
        SearchResult snapshot = result;
        snapshot.nodes = engine.nodes_searched();
        return snapshot;
    }
};

void check_legal_bestmove(const std::vector<Square>& moves, const SearchResult& result, std::string_view context) {
    check(result.gotBestmove, std::string(context) + ": engine did not report bestmove");
    check(!result.noMoves, std::string(context) + ": engine unexpectedly reported no moves");
    Position position(RULE_BOARD_SIZE);
    play(position, moves);
    check(!position.notin(result.bestMove) && position[result.bestMove] == Empty,
          std::string(context) + ": illegal bestmove " + square_name(result.bestMove));
    check(result.nodes > 0, std::string(context) + ": search did not visit a node");
    check(!result.pv.empty() && result.pv.front() == result.bestMove,
          std::string(context) + ": bestmove and PV head differ");

    Position pvPosition(RULE_BOARD_SIZE);
    play(pvPosition, moves);
    for (std::size_t index = 0; index < result.pv.size(); ++index) {
        const Square move = result.pv[index];
        check(move != Square::NONE && !pvPosition.notin(move) && pvPosition[move] == Empty,
              std::string(context) + ": PV contains an illegal move at ply " + std::to_string(index));
        pvPosition.make_move(move);
    }
}

void test_t5_priority_matrix(SearchHarness& harness) {
    const std::vector<Square> ownWin{
        Square(0, 7), Square(14, 0), Square(1, 7), Square(14, 2),
        Square(2, 7), Square(12, 0), Square(3, 7), Square(12, 2),
    };
    const SearchResult ownWinResult = harness.run(ownWin, 256, true);
    check_legal_bestmove(ownWin, ownWinResult, "own T5");
    check(ownWinResult.bestMove == Square(4, 7), "own T5 was not played immediately");

    const std::vector<Square> singleDefense{
        Square(0, 7), Square(14, 0), Square(1, 7), Square(14, 1),
        Square(2, 7), Square(14, 2), Square(3, 7),
    };
    const SearchResult singleDefenseResult = harness.run(singleDefense, 256, true);
    check_legal_bestmove(singleDefense, singleDefenseResult, "single opponent T5");
    check(singleDefenseResult.bestMove == Square(4, 7), "single opponent T5 was not blocked");

    const std::vector<Square> doubleThreat{
        Square(3, 7), Square(0, 0), Square(4, 7), Square(0, 1),
        Square(5, 7), Square(0, 2), Square(6, 7),
    };
    const SearchResult doubleThreatResult = harness.run(doubleThreat, 256, true);
    check_legal_bestmove(doubleThreat, doubleThreatResult, "double opponent T5");
    check(doubleThreatResult.bestMove == Square(2, 7) || doubleThreatResult.bestMove == Square(7, 7),
          "double opponent T5 returned a non-defense move");

    const std::vector<Square> ownWinOverDoubleThreat{
        Square(3, 7), Square(0, 0), Square(4, 7), Square(1, 0),
        Square(5, 7), Square(2, 0), Square(6, 7), Square(3, 0),
        Square(10, 10),
    };
    const SearchResult priorityResult = harness.run(ownWinOverDoubleThreat, 256, true);
    check_legal_bestmove(ownWinOverDoubleThreat, priorityResult, "own T5 over double opponent T5");
    check(priorityResult.bestMove == Square(4, 0),
          "own T5 did not take precedence over double opponent T5");
}

void test_warm_tt_search_repeat(SearchHarness& harness) {
    const std::vector<Square> quietMidgame{
        Square(7, 7), Square(8, 8), Square(6, 7), Square(8, 7),
        Square(7, 6), Square(9, 8), Square(6, 6), Square(9, 7),
        Square(7, 8), Square(8, 6),
    };

    harness.clear();
    const SearchResult cold = harness.run(quietMidgame, 2'048, false);
    const SearchResult warm = harness.run(quietMidgame, 2'048, false);
    check_legal_bestmove(quietMidgame, cold, "cold TT search");
    check_legal_bestmove(quietMidgame, warm, "warm TT search");
    check(cold.bestMove == warm.bestMove,
          "cold and warm single-thread searches selected different best moves");
}

void run_test(std::string_view name, const std::function<void()>& test) {
    std::cout << "[ RUN      ] " << name << '\n';
    test();
    std::cout << "[       OK ] " << name << '\n';
}

}  // namespace

int main() {
    try {
        run_test("position_key_transposition", test_position_key_transposition);
        run_test("transposition_table_probe_and_cluster", test_transposition_table_probe_and_cluster);

        SearchHarness harness;
        run_test("search_t5_priority_matrix", [&] { test_t5_priority_matrix(harness); });
        run_test("search_warm_tt_repeat", [&] { test_warm_tt_search_repeat(harness); });
    }
    catch (const std::exception& error) {
        std::cerr << "[  FAILED  ] " << error.what() << '\n';
        return 1;
    }

    std::cout << "[  PASSED  ] search and TT verification\n";
    return 0;
}
