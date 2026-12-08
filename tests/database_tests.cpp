// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "database.h"
#include "engine.h"
#include "position.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
	if (!condition)
		throw std::runtime_error(message);
}

std::filesystem::path temp_db_path(const std::string& suffix) {
	const auto dir = std::filesystem::temp_directory_path() / "momoku_db_tests";
	std::error_code ec;
	std::filesystem::create_directories(dir, ec);
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	return dir / ("test_" + std::to_string(stamp) + "_" + suffix + ".db");
}

Position make_pos(const std::vector<Square>& moves) {
	Position pos(RULE_BOARD_SIZE, false);
	for (Square sq : moves)
		pos.make_move(sq);
	return pos;
}

void test_d4_symmetry_and_move_order_canonicalization() {
	// Transposed move order must map to the exact same canonical DBKey.
	const Position p1 = make_pos({Square(7, 7), Square(8, 7), Square(6, 8), Square(7, 8)});
	const Position p2 = make_pos({Square(6, 8), Square(7, 8), Square(7, 7), Square(8, 7)});
	const Database::DBKey k1 = Database::construct_key(p1);
	const Database::DBKey k2 = Database::construct_key(p2);
	check(k1 == k2, "transposed move orders must yield identical canonical DBKey");

	// All 8 D4 symmetries of an asymmetric position must produce the exact same DBKey.
	const std::vector<std::pair<int, int>> base{{7, 7}, {8, 7}, {6, 9}, {5, 6}, {9, 10}};
	const auto xform = [](int x, int y, int t) -> Square {
		switch (t) {
		default:
		case 0:
			return Square(x, y);
		case 1:
			return Square(14 - x, y);
		case 2:
			return Square(x, 14 - y);
		case 3:
			return Square(14 - x, 14 - y);
		case 4:
			return Square(y, x);
		case 5:
			return Square(14 - y, x);
		case 6:
			return Square(y, 14 - x);
		case 7:
			return Square(14 - y, 14 - x);
		}
	};

	std::vector<Square> baseMoves;
	for (auto [x, y] : base)
		baseMoves.emplace_back(x, y);
	const Database::DBKey refKey = Database::construct_key(make_pos(baseMoves));
	for (int t = 1; t < 8; ++t) {
		std::vector<Square> symMoves;
		for (auto [x, y] : base)
			symMoves.push_back(xform(x, y, t));
		const Database::DBKey symKey = Database::construct_key(make_pos(symMoves));
		check(symKey == refKey, "D4 symmetry transform " + std::to_string(t) + " produced a different DBKey");
	}
}

void test_value_depth_and_overwrite_contracts() {
	check(Database::value_to_db(123, 4) == 123, "standard positive score must round-trip unchanged");
	check(Database::value_from_db(-456, 4) == -456, "standard negative score must round-trip unchanged");

	const Database::DBValue dbMate = Database::value_to_db(mate_in(10), 4);
	check(dbMate == Database::DB_VALUE_MATE - 6, "mate_in(10) at ply 4 must encode as DB mate-in-6");
	check(Database::value_from_db(dbMate, 4) == mate_in(10), "DB mate-in-6 at ply 4 must decode to mate_in(10)");

	const Database::DBValue dbMated = Database::value_to_db(mated_in(12), 5);
	check(dbMated == -Database::DB_VALUE_MATE + 7, "mated_in(12) at ply 5 must encode as DB mated-in-7");
	check(Database::value_from_db(dbMated, 5) == mated_in(12), "DB mated-in-7 at ply 5 must decode to mated_in(12)");

	check(Database::depth_to_db_ply(14) == 7, "14 half-ply must encode as 7 full-ply");
	check(Database::db_ply_to_depth(7) == 14, "7 full-ply must decode as 14 half-ply");

	Database::DBRecord oldRec{Database::LABEL_NONE, 10, 0, ""};
	oldRec.set_depth_bound(8, BOUND_EXACT);
	Database::DBRecord shallower{Database::LABEL_NONE, 20, 0, ""};
	shallower.set_depth_bound(7, BOUND_EXACT);
	Database::DBRecord deeper{Database::LABEL_NONE, 30, 0, ""};
	deeper.set_depth_bound(10, BOUND_EXACT);
	Database::DBRecord winRec{Database::LABEL_WIN, -29990, 0, ""};
	winRec.set_depth_bound(5, BOUND_EXACT);
	Database::DBRecord fasterWin{Database::LABEL_WIN, -29995, 0, ""};
	fasterWin.set_depth_bound(4, BOUND_EXACT);

	check(!Database::check_overwrite(oldRec, shallower, Database::OverwriteRule::BetterValueDepthBound),
		  "shallower non-determined record must not overwrite deeper exact record");
	check(Database::check_overwrite(oldRec, deeper, Database::OverwriteRule::BetterValueDepthBound),
		  "deeper exact record must overwrite shallower record");
	check(Database::check_overwrite(oldRec, winRec, Database::OverwriteRule::BetterValueDepthBound),
		  "determined WIN label must overwrite LABEL_NONE");
	check(Database::check_overwrite(winRec, fasterWin, Database::OverwriteRule::BetterValueDepthBound),
		  "shorter mate WIN must overwrite longer mate WIN");
	check(!Database::check_overwrite(fasterWin, winRec, Database::OverwriteRule::BetterValueDepthBound),
		  "longer mate WIN must not overwrite shorter mate WIN");
}

void test_yxdb_roundtrip_raw_and_lz4_and_backups() {
	for (bool compress : {false, true}) {
		const auto path = temp_db_path(compress ? "lz4" : "raw");
		std::error_code ec;
		std::filesystem::remove(path, ec);

		Database::YXDBStorage writer;
		std::string err;
		check(writer.open(path, compress, 2, false, err), "open new DB failed: " + err);

		const Position pA = make_pos({Square(7, 7), Square(8, 8), Square(6, 7)});
		Database::DBRecord recA{Database::LABEL_NONE, 42, 0, "opening comment"};
		recA.set_depth_bound(11, BOUND_EXACT);
		writer.set(Database::construct_key(pA), recA);

		const Position pB = make_pos({Square(7, 7), Square(8, 8), Square(6, 7), Square(7, 6)});
		Database::DBRecord recB{Database::LABEL_WIN, -29992, 0, ""};
		recB.set_depth_bound(6, BOUND_UPPER);
		writer.set(Database::construct_key(pB), recB);

		// Non-parity sideToMove key (pass-move slot serialization test).
		Database::DBKey passKey;
		passKey.rule = Database::Rule::FREESTYLE;
		passKey.boardWidth = 15;
		passKey.boardHeight = 15;
		passKey.sideToMove = P1; // Normally P2 to move after 1 black stone
		passKey.numBlackStones = 1;
		passKey.numWhiteStones = 0;
		passKey.stones = {{3, 4}};
		Database::to_smallest_key(passKey);
		Database::DBRecord recPass{Database::LABEL_DRAW, 0, 0, "pass-encoded"};
		recPass.set_depth_bound(4, BOUND_EXACT);
		writer.set(passKey, recPass);

		// Null placeholder record.
		const Position pNull = make_pos({Square(7, 7)});
		Database::DBRecord recNull{Database::LABEL_NULL, 0, 0, ""};
		writer.set(Database::construct_key(pNull), recNull);

		check(writer.flush(err), "first flush failed: " + err);
		check(std::filesystem::exists(path), "flushed DB file must exist");

		// Trigger second flush to verify rolling _bak1 backup creation.
		recA.value = 55;
		writer.set(Database::construct_key(pA), recA);
		check(writer.flush(err), "second flush failed: " + err);
		auto bak1 = path;
		bak1.replace_filename(path.stem().string() + "_bak1" + path.extension().string());
		check(std::filesystem::exists(bak1), "rolling _bak1 backup must be created on second flush");

		// Reload with a fresh storage instance (auto-detecting LZ4 vs raw).
		Database::YXDBStorage reader;
		check(reader.open(path, !compress, 0, false, err), "reload failed: " + err);
		check(reader.size() == 4, "reloaded DB must have exactly 4 records");

		Database::DBRecord out;
		// Query via rotated/mirrored D4 equivalent of pA!
		const Position pASym = make_pos({Square(7, 7), Square(6, 6), Square(8, 7)});
		check(reader.get(Database::construct_key(pASym), out), "failed to query D4-symmetric pA");
		check(out.label == Database::LABEL_NONE && out.value == 55 && out.depth() == 11 && out.bound() == BOUND_EXACT &&
				  out.text == "opening comment",
			  "pA record fields mismatch after round-trip");

		out = {};
		check(reader.get(Database::construct_key(pB), out), "failed to query pB");
		check(Database::label_equals(out.label, Database::LABEL_WIN) && out.value == -29992 && out.depth() == 6 &&
				  out.bound() == BOUND_UPPER,
			  "pB record fields mismatch after round-trip");

		out = {};
		check(reader.get(passKey, out), "failed to query pass-encoded key");
		check(Database::label_equals(out.label, Database::LABEL_DRAW) && out.text == "pass-encoded",
			  "pass-encoded key record mismatch");

		out = {};
		check(reader.get(Database::construct_key(pNull), out), "failed to query null placeholder");
		check(out.is_null(), "null placeholder must round-trip as LABEL_NULL");

		std::filesystem::remove(path, ec);
		std::filesystem::remove(bak1, ec);
	}

	// Corrupted / truncated file must fail cleanly instead of crashing.
	const auto badPath = temp_db_path("corrupt");
	{
		std::ofstream f(badPath, std::ios::binary | std::ios::trunc);
		const char junk[6] = {0x04, 0x22, 0x4D, 0x18, 0x7F, 0x7F}; // LZ4 magic + garbage
		f.write(junk, sizeof(junk));
	}
	Database::YXDBStorage badReader;
	std::string err;
	check(!badReader.open(badPath, true, 0, false, err) && !err.empty(),
		  "corrupted LZ4 database must fail with an error message");
	std::error_code ec;
	std::filesystem::remove(badPath, ec);
}

void test_engine_search_integration_and_autorecord() {
	const auto path = temp_db_path("engine");
	std::error_code ec;
	std::filesystem::remove(path, ec);

	Engine engine(16ULL * 1024ULL * 1024ULL);
	std::vector<RootMove> lastResult;
	engine.set_on_update_no_moves([](const InfoShort&) {});
	engine.set_on_update_full([](const InfoFull&) {});
	engine.set_on_iter([](const InfoIteration&) {});
	engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

	std::string err;
	check(engine.load_database(path, err), "load_database failed: " + err);

	// 1. LABEL_FORCEMOVE must return immediately at root without searching.
	const std::vector<Square> baseSeq{Square(7, 7), Square(8, 8)};
	const Square forcedSq(2, 2); // Unusual corner move that normal search would never pick
	Database::DBRecord forceRec{Database::LABEL_FORCEMOVE, 123, 0, "forced corner"};
	forceRec.set_depth_bound(5, BOUND_EXACT);
	std::vector<Square> forcedChild = baseSeq;
	forcedChild.push_back(forcedSq);
	check(engine.db_put(RULE_BOARD_SIZE, forcedChild, forceRec, err), "db_put forced failed: " + err);

	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == forcedSq,
		  "LABEL_FORCEMOVE child must be selected immediately at root");

	// Remove forced move, verify LABEL_BLOCKMOVE prevents selecting the otherwise natural reply.
	bool existed = false;
	check(engine.db_del(RULE_BOARD_SIZE, forcedChild, existed, err) && existed, "db_del forced failed");

	// First see what normal search picks at depth 4 from baseSeq.
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() != Square::NONE, "normal search returned no move");
	const Square naturalMove = lastResult.front().pv.front();

	// Now block `naturalMove` in DB and verify search avoids it.
	std::vector<Square> blockedChild = baseSeq;
	blockedChild.push_back(naturalMove);
	Database::DBRecord blockRec{Database::LABEL_BLOCKMOVE, 0, 0, ""};
	check(engine.db_put(RULE_BOARD_SIZE, blockedChild, blockRec, err), "db_put block failed: " + err);

	engine.search_clear();
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() != naturalMove,
		  "LABEL_BLOCKMOVE child must be excluded from root selection");
	check(engine.db_del(RULE_BOARD_SIZE, blockedChild, existed, err) && existed, "db_del block failed");

	// 2. Enable auto-recording (DatabaseReadonly = 0) and verify root search writes to DB and flushes.
	check(engine.set_options("DatabaseReadonly", 0), "set DatabaseReadonly=0 failed");
	check(engine.set_options("DatabaseWriteMinDepth", 4), "set DatabaseWriteMinDepth=4 failed");
	check(engine.set_options("DatabaseWritePly", 2), "set DatabaseWritePly=2 failed");
	engine.search_clear();
	engine.set_options("depth_limit", 6);
	engine.go(RULE_BOARD_SIZE, baseSeq);
	engine.wait_for_search_finished();

	Database::DBRecord recorded;
	check(engine.db_query(RULE_BOARD_SIZE, baseSeq, recorded), "auto-record must write searched root position to DB");
	check(recorded.depth() >= 2, "auto-recorded root must store positive full-ply depth");
	check(engine.save_database(err), "save_database failed: " + err);
	check(std::filesystem::exists(path), "saved DB file must exist on disk");

	check(engine.close_database(err), "close_database failed: " + err);
	check(!engine.has_database(), "database must be detached after close_database");
	std::filesystem::remove(path, ec);
}

void run_test(const char* name, const std::function<void()>& fn) {
	std::cout << "[ RUN      ] " << name << '\n';
	fn();
	std::cout << "[       OK ] " << name << '\n';
}

} // namespace

int main() {
	try {
		run_test("d4_symmetry_and_move_order_canonicalization", test_d4_symmetry_and_move_order_canonicalization);
		run_test("value_depth_and_overwrite_contracts", test_value_depth_and_overwrite_contracts);
		run_test("yxdb_roundtrip_raw_and_lz4_and_backups", test_yxdb_roundtrip_raw_and_lz4_and_backups);
		run_test("engine_search_integration_and_autorecord", test_engine_search_integration_and_autorecord);
	} catch (const std::exception& e) {
		std::cerr << "[  FAILED  ] " << e.what() << '\n';
		return 1;
	}
	std::cout << "[  PASSED  ] database verification\n";
	return 0;
}
