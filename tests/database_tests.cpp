// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#include "database.h"
#include "engine.h"
#include "move.h"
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

Position make_pos(const std::vector<Square>& moves, Rule rule = Rule::Freestyle) {
	Position pos(RULE_BOARD_SIZE, false, rule);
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

	// 3. Verify max_stones() tracking, versioned DBClient cache invalidation, and DatabaseBookMinDepth instant book.
	const std::vector<Square> bookRoot{Square(7, 7), Square(8, 8)};
	const Square bookSq(3, 3);
	std::vector<Square> bookChild = bookRoot;
	bookChild.push_back(bookSq);

	Database::DBRecord rootRec{Database::LABEL_NONE, 100, 0, ""};
	rootRec.set_depth_bound(20, BOUND_EXACT);
	Database::DBRecord childRec{Database::LABEL_NONE, -100, 0, ""};
	childRec.set_depth_bound(20, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, bookRoot, rootRec, err), "db_put bookRoot failed: " + err);
	check(engine.db_put(RULE_BOARD_SIZE, bookChild, childRec, err), "db_put bookChild failed: " + err);
	check(engine.get_database()->max_stones() >= 3, "max_stones() must reflect deepest stored position");

	check(engine.set_options("DatabaseReadonly", 1), "set DatabaseReadonly=1 failed");
	check(engine.set_options("DatabaseBookMinDepth", 16), "set DatabaseBookMinDepth=16 failed");
	engine.search_clear();
	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, bookRoot);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == bookSq,
		  "DatabaseBookMinDepth must return verified deep exact book child immediately");
	check(engine.set_options("DatabaseBookMinDepth", 0), "restore DatabaseBookMinDepth=0 failed");

	// Versioned cache invalidation: delete bookChild and confirm DBClient immediately observes miss.
	check(engine.db_del(RULE_BOARD_SIZE, bookChild, existed, err) && existed, "db_del bookChild failed");
	Database::DBClient client(const_cast<Database::YXDBStorage*>(engine.get_database()));
	Database::DBRecord probed;
	check(client.query(make_pos(bookRoot), probed), "DBClient must hit bookRoot");
	check(!client.query(make_pos(bookChild), probed), "DBClient must observe deleted bookChild as miss");

	// 4. Verify Engine::db_query_children preserves record text, and immediate T5 wins override LABEL_FORCEMOVE.
	Database::DBRecord textChild{Database::LABEL_NONE, 12, 0, "kept comment"};
	textChild.set_depth_bound(5, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, bookChild, textChild, err), "db_put textChild failed");
	const auto queriedChildren = engine.db_query_children(RULE_BOARD_SIZE, bookRoot);
	bool sawText = false;
	for (const auto& [sq, rec] : queriedChildren) {
		if (sq == bookSq && rec.text == "kept comment")
			sawText = true;
	}
	check(sawText, "Engine::db_query_children must preserve record text");

	// Black has 4-in-a-row at (7,7)-(10,7), so (11,7) or (6,7) is an immediate five; a stale LABEL_FORCEMOVE
	// at (0,0) must NOT override the immediate five.
	const std::vector<Square> fourSeq{Square(7, 7), Square(7, 8), Square(8, 7),	 Square(8, 8),
									  Square(9, 7), Square(9, 8), Square(10, 7), Square(10, 8)};
	std::vector<Square> badForce = fourSeq;
	badForce.emplace_back(0, 0);
	Database::DBRecord staleForce{Database::LABEL_FORCEMOVE, 500, 0, ""};
	staleForce.set_depth_bound(20, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, badForce, staleForce, err), "db_put staleForce failed");
	engine.search_clear();
	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, fourSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() &&
			  (lastResult.front().pv.front() == Square(11, 7) || lastResult.front().pv.front() == Square(6, 7)),
		  "immediate 5-in-a-row win must override stale LABEL_FORCEMOVE");

	// 5. Verify DBKey::operator< distinguishes pass-move keys with equal stones vector & total count but different
	// numBlackStones.
	Database::DBKey k2b0w;
	k2b0w.sideToMove = P1;
	k2b0w.numBlackStones = 2;
	k2b0w.numWhiteStones = 0;
	k2b0w.stones = {{5, 5}, {6, 6}};
	Database::DBKey k1b1w = k2b0w;
	k1b1w.numBlackStones = 1;
	k1b1w.numWhiteStones = 1;
	check((k1b1w < k2b0w) && !(k2b0w < k1b1w), "DBKey::operator< must distinguish differing numBlackStones");

	// 6. Verify distant DB child (outside local candidate box around corner (0,0)) is expanded into root candidates
	// even when Swap1=false and DatabaseBookMinDepth=0.
	const std::vector<Square> cornerSeq{Square(0, 0)};
	const std::vector<Square> cornerWinChild{Square(0, 0), Square(7, 7)};
	Database::DBRecord cornerWinRec{Database::LABEL_WIN, -29980, 0, ""};
	cornerWinRec.set_depth_bound(12, BOUND_EXACT);
	check(engine.db_put(RULE_BOARD_SIZE, cornerWinChild, cornerWinRec, err), "db_put cornerWinChild failed");
	engine.search_clear();
	engine.set_options("DatabaseBookMinDepth", 0);
	engine.set_options("depth_limit", 4);
	engine.go(RULE_BOARD_SIZE, cornerSeq);
	engine.wait_for_search_finished();
	check(!lastResult.empty() && lastResult.front().pv.front() == Square(7, 7),
		  "distant DB child (7,7) against corner (0,0) must be expanded into root search");

	check(engine.close_database(err), "close_database failed: " + err);
	check(!engine.has_database(), "database must be detached after close_database");
	std::filesystem::remove(path, ec);
}

void test_pr45_review_regressions() {
	std::error_code ec;
	const auto dir = std::filesystem::temp_directory_path() / "momoku_db_pr45_tests";
	std::filesystem::remove_all(dir, ec);
	std::filesystem::create_directories(dir, ec);

	// 1. [P1 #1] Multi-dot filename backup must not overwrite sibling `team.db`.
	{
		const auto teamDb = dir / "team.db";
		const auto multiDotDb = dir / "team.openings.db";
		const auto expectedBak1 = dir / "team.openings_bak1.db";
		std::string err;

		Database::YXDBStorage sTeam;
		check(sTeam.open(teamDb, true, 1, false, err), "open team.db failed");
		Database::DBRecord rTeam{Database::LABEL_NONE, 990, 0, ""};
		rTeam.set_depth_bound(10, BOUND_EXACT);
		sTeam.set(Database::construct_key(make_pos({Square(7, 7)})), rTeam);
		check(sTeam.flush(err), "flush team.db failed");

		Database::YXDBStorage sMulti;
		check(sMulti.open(multiDotDb, true, 1, false, err), "open team.openings.db failed");
		Database::DBRecord rMulti{Database::LABEL_NONE, 75, 0, ""};
		rMulti.set_depth_bound(10, BOUND_EXACT);
		sMulti.set(Database::construct_key(make_pos({Square(7, 7)})), rMulti);
		check(sMulti.flush(err), "first flush team.openings.db failed");
		rMulti.value = 80;
		sMulti.set(Database::construct_key(make_pos({Square(7, 7)})), rMulti);
		check(sMulti.flush(err), "second flush team.openings.db failed");

		check(std::filesystem::exists(expectedBak1), "expected multi-dot backup team.openings_bak1.db");
		Database::YXDBStorage verifyTeam;
		check(verifyTeam.open(teamDb, true, 0, false, err), "reopen team.db failed");
		Database::DBRecord got;
		check(verifyTeam.get(Database::construct_key(make_pos({Square(7, 7)})), got) && got.value == 990,
			  "sibling team.db was clobbered by multi-dot backup");
	}

	// 2. [P1 #2 & #3] Same-path reload keeps uncommitted writes; failed flush keeps current DB intact for retry.
	{
		const auto dbA = dir / "reload_a.db";
		const auto dbB = dir / "reload_b.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([](const InfoFull&) {});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([](const std::vector<RootMove>&) {});

		std::string err;
		check(engine.set_options("DatabaseReadonly", 0), "set readonly=0 failed");
		check(engine.load_database(dbA, err), "load dbA failed: " + err);
		Database::DBRecord rec{Database::LABEL_NONE, 123, 0, "pending"};
		rec.set_depth_bound(8, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, rec, err), "db_put on dbA failed");

		// Reloading the exact same path must keep the uncommitted edit in memory.
		check(engine.load_database(dbA, err), "same-path reload failed: " + err);
		Database::DBRecord out;
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == 123,
			  "same-path reload lost uncommitted in-memory record");

		// Block temporary file creation by creating a directory at dbA.tmp; switching and closing must fail
		// without destroying dbA or losing its pending edit.
		auto blockingTmp = dbA;
		blockingTmp += ".tmp";
		std::filesystem::create_directory(blockingTmp, ec);
		check(!engine.load_database(dbB, err) && !err.empty(), "switch must fail when old DB flush fails");
		check(engine.has_database() && engine.get_database()->is_dirty(), "old DB must remain attached and dirty");
		check(!engine.close_database(err) && !err.empty(), "close must fail when dirty DB flush fails");
		check(engine.has_database() && engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == 123,
			  "failed close must retain old DB and pending records");

		// Unblock and verify retry succeeds.
		std::filesystem::remove(blockingTmp, ec);
		check(engine.save_database(err), "retry save_database failed: " + err);
		check(engine.close_database(err), "close_database after retry failed: " + err);
	}

	// 3. [P1 #5, #6, #7, P2 #1, #2] Blocked sentinel, PV W/L clamping, TT invalidation, dbWinMove PV, multi-thread
	// block.
	{
		const auto dbPath = dir / "search_reg.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		InfoFull lastFull{};
		bool sawFull = false;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([&](const InfoFull& info) {
			lastFull = info;
			sawFull = true;
		});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		std::string err;
		check(engine.set_options("DatabaseReadonly", 0), "set readonly=0 failed");
		check(engine.load_database(dbPath, err), "load search_reg.db failed");

		// [P1 #7] dbput / dbdel must invalidate TT immediately without ucinewgame.
		Database::DBRecord drawRec{Database::LABEL_DRAW, 0, 0, ""};
		drawRec.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, drawRec, err), "db_put draw on 7,7 failed");
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, {});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().score == VALUE_DRAW, "draw DB entry must produce score 0");

		bool existed = false;
		check(engine.db_del(RULE_BOARD_SIZE, {Square(7, 7)}, existed, err) && existed, "db_del 7,7 failed");
		// Immediately re-search WITHOUT search_clear(): TT must have been invalidated.
		engine.go(RULE_BOARD_SIZE, {});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().score != VALUE_DRAW,
			  "search after db_del must not return stale TT draw score");

		// [P1 #5] Blocking every child of (7,7) must return bestmove none and NOT write fake mate to (7,7).
		const Position p77 = make_pos({Square(7, 7)});
		const auto cands77 = genRootMove(p77);
		Database::DBRecord blockRec{Database::LABEL_BLOCKMOVE, 0, 0, ""};
		for (Square sq : cands77)
			check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), sq}, blockRec, err), "db_put block child failed");
		engine.set_options("DatabaseWritePly", 2);
		engine.set_options("DatabaseWriteMinDepth", 4);
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == Square::NONE &&
				  lastResult.front().score == VALUE_DRAW,
			  "all-blocked root must return bestmove none with VALUE_DRAW");
		Database::DBRecord parentAfterBlock;
		check(!engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, parentAfterBlock) ||
				  !Database::label_equals(parentAfterBlock.label, Database::LABEL_WIN),
			  "all-blocked root must never write fake LABEL_WIN to parent");

		// [P1 #6] Marking every child of (7,7) as LABEL_LOSE (0 / exact) must enforce a losing root score at PV end.
		check(engine.set_options("DatabaseReadonly", 1), "set readonly=1 failed");
		Database::DBRecord loseRec{Database::LABEL_LOSE, 0, 0, ""};
		loseRec.set_depth_bound(1, BOUND_EXACT);
		for (Square sq : cands77)
			check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), sq}, loseRec, err), "db_put lose child failed");
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && is_loss(lastResult.front().score),
			  "PV search must clamp against child LABEL_LOSE bounds");
		for (Square sq : cands77)
			engine.db_del(RULE_BOARD_SIZE, {Square(7, 7), sq}, existed, err);

		// [P2 #1] Promoting dbWinMove in single-thread search must emit a matching final PV update.
		const std::vector<Square> seq2{Square(7, 7), Square(8, 8)};
		Database::DBRecord winChild{Database::LABEL_WIN, -29990, 0, ""};
		winChild.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, winChild, err),
			  "db_put winChild failed");
		sawFull = false;
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, seq2);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == Square(2, 2),
			  "dbWinMove 2,2 must be selected as bestmove");
		check(sawFull && !lastFull.pv.empty() && lastFull.pv.front() == Square(2, 2) && is_win(lastFull.score),
			  "final info PV must match promoted dbWinMove 2,2 and winning score");
		engine.db_del(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, existed, err);

		// [P2 #2] Multi-thread search must sync root LABEL_BLOCKMOVE across all worker threads.
		check(engine.set_options("Threads", 2), "set Threads=2 failed");
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, seq2);
		engine.wait_for_search_finished();
		const Square naturalMt = lastResult.front().pv.front();
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), naturalMt}, blockRec, err),
			  "db_put mt block failed");
		engine.go(RULE_BOARD_SIZE, seq2);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != naturalMt,
			  "Threads=2 must exclude LABEL_BLOCKMOVE root candidate on all workers");
		check(engine.set_options("Threads", 1), "restore Threads=1 failed");

		// [P2 #5] Over-long comment (> 65530 bytes) must be rejected cleanly.
		Database::DBRecord tooLong{Database::LABEL_NONE, 10, 0, std::string(Database::DB_MAX_TEXT_BYTES + 1, 'a')};
		tooLong.set_depth_bound(4, BOUND_EXACT);
		check(!engine.db_put(RULE_BOARD_SIZE, seq2, tooLong, err) && !err.empty(),
			  "comment exceeding DB_MAX_TEXT_BYTES must be rejected");

		check(engine.close_database(err), "close search_reg.db failed");
	}

	// 4. [P1 #8, P2 #3, P2 #4, P2 #6, OverwriteRule] Legacy GBK->UTF-8, truncated header, null+text, streaming LZ4.
	{
		// [P1 #8] Craft a legacy raw YXDB without charset="UTF-8" containing GBK bytes for "测试" (b2 e2 ca d4).
		const auto legacyPath = dir / "legacy_gbk.db";
		{
			std::ofstream f(legacyPath, std::ios::binary | std::ios::trunc);
			const uint32_t numRecs = 1;
			f.write(reinterpret_cast<const char*>(&numRecs), sizeof(numRecs));
			const uint16_t keyLen = 5; // rule + w + h + (7,7)
			const int8_t keyData[5] = {0, 15, 15, 7, 7};
			f.write(reinterpret_cast<const char*>(&keyLen), sizeof(keyLen));
			f.write(reinterpret_cast<const char*>(keyData), sizeof(keyData));
			const unsigned char gbk[4] = {0xB2, 0xE2, 0xCA, 0xD4}; // "测试" in GBK
			const uint16_t recLen = 5 + 4;
			const int8_t label = static_cast<int8_t>(Database::LABEL_NONE);
			const int16_t val = 10;
			const int16_t dbnd = static_cast<int16_t>((4 << 2) | BOUND_EXACT);
			f.write(reinterpret_cast<const char*>(&recLen), sizeof(recLen));
			f.write(reinterpret_cast<const char*>(&label), 1);
			f.write(reinterpret_cast<const char*>(&val), 2);
			f.write(reinterpret_cast<const char*>(&dbnd), 2);
			f.write(reinterpret_cast<const char*>(gbk), 4);
		}
		Database::YXDBStorage legacy;
		std::string err;
		check(legacy.open(legacyPath, false, 0, false, err), "open legacy GBK DB failed: " + err);
		check(legacy.flush(err), "flush transcoded legacy DB failed: " + err);

		Database::YXDBStorage reloaded;
		check(reloaded.open(legacyPath, false, 0, false, err), "reload transcoded DB failed: " + err);
		Database::DBRecord rec;
		check(reloaded.get(Database::construct_key(make_pos({Square(7, 7)})), rec), "query transcoded record failed");
		const std::string expectedUtf8("\xE6\xB5\x8B\xE8\xAF\x95", 6); // UTF-8 "测试"
		check(rec.text == expectedUtf8, "legacy GBK comment was not transcoded to UTF-8");

		// [P2 #3] Strict mode must fail on an invalid key header with truncated payload.
		const auto truncPath = dir / "trunc_invalid_hdr.db";
		{
			std::ofstream f(truncPath, std::ios::binary | std::ios::trunc);
			const uint32_t numRecs = 1;
			const uint16_t keyLen = 3;
			const int8_t badHdr[3] = {99, 15, 15}; // Invalid rule 99, EOF right after header
			f.write(reinterpret_cast<const char*>(&numRecs), sizeof(numRecs));
			f.write(reinterpret_cast<const char*>(&keyLen), sizeof(keyLen));
			f.write(reinterpret_cast<const char*>(badHdr), sizeof(badHdr));
		}
		Database::YXDBStorage strictReader;
		check(!strictReader.open(truncPath, false, 0, false, err) && !err.empty(),
			  "strict open must reject invalid key header with truncated record payload");

		// [P2 #4] Inserting LABEL_NULL with non-empty text must normalize to LABEL_NONE and survive save/reload.
		const auto normPath = dir / "null_text.db";
		Database::YXDBStorage normDb;
		check(normDb.open(normPath, true, 0, false, err), "open null_text.db failed");
		Database::DBRecord nullWithText{Database::LABEL_NULL, 0, 0, "memo"};
		normDb.set(Database::construct_key(make_pos({Square(7, 7)})), nullWithText);
		check(normDb.flush(err), "flush null_text.db failed");
		Database::YXDBStorage normReload;
		check(normReload.open(normPath, true, 0, false, err), "reload null_text.db failed");
		Database::DBRecord normOut;
		check(normReload.get(Database::construct_key(make_pos({Square(7, 7)})), normOut) &&
				  normOut.label == Database::LABEL_NONE && normOut.text == "memo",
			  "LABEL_NULL with text must normalize to LABEL_NONE and survive reload");

		// [P2 #6] Streaming LZ4 multi-chunk roundtrip (> 150 KiB raw payload across multiple 64 KiB chunks).
		const auto bigPath = dir / "streaming_lz4.db";
		Database::YXDBStorage bigWriter;
		check(bigWriter.open(bigPath, true, 0, false, err), "open streaming_lz4.db failed");
		const std::string payload(200, 'X');
		int inserted = 0;
		for (int x = 0; x < 15 && inserted < 900; ++x) {
			for (int y = 0; y < 15 && inserted < 900; ++y) {
				if (x == 7 && y == 7)
					continue;
				for (int x2 = 0; x2 < 4 && inserted < 900; ++x2) {
					if ((x2 == 7 && 0 == 7) || (x2 == x && 0 == y))
						continue;
					Database::DBRecord r{Database::LABEL_NONE, static_cast<Database::DBValue>(inserted), 0, payload};
					r.set_depth_bound(12, BOUND_EXACT);
					bigWriter.set(Database::construct_key(make_pos({Square(7, 7), Square(x, y), Square(x2, 0)})), r);
					++inserted;
				}
			}
		}
		const size_t expectedCount = bigWriter.size();
		check(bigWriter.flush(err), "flush streaming_lz4.db failed: " + err);
		Database::YXDBStorage bigReader;
		check(bigReader.open(bigPath, true, 0, false, err), "reload streaming_lz4.db failed: " + err);
		check(bigReader.size() == expectedCount, "streaming LZ4 record count mismatch");

		// OverwriteRule alignment: same mate distance BOUND_EXACT must overwrite non-exact bound.
		Database::DBRecord winUpper{Database::LABEL_WIN, -29990, 0, ""};
		winUpper.set_depth_bound(6, BOUND_UPPER);
		Database::DBRecord winExact{Database::LABEL_WIN, -29990, 0, ""};
		winExact.set_depth_bound(6, BOUND_EXACT);
		check(Database::check_overwrite(winUpper, winExact, Database::OverwriteRule::BetterValueDepthBound),
			  "same-distance BOUND_EXACT mate must overwrite non-exact mate");
		check(!Database::check_overwrite(winExact, winUpper, Database::OverwriteRule::BetterValueDepthBound),
			  "same-distance non-exact mate must not overwrite BOUND_EXACT mate");
	}

	std::filesystem::remove_all(dir, ec);
}

void test_multirule_swap1_and_zero_overhead() {
	std::error_code ec;
	const auto dir = std::filesystem::temp_directory_path() / "momoku_db_multirule_tests";
	std::filesystem::remove_all(dir, ec);
	std::filesystem::create_directories(dir, ec);

	// 1. Multi-rule isolation & per-rule max_stones() in one shared YXDB file.
	{
		const auto multiPath = dir / "multi_rule.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([](const InfoFull&) {});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		std::string err;
		check(engine.load_database(multiPath, err), "load multi_rule.db failed: " + err);

		Database::DBRecord fsRec{Database::LABEL_NONE, -300, 0, "fs"};
		fsRec.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord fsDeep{Database::LABEL_FORCEMOVE, 50, 0, "fs-force"};
		fsDeep.set_depth_bound(8, BOUND_EXACT);
		Database::DBRecord stdRec{Database::LABEL_NONE, -120, 0, "std"};
		stdRec.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord rjRec{Database::LABEL_NONE, -40, 0, "renju"};
		rjRec.set_depth_bound(14, BOUND_EXACT);

		check(engine.set_rule(Rule::Freestyle, err), "set Freestyle failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, fsRec, err), "db_put fsRec failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8), Square(2, 2)}, fsDeep, err),
			  "db_put fsDeep failed");

		check(engine.set_rule(Rule::Standard, err), "set Standard failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, stdRec, err), "db_put stdRec failed");

		check(engine.set_rule(Rule::Renju, err), "set Renju failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, rjRec, err), "db_put rjRec failed");

		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 3, "Freestyle max_stones must be 3");
		check(engine.get_database()->max_stones(Database::Rule::STANDARD) == 1, "Standard max_stones must be 1");
		check(engine.get_database()->max_stones(Database::Rule::RENJU) == 1, "Renju max_stones must be 1");

		check(engine.save_database(err), "save multi_rule.db failed: " + err);
		check(engine.close_database(err), "close multi_rule.db failed: " + err);
		check(engine.load_database(multiPath, err), "reload multi_rule.db failed: " + err);
		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 3,
			  "reloaded Freestyle max_stones must be 3");
		check(engine.get_database()->max_stones(Database::Rule::STANDARD) == 1,
			  "reloaded Standard max_stones must be 1");
		check(engine.get_database()->max_stones(Database::Rule::RENJU) == 1, "reloaded Renju max_stones must be 1");

		Database::DBRecord out;
		check(engine.set_rule(Rule::Freestyle, err), "switch Freestyle failed");
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == -300 && out.text == "fs",
			  "Freestyle record mismatch after reload");
		check(engine.set_rule(Rule::Standard, err), "switch Standard failed");
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == -120 && out.text == "std",
			  "Standard record mismatch after reload");
		// Standard search at {7,7, 8,8} must NOT see Freestyle's LABEL_FORCEMOVE at (2,2).
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7), Square(8, 8)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(2, 2),
			  "Standard search must not observe Freestyle LABEL_FORCEMOVE");
		check(engine.set_rule(Rule::Renju, err), "switch Renju failed");
		check(engine.db_query(RULE_BOARD_SIZE, {Square(7, 7)}, out) && out.value == -40 && out.text == "renju",
			  "Renju record mismatch after reload");

		// 2. Renju forbidden-move safety: DB LABEL_FORCEMOVE / LABEL_WIN on forbidden overline (8,7) must be ignored.
		const std::vector<Square> renjuOverlineSeq{
			Square(5, 7), Square(7, 5),	 Square(6, 7),	Square(0, 1),  Square(7, 7), Square(0, 3),
			Square(9, 7), Square(14, 0), Square(10, 7), Square(14, 2), Square(7, 6), Square(14, 4),
			Square(7, 8), Square(0, 6),	 Square(7, 9),	Square(0, 8),
		};
		std::vector<Square> illegalForce = renjuOverlineSeq;
		illegalForce.emplace_back(8, 7); // Overline (6-in-a-row): forbidden for Renju Black
		Database::DBRecord badForce{Database::LABEL_FORCEMOVE, 500, 0, "illegal-overline"};
		badForce.set_depth_bound(20, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, illegalForce, badForce, err), "db_put Renju forbidden force failed");
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, renjuOverlineSeq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() == Square(7, 10),
			  "Renju Black must reject forbidden DB LABEL_FORCEMOVE (8,7) and play exact-5 (7,10)");

		// Also test non-T5 Renju position where (8,7) is forbidden overline and marked LABEL_FORCEMOVE:
		// Black has (5,7),(6,7),(7,7),(9,7),(10,7) without an immediate exact-5 elsewhere.
		const std::vector<Square> renjuNoT5Seq{Square(5, 7), Square(0, 0), Square(6, 7),  Square(0, 1),	 Square(7, 7),
											   Square(0, 2), Square(9, 7), Square(14, 0), Square(10, 7), Square(14, 1)};
		std::vector<Square> illegalNoT5 = renjuNoT5Seq;
		illegalNoT5.emplace_back(8, 7);
		check(engine.db_put(RULE_BOARD_SIZE, illegalNoT5, badForce, err), "db_put Renju no-T5 forbidden force failed");
		engine.go(RULE_BOARD_SIZE, renjuNoT5Seq);
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().pv.front() != Square(8, 7),
			  "Renju Black must never play forbidden DB LABEL_FORCEMOVE (8,7) even without immediate T5");

		check(engine.close_database(err), "close multi_rule.db failed");
	}

	// 3. Zero-overhead post-max_stones NFC: searching past max_stones(rule) with a readonly DB attached
	// must match an unloaded engine bit-for-bit in nodes, bestmove, and score.
	{
		const auto swapDbPath = dir / "swap1_only.db";
		Engine engine(16ULL * 1024ULL * 1024ULL);
		std::vector<RootMove> lastResult;
		engine.set_on_update_no_moves([](const InfoShort&) {});
		engine.set_on_update_full([](const InfoFull&) {});
		engine.set_on_iter([](const InfoIteration&) {});
		engine.set_on_bestmove([&](const std::vector<RootMove>& rms) { lastResult = rms; });

		const std::vector<Square> midSeq{Square(7, 7), Square(8, 8), Square(6, 7)};
		engine.set_options("depth_limit", 6);
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, midSeq);
		engine.wait_for_search_finished();
		const uint64_t baseNodes = engine.nodes_searched();
		const Square baseMove = lastResult.front().pv.front();
		const Value baseScore = lastResult.front().score;

		std::string err;
		check(engine.load_database(swapDbPath, err), "load swap1_only.db failed: " + err);
		Database::DBRecord ply1Neg{Database::LABEL_NONE, -250, 0, "black-adv"};
		ply1Neg.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord ply1Pos{Database::LABEL_NONE, 250, 0, "white-adv"};
		ply1Pos.set_depth_bound(14, BOUND_EXACT);
		Database::DBRecord ply1LowerNeg{Database::LABEL_NONE, -250, 0, "lower-neg"};
		ply1LowerNeg.set_depth_bound(14, BOUND_LOWER);
		Database::DBRecord ply1Win{Database::LABEL_WIN, -29990, 0, "black-win"};
		ply1Win.set_depth_bound(10, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, ply1Neg, err), "db_put ply1Neg failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(0, 0)}, ply1Pos, err), "db_put ply1Pos failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(6, 6)}, ply1LowerNeg, err), "db_put ply1LowerNeg failed");
		check(engine.db_put(RULE_BOARD_SIZE, {Square(5, 5)}, ply1Win, err), "db_put ply1Win failed");
		check(engine.get_database()->max_stones(Database::Rule::FREESTYLE) == 1, "1-ply DB must have max_stones == 1");
		check(engine.set_options("DatabaseReadonly", 1), "set readonly=1 failed");

		// Search at ply 3 (> max_stones == 1): must be bit-identical to unloaded engine.
		engine.search_clear();
		engine.set_options("depth_limit", 6);
		engine.go(RULE_BOARD_SIZE, midSeq);
		engine.wait_for_search_finished();
		check(engine.nodes_searched() == baseNodes && lastResult.front().pv.front() == baseMove &&
				  lastResult.front().score == baseScore,
			  "readonly search past max_stones(rule) must be bit-identical to unloaded search");

		// 4. Ply-1 `go swapable` direct DB evaluation.
		engine.set_options("swapable", 1);
		engine.set_options("depth_limit", 4);

		// 4a. Exact negative DB record -> instant swap with 0 search nodes.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().swap && engine.nodes_searched() == 0 &&
				  lastResult.front().score == -250,
			  "exact negative ply-1 DB record must trigger instant bestmove swap at 0 nodes");

		// 4b. LABEL_WIN on ply-1 position -> instant swap with 0 search nodes.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(5, 5)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && lastResult.front().swap && engine.nodes_searched() == 0,
			  "LABEL_WIN ply-1 DB record must trigger instant bestmove swap at 0 nodes");

		// 4c. BOUND_LOWER negative record does NOT prove White < 0 -> must NOT instant-swap at 0 nodes.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(6, 6)});
		engine.wait_for_search_finished();
		check(engine.nodes_searched() > 0, "BOUND_LOWER negative ply-1 record must not instant-swap without search");

		// 4d. Exact positive DB record -> White keeps (no swap) and searches for 2nd move.
		engine.search_clear();
		engine.go(RULE_BOARD_SIZE, {Square(0, 0)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && !lastResult.front().swap && lastResult.front().pv.front() != Square::NONE &&
				  engine.nodes_searched() > 0,
			  "exact positive 1-ply DB record must keep and search for best 2nd move");

		// 4e. Deep positive DB record overrides shallower negative search score (dbKeepSwap1).
		Database::DBRecord deepPosOnCenter{Database::LABEL_NONE, 25, 0, "deep-keep"};
		deepPosOnCenter.set_depth_bound(16, BOUND_EXACT); // 32 half-ply > depth_limit=2
		check(engine.db_put(RULE_BOARD_SIZE, {Square(7, 7)}, deepPosOnCenter, err), "db_put deepPosOnCenter failed");
		engine.search_clear();
		engine.set_options("depth_limit", 2);
		engine.go(RULE_BOARD_SIZE, {Square(7, 7)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && !lastResult.front().swap,
			  "deeper positive DB record must prevent shallower negative search from wrongly swapping");

		// 4f. 2-ply Swap1 DB with DatabaseBookMinDepth > 0 plays verified refutation immediately without swapping.
		Database::DBRecord refutationChild{Database::LABEL_NONE, -250, 0, "refute-0,0"};
		refutationChild.set_depth_bound(14, BOUND_EXACT);
		check(engine.db_put(RULE_BOARD_SIZE, {Square(0, 0), Square(7, 7)}, refutationChild, err),
			  "db_put refutationChild failed");
		check(engine.set_options("DatabaseBookMinDepth", 10), "set DatabaseBookMinDepth=10 failed");
		engine.search_clear();
		engine.set_options("depth_limit", 4);
		engine.go(RULE_BOARD_SIZE, {Square(0, 0)});
		engine.wait_for_search_finished();
		check(!lastResult.empty() && !lastResult.front().swap && lastResult.front().pv.front() == Square(7, 7) &&
				  engine.nodes_searched() == 0,
			  "2-ply Swap1 DB with DatabaseBookMinDepth must immediately play verified refutation without swapping");

		check(engine.set_options("DatabaseBookMinDepth", 0), "restore DatabaseBookMinDepth=0 failed");
		check(engine.set_options("swapable", 0), "restore swapable=0 failed");
		check(engine.close_database(err), "close swap1_only.db failed");
	}

	std::filesystem::remove_all(dir, ec);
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
		run_test("pr45_review_regressions", test_pr45_review_regressions);
		run_test("multirule_swap1_and_zero_overhead", test_multirule_swap1_and_zero_overhead);
	} catch (const std::exception& e) {
		std::cerr << "[  FAILED  ] " << e.what() << '\n';
		return 1;
	}
	std::cout << "[  PASSED  ] database verification\n";
	return 0;
}
