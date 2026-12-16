// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.
//
// Momoku is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3 of the License.
//
// Momoku is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Momoku. If not, see <https://www.gnu.org/licenses/>.

#include "engine.h"
#include "nnue.h"
#include "opening.h"
#include "search_params.h"

#include <algorithm>
#include <optional>

namespace {
constexpr size_t MEBIBYTE = 1024ULL * 1024ULL;
constexpr size_t MIN_HASH_BYTES = 16ULL * MEBIBYTE;
#ifdef __EMSCRIPTEN__
constexpr size_t DEFAULT_HASH_BYTES = 32ULL * MEBIBYTE;
#else
constexpr size_t DEFAULT_HASH_BYTES = 300ULL * MEBIBYTE;
#endif
constexpr size_t MAX_THREADS = 128;

size_t normalized_hash_bytes(size_t bytes) {
	return std::max(bytes, MIN_HASH_BYTES);
}

bool build_db_position(int gameSize, Rule rule, const std::vector<Square>& seq, std::optional<Position>& outPos,
					   std::string* error = nullptr) {
	if (gameSize != RULE_BOARD_SIZE) {
		if (error)
			*error = "unsupported board size " + std::to_string(gameSize) + " (expected " +
					 std::to_string(RULE_BOARD_SIZE) + ")";
		return false;
	}
	if (seq.size() > static_cast<size_t>(RULE_BOARD_SIZE * RULE_BOARD_SIZE)) {
		if (error)
			*error = "move sequence length " + std::to_string(seq.size()) + " exceeds board capacity";
		return false;
	}
	outPos.emplace(gameSize, false, rule);
	Position& pos = *outPos;
	for (size_t i = 0; i < seq.size(); ++i) {
		const Square sq = seq[i];
		if (sq._sq < 0 || sq._sq >= BOARD_SIZE || sq == Square::NONE) {
			if (error)
				*error = "move " + std::to_string(i + 1) + " is not a valid board square";
			outPos.reset();
			return false;
		}
		const int x = sq.x();
		const int y = sq.y();
		if (x < 0 || x >= gameSize || y < 0 || y >= gameSize || pos.notin(sq)) {
			if (error)
				*error = "move " + std::to_string(i + 1) + " is out of board bounds";
			outPos.reset();
			return false;
		}
		if (pos[sq] != Empty) {
			if (error)
				*error = "move " + std::to_string(i + 1) + " (" + std::to_string(x) + "," + std::to_string(y) +
						 ") duplicates an occupied square";
			outPos.reset();
			return false;
		}
		pos.make_move(sq);
	}
	return true;
}
} // namespace

TimePoint Engine::search_time_budget(TimePoint turnLimit) {
	if (turnLimit <= 0)
		return turnLimit;

	// Rapfi reserves 30 ms for GUI/protocol delay. Use the same ceiling while
	// scaling the reserve down for very short test limits so they remain useful.
	const TimePoint reserve = std::clamp(turnLimit / 20, TimePoint(1), TimePoint(30));
	return std::max(TimePoint(1), turnLimit - reserve);
}

std::size_t Options::count(const std::string& name) const {
	return optionsMap.count(name);
}

std::optional<std::string_view> Options::canonical_key(const std::string& name) const {
	auto it = optionsMap.find(name);
	if (it == optionsMap.end())
		return std::nullopt;
	return std::string_view(it->first);
}

int64_t Options::operator[](const std::string& name) const {
	auto it = optionsMap.find(name);
	return it != optionsMap.end() ? it->second : 0;
}

int64_t& Options::operator[](const std::string& name) {
	return optionsMap[name];
}

Engine::Engine() : Engine(DEFAULT_HASH_BYTES) {}

Engine::Engine(std::size_t initialHashBytes) {

	options["timeout_turn"] = 1000; //- time limit for each move(milliseconds, 0 = play as fast as possible)
	options["timeout_match"] = 0;	//- time limit of a whole match(milliseconds, 0 = no limit)
	options["max_memory"] = normalized_hash_bytes(initialHashBytes); //- transposition-table memory limit in bytes
	options["time_left"] = 0; //- remaining time limit of a whole match(milliseconds)
	options["game_type"] = 0; //- 0 = opponent is human, 1 = opponent is brain, 2 = tournament, 3 = network tournament
	// options["evaluate"]				//- coordinates X, Y representing current position of the mouse cursor
	// options["folder"]					//- folder for persistent files
	options["MultiPV"] = 1;
	options["nodes_limit"] = 0;
	options["depth_limit"] = 0;
	options["clock_p1"] = 0;
	options["clock_p2"] = 0;
	options["inc_p1"] = 0;
	options["inc_p2"] = 0;
	options["swap1"] = 0;
	options["swapable"] = 0;
	options["DatabaseReadonly"] = 1;
	options["DatabaseCompress"] = 1;
	options["DatabaseQueryPly"] = 3;
	options["DatabaseBookMinDepth"] = 0;
	options["DatabaseWritePly"] = 2;
	options["DatabaseWriteMinDepth"] = 12;
	options["DatabaseBackups"] = 1;
	sync_rule_default_params();

	// A single thread is the deterministic baseline for correctness tests and
	// bench signatures. Users can still opt into parallel search through UCI.
	options["Threads"] = 1;
	Nnue::setThreadCount(options["Threads"]);

	threads.set({options, threads, tt, database.get()}, updateContext);
	tt.resize(normalized_hash_bytes(options["max_memory"]));
	options["max_memory"] = static_cast<int64_t>(tt.size_bytes());
}

Engine::~Engine() {
	wait_for_search_finished();
	if (database && database->is_dirty() && options["DatabaseReadonly"] == 0) {
		try {
			std::string ignoredError;
			database->flush(ignoredError);
		} catch (...) {
		}
	}
}

void Engine::sync_rule_default_params() {
	const SearchParams resolved = resolveSearchParams(rule_, [&](std::string_view name) -> std::optional<int> {
		if (auto it = tuneParamOverrides_.find(name); it != tuneParamOverrides_.end())
			return it->second;
		return std::nullopt;
	});
	forEachTuneParam([&](const TuneParamDesc& desc) { options[desc.name] = resolved.*(desc.field); });
}

bool Engine::set_options(std::string option, size_t value) {

	if (const TuneParamDesc* tune = findTuneParam(option)) {
		if (static_cast<int64_t>(value) < tune->minValue || static_cast<int64_t>(value) > tune->maxValue)
			return false;
		wait_for_search_finished();
		options[tune->name] = static_cast<int64_t>(value);
		tuneParamOverrides_[tune->name] = static_cast<int>(value);
		search_clear();
		return true;
	}

	if (const auto canonical = options.canonical_key(option)) {
		const std::string_view key = *canonical;
		if (key == "DatabaseReadonly") {
			std::string ignoredError;
			return set_database_readonly(value != 0, ignoredError);
		}
		wait_for_search_finished();
		if (key == "Threads")
			value = std::max<size_t>(1, value);
		options[option] = value;

		if (key == "Threads") {
			Nnue::setThreadCount(value);
			threads.set({options, threads, tt, database.get()}, updateContext);
		}
		if (key == "max_memory") {
			tt.resize(normalized_hash_bytes(options["max_memory"]));
			options["max_memory"] = static_cast<int64_t>(tt.size_bytes());
		}
		if (key == "DatabaseCompress" && database) {
			database->set_compressed(value != 0);
		}
		if (key == "DatabaseBackups" && database) {
			database->set_backups(static_cast<int>(value));
		}
		return true;
	} else
		return false;
}

bool Engine::set_rule(Rule rule, std::string& error) {
	if (static_cast<size_t>(rule) >= RULE_NB) {
		error = "Unsupported rule";
		return false;
	}
	wait_for_search_finished();
	const bool changed = (rule_ != rule);
	rule_ = rule;
	sync_rule_default_params();
	const bool unloadedNnue = Nnue::unloadIfIncompatible(rule_);
	if (changed || unloadedNnue)
		search_clear();
	error.clear();
	return true;
}

bool Engine::has_tune_param_override(std::string_view name) const {
	const TuneParamDesc* tune = findTuneParam(name);
	return tune != nullptr && tuneParamOverrides_.count(tune->name) != 0;
}

void Engine::clear_tune_param_overrides() {
	wait_for_search_finished();
	if (tuneParamOverrides_.empty())
		return;
	tuneParamOverrides_.clear();
	sync_rule_default_params();
	search_clear();
}

bool Engine::load_nnue(const std::filesystem::path& path, std::string& error) {
	wait_for_search_finished();
	if (!Nnue::load(path.string(), error, rule_))
		return false;
	search_clear();
	return true;
}

bool Engine::load_nnue_side(Piece side, const std::filesystem::path& path, std::string& error) {
	wait_for_search_finished();
	if (!Nnue::loadSide(side, path.string(), error, rule_))
		return false;
	search_clear();
	return true;
}

bool Engine::load_nnue_pair(const std::filesystem::path& blackPath, const std::filesystem::path& whitePath,
							std::string& error) {
	wait_for_search_finished();
	if (!Nnue::loadPair(blackPath.string(), whitePath.string(), error, rule_))
		return false;
	search_clear();
	return true;
}

void Engine::set_nnue_huge_pages(Nnue::HugePageMode mode) {
	wait_for_search_finished();
	Nnue::setHugePages(mode);
}

bool Engine::load_database(const std::filesystem::path& path, std::string& error) {
	wait_for_search_finished();
	error.clear();

	const std::string pathText = Database::path_to_utf8(path);
	if (pathText.empty() || pathText == "<none>" || pathText == "none")
		return close_database(error);

	auto normalizePath = [](const std::filesystem::path& p) {
		std::error_code ec;
		auto canon = std::filesystem::weakly_canonical(p, ec);
		return ec ? p.lexically_normal() : canon;
	};

	const bool compress = options["DatabaseCompress"] != 0;
	const int backups = static_cast<int>(options["DatabaseBackups"]);

	// Reusing the exact same loaded database preserves uncommitted in-memory edits.
	if (database && normalizePath(database->path()) == normalizePath(path)) {
		database->set_compressed(compress);
		database->set_backups(backups);
		return true;
	}

	// Flush the current dirty database before switching; on failure, keep it intact for retry.
	if (database && database->is_dirty() && options["DatabaseReadonly"] == 0) {
		if (!database->flush(error))
			return false;
	}

	auto next = std::make_unique<Database::YXDBStorage>();
	if (!next->open(path, compress, backups, false, error))
		return false;

	database = std::move(next);
	threads.set_database(database.get());
	search_clear();
	return true;
}

bool Engine::close_database(std::string& error) {
	wait_for_search_finished();
	error.clear();
	if (database && database->is_dirty() && options["DatabaseReadonly"] == 0) {
		if (!database->flush(error))
			return false;
	}
	database.reset();
	threads.set_database(nullptr);
	search_clear();
	return true;
}

bool Engine::save_database(std::string& error) {
	wait_for_search_finished();
	if (!database) {
		error = "no database loaded";
		return false;
	}
	return database->flush(error);
}

bool Engine::set_database_readonly(bool readonly, std::string& error) {
	wait_for_search_finished();
	error.clear();
	const bool wasWritable = options["DatabaseReadonly"] == 0;
	if (readonly && wasWritable && database && database->is_dirty()) {
		if (!database->flush(error))
			return false;
	}
	options["DatabaseReadonly"] = readonly ? 1 : 0;
	if (database && wasWritable == readonly)
		search_clear();
	return true;
}

bool Engine::has_database() const {
	return database != nullptr;
}

const Database::YXDBStorage* Engine::get_database() const {
	return database.get();
}

bool Engine::db_query(int gameSize, const std::vector<Square>& seq, Database::DBRecord& out) const {
	if (!database)
		return false;
	std::optional<Position> pos;
	if (!build_db_position(gameSize, rule_, seq, pos))
		return false;
	const Database::DBKey key = Database::construct_key(*pos);
	return database->get(key, out, Database::RECORD_MASK_ALL);
}

std::vector<std::pair<Square, Database::DBRecord>> Engine::db_query_children(int gameSize,
																			 const std::vector<Square>& seq) const {
	std::vector<std::pair<Square, Database::DBRecord>> out;
	if (!database)
		return out;
	std::optional<Position> pos;
	if (!build_db_position(gameSize, rule_, seq, pos))
		return out;
	if (pos->cntMove() + 1 > static_cast<int>(database->max_stones(Database::from_rule(rule_))))
		return out;
	const auto parentCtx = database->make_parent_context(Database::construct_raw_key(*pos));
	if (!parentCtx.is_valid())
		return out;
	for (int x = 0; x < gameSize; ++x) {
		for (int y = 0; y < gameSize; ++y) {
			const Square sq(x, y);
			if ((*pos)[sq] != Empty)
				continue;
			Database::DBRecord rec;
			if (database->get_child(parentCtx, sq, rec, Database::RECORD_MASK_ALL))
				out.emplace_back(sq, std::move(rec));
		}
	}
	return out;
}

bool Engine::db_put(int gameSize, const std::vector<Square>& seq, const Database::DBRecord& rec, std::string& error) {
	wait_for_search_finished();
	if (!database) {
		error = "no database loaded";
		return false;
	}
	if (rec.text.size() > Database::DB_MAX_TEXT_BYTES) {
		error = "database comment exceeds maximum " + std::to_string(Database::DB_MAX_TEXT_BYTES) + " bytes";
		return false;
	}
	std::optional<Position> pos;
	if (!build_db_position(gameSize, rule_, seq, pos, &error))
		return false;
	const Database::DBKey key = Database::construct_key(*pos);
	database->set(key, rec, Database::RECORD_MASK_ALL);
	// Invalidate TT once after any search, coalescing consecutive batch dbput edits.
	if (ttDirtyForDb_) {
		tt.clear();
		ttDirtyForDb_ = false;
	}
	return true;
}

bool Engine::db_del(int gameSize, const std::vector<Square>& seq, bool& existed, std::string& error) {
	wait_for_search_finished();
	existed = false;
	if (!database) {
		error = "no database loaded";
		return false;
	}
	std::optional<Position> pos;
	if (!build_db_position(gameSize, rule_, seq, pos, &error))
		return false;
	const Database::DBKey key = Database::construct_key(*pos);
	existed = database->del(key);
	if (existed && ttDirtyForDb_) {
		tt.clear();
		ttDirtyForDb_ = false;
	}
	return true;
}

bool Engine::load_weight_table(Eval::WeightTableKind kind, const std::filesystem::path& path, std::string& error) {
	wait_for_search_finished();

	const std::string pathText = path.string();
	if (pathText == "<internal>" || pathText == "default") {
		Eval::resetWeightTable(kind);
		error.clear();
	} else if (!Eval::loadWeightTable(kind, path, error)) {
		return false;
	}

	// Static values in TT and ordering histories were produced under the old
	// model. Discard both before another search observes the new table.
	search_clear();
	return true;
}

const Options& Engine::get_options() const {
	return options;
}

void Engine::go(int gameSize, std::vector<Square> seq) {
	// The caller's deadline begins at the protocol command, not after replaying
	// the supplied position. Start our clock before doing that setup work.
	const TimePoint startTime = now();

	// Never silently run an NNUE weight loaded for a different rule.
	if (Nnue::enabled() && !Nnue::supportsRule(rule_))
		Nnue::unloadIfIncompatible(rule_);

	// The evaluator is fixed for this search; NNUE never consumes the classical sum.
	Position pos(gameSize, !Nnue::enabled(), rule_);
	for (auto& sq : seq) {
		pos.make_move(sq);
	}

	LimitsType limits;
	limits.movetime = search_time_budget(options["timeout_turn"]);
	limits.nodes = options["nodes_limit"];
	limits.depth = static_cast<int>(options["depth_limit"]);
	limits.time[P1] = options["clock_p1"];
	limits.time[P2] = options["clock_p2"];
	limits.inc[P1] = options["inc_p1"];
	limits.inc[P2] = options["inc_p2"];
	limits.swap1 = options["swap1"] != 0;
	limits.swapable = options["swapable"] != 0;
	limits.startTime = startTime;

	if (!seq.empty())
		Opening::expandBorderCandidates(pos, seq);

	// Expand root candidates to include any evaluated legal DB child outside the default local box
	// (e.g. Swap1 far-corner refutations like (0,0) -> (4,4)) unless a forced 5-in-a-row exists.
	if (database && !seq.empty() &&
		pos.cntMove() + 1 <= static_cast<int>(database->max_stones(Database::from_rule(rule_))) &&
		!pos.st().cntT[T5][pos.side_to_move()] && !pos.st().cntT[T5][~pos.side_to_move()]) {
		std::bitset<BOARD_SIZE> dbMask;
		const auto parentCtx = database->make_parent_context(Database::construct_raw_key(pos));
		if (parentCtx.is_valid()) {
			for (int x = 0; x < gameSize; ++x) {
				for (int y = 0; y < gameSize; ++y) {
					const Square sq(x, y);
					if (!pos.isLegalMove(sq) || pos.cand(sq))
						continue;
					Database::DBRecord rec;
					if (database->get_child(parentCtx, sq, rec, Database::RECORD_MASK_LABEL)) {
						const Database::DBLabel lbl = Database::normalize_label(rec.label);
						if (lbl != Database::LABEL_NULL && lbl != Database::LABEL_BLOCKMOVE)
							dbMask.set(sq._sq);
					}
				}
			}
		}
		pos.apply_candidate_expansion(dbMask);
	}

	ttDirtyForDb_ = true;
	threads.start_thinking(pos, limits);
}

void Engine::stop() {
	threads.stop = true;
}

void Engine::search_clear() {
	wait_for_search_finished();

	tt.clear();
	ttDirtyForDb_ = false;
	threads.clear();
}

void Engine::wait_for_search_finished() {
	threads.main_thread()->wait_for_search_finished();
}

bool Engine::is_searching() const {
	return threads.is_searching();
}

void Engine::set_on_update_no_moves(std::function<void(const InfoShort&)>&& f) {
	updateContext.onUpdateNoMoves = std::move(f);
}

void Engine::set_on_update_full(std::function<void(const InfoFull&)>&& f) {
	updateContext.onUpdateFull = std::move(f);
}

void Engine::set_on_iter(std::function<void(const InfoIteration&)>&& f) {
	updateContext.onIter = std::move(f);
}

void Engine::set_on_bestmove(std::function<void(const std::vector<RootMove>&)>&& f) {
	updateContext.onBestmove = std::move(f);
}

int Engine::get_hashfull(int maxAge) const {
	return tt.hashfull(maxAge);
}

size_t Engine::hash_size_mb() const {
	const size_t bytes = tt.size_bytes();
	return bytes ? std::max<size_t>(1, bytes / MEBIBYTE) : 0;
}

uint64_t Engine::nodes_searched() const {
	return threads.nodes_searched();
}

void Engine::consoleDBG(int gameSize, std::vector<Square> seq) {

	Position pos(gameSize, true, rule_);
	for (auto& sq : seq) {
		pos.make_move(sq);
	}

	const StateInfo& st = pos.st();

	std::cout << "valueP1:" << st.valueP1 << '\n';
	std::cout << "P1 value:\n";
	for (int i = 0; i < 15; i++) {
		for (int j = 0; j < 15; j++) {
			if (pos[{i, j}] == Empty)
				std::cout << pos.value(P1, {i, j}) << "\t";
			else
				std::cout << "-\t";
		}
		std::cout << "\n";
	}
	std::cout << "P2 value:\n";
	for (int i = 0; i < 15; i++) {
		for (int j = 0; j < 15; j++) {
			if (pos[{i, j}] == Empty)
				std::cout << pos.value(P2, {i, j}) << "\t";
			else
				std::cout << "-\t";
		}
		std::cout << "\n";
	}
	/*std::cout << "P1 type:\n";
	for (int i = 0; i < 15; i++) {
		for (int j = 0; j < 15; j++) {
			if (pos[{i, j}] == Empty)
				std::cout << (int)pos.type(P1, { i, j }) << "\t";
			else std::cout << "-\t";
		}
		std::cout << "\n";
	}*/
	std::cout << "\n";

	std::cout << "P1 threats: \n";
	std::cout << "TH3:" << (int)st.cntT[TH3][P1] << " ";
	std::cout << "TDH3:" << (int)st.cntT[TDH3][P1] << " ";
	std::cout << "T4H3:" << (int)st.cntT[T4H3][P1] << " ";
	std::cout << "T4:" << (int)st.cntT[T4][P1] << " ";
	std::cout << "TH4:" << (int)st.cntT[TH4][P1] << " ";
	std::cout << "T5:" << (int)st.cntT[T5][P1] << " ";
	std::cout << "\n";

	std::cout << "P2 threats: \n";
	std::cout << "TH3:" << (int)st.cntT[TH3][P2] << " ";
	std::cout << "TDH3:" << (int)st.cntT[TDH3][P2] << " ";
	std::cout << "T4H3:" << (int)st.cntT[T4H3][P2] << " ";
	std::cout << "T4:" << (int)st.cntT[T4][P2] << " ";
	std::cout << "TH4:" << (int)st.cntT[TH4][P2] << " ";
	std::cout << "T5:" << (int)st.cntT[T5][P2] << " ";
	std::cout << "\n";

	std::cout << "TT hashfull: " << tt.hashfull(10) << "\n";
}
