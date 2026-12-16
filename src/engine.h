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

#ifndef ENGINE
#define ENGINE

#include "db/database.h"
#include "nnue.h"
#include "position.h"
#include "rule.h"
#include "search.h"
#include "threads.h"
#include "tt.h"

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

class Options {
	struct CaseInsensitiveCompare {
		bool operator()(const std::string& s1, const std::string& s2) const {
			return std::lexicographical_compare(s1.begin(), s1.end(), s2.begin(), s2.end(), [](char c1, char c2) {
				return std::tolower(static_cast<unsigned char>(c1)) < std::tolower(static_cast<unsigned char>(c2));
			});
		}
	};
	std::map<std::string, int64_t, CaseInsensitiveCompare> optionsMap;

  public:
	int64_t operator[](const std::string&) const;
	int64_t& operator[](const std::string&);
	std::size_t count(const std::string& name) const;
	std::optional<std::string_view> canonical_key(const std::string& name) const;
};

class Engine {
	// Test-only friend. It lets the regression binary exercise a Worker on its
	// owning thread without making search internals part of the engine API.
	friend class EngineTestAccess;

	TranspositionTable tt;
	std::unique_ptr<Database::YXDBStorage> database;
	bool ttDirtyForDb_ = false;

	Options options;
	Rule rule_ = Rule::Freestyle;
	std::map<std::string_view, int> tuneParamOverrides_;
	ThreadPool threads;

	SearchManager::UpdateContext updateContext;

	void sync_rule_default_params();

	// Convert the externally promised turn deadline into an internal search
	// budget. The remainder covers command parsing, position setup, worker
	// shutdown and writing bestmove back through the protocol pipe.
	static TimePoint search_time_budget(TimePoint turnLimit);

  public:
	Engine();
	explicit Engine(std::size_t initialHashBytes);

	// Cannot be movable due to components holding backreferences to fields
	Engine(const Engine&) = delete;
	Engine(Engine&&) = delete;
	Engine& operator=(const Engine&) = delete;
	Engine& operator=(Engine&&) = delete;

	~Engine();

	// std::uint64_t perft(const std::string& fen, Depth depth);

	// non blocking call to start searching
	void go(int, std::vector<Square>);
	// non blocking call to stop searching
	void stop();

	// blocking call to wait for search to finish
	void wait_for_search_finished();
	bool is_searching() const;

	// modifiers
	void search_clear();

	void set_on_update_no_moves(std::function<void(const InfoShort&)>&&);
	void set_on_update_full(std::function<void(const InfoFull&)>&&);
	void set_on_iter(std::function<void(const InfoIteration&)>&&);
	void set_on_bestmove(std::function<void(const std::vector<RootMove>&)>&&);

	// utility functions
	int get_hashfull(int maxAge = 0) const;
	size_t hash_size_mb() const;
	uint64_t nodes_searched() const;

	bool set_options(std::string option, size_t value);
	Rule rule() const {
		return rule_;
	}
	bool set_rule(Rule rule, std::string& error);
	bool has_tune_param_override(std::string_view name) const;
	void clear_tune_param_overrides();
	bool load_weight_table(Eval::WeightTableKind kind, const std::filesystem::path& path, std::string& error);
	bool load_nnue(const std::filesystem::path& path, std::string& error);
	bool load_nnue_side(Piece side, const std::filesystem::path& path, std::string& error);
	bool load_nnue_pair(const std::filesystem::path& blackPath, const std::filesystem::path& whitePath,
						std::string& error);
	void set_nnue_huge_pages(Nnue::HugePageMode mode);

	bool load_database(const std::filesystem::path& path, std::string& error);
	bool close_database(std::string& error);
	bool save_database(std::string& error);
	bool set_database_readonly(bool readonly, std::string& error);
	bool has_database() const;
	const Database::YXDBStorage* get_database() const;
	bool db_query(int gameSize, const std::vector<Square>& seq, Database::DBRecord& out) const;
	std::vector<std::pair<Square, Database::DBRecord>> db_query_children(int gameSize,
																		 const std::vector<Square>& seq) const;
	bool db_put(int gameSize, const std::vector<Square>& seq, const Database::DBRecord& rec, std::string& error);
	bool db_del(int gameSize, const std::vector<Square>& seq, bool& existed, std::string& error);

	const Options& get_options() const;

	void consoleDBG(int gameSize, std::vector<Square> seq);
};

#endif
