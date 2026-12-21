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

#ifndef PROTOCOL_PISKVORK_H
#define PROTOCOL_PISKVORK_H

#include "engine.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

// Native Piskvork / Gomocup / Yixin-Board protocol frontend (compatible with
// c-gomoku-cli, test.pikafish.org, Piskvork GUI, and Yixin-Board).
class PiskvorkSession {
  public:
	struct Limits {
		size_t maxHashMb = 8192;
		size_t maxThreads = 128;
	};

	struct Config {
		std::filesystem::path exeDir;
		std::filesystem::path nnueFile;
		std::filesystem::path nnueBlackFile;
		std::filesystem::path nnueWhiteFile;
		Rule initialRule = Rule::Freestyle;
		size_t initialHashMb = 0;
		size_t initialThreads = 0;
	};

	using LineEmitter = std::function<void(const std::string&)>;

	explicit PiskvorkSession(LineEmitter emitLine);
	PiskvorkSession(LineEmitter emitLine, Config config, Limits limits = {8192, 128});

	// Returns true when `line` starts with a Piskvork/Gomocup protocol command
	// (used for zero-config auto-detection on the first CLI command).
	static bool looks_like_piskvork_command(std::string_view line);

	// Process one Piskvork command line. Returns false when END is received.
	bool handle_line(std::string_view rawLine);

  private:
	struct BoardEntry {
		Square sq;
		int field; // 1 = self, 2 = opponent
	};

	void emit(const std::string& line) const;
	void attach_callbacks();
	void apply_initial_config();
	void ensure_nnue_loaded(bool forceReload = false);
	bool try_load_weights_from_dir(const std::filesystem::path& dir, Rule rule);

	void handle_start(int size);
	void handle_restart();
	void handle_begin();
	void handle_turn(std::string_view arg);
	void handle_takeback(std::string_view arg);
	void handle_info(std::string_view args);
	void handle_show_forbid() const;
	void handle_board_line(std::string_view trimmed);
	void finalize_board();
	void run_search_and_reply();

	Engine engine_;
	LineEmitter emitLine_;
	Config config_;
	Limits limits_;
	mutable std::mutex emitMutex_;

	int boardSize_ = RULE_BOARD_SIZE;
	bool started_ = false;
	std::vector<Square> moves_;

	// Multiline BOARD / YXBOARD collection state
	bool readingBoard_ = false;
	bool boardThinkOnDone_ = false;
	bool boardHadError_ = false;
	std::vector<BoardEntry> pendingBoard_;

	// Time & search options configured via INFO
	int64_t timeoutTurnMs_ = 5000;
	bool timeoutTurnSet_ = false;
	int64_t timeoutMatchMs_ = 0;
	bool timeoutMatchSet_ = false;
	int64_t timeLeftMs_ = 2147483647LL;
	bool timeLeftSet_ = false;
	int64_t timeIncrementMs_ = 0;
	int showDetail_ = 2;
	size_t maxNodes_ = 0;
	int maxDepth_ = 0;

	// Weight auto-discovery state
	bool nnueAttemptedForRule_ = false;
	Rule nnueAttemptedRule_ = Rule::Freestyle;

	// Captured result from synchronous Engine::go()
	Square lastBestMove_ = Square::NONE;
};

#endif
