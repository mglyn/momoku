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

#include "protocol/piskvork.h"
#include "misc.h"
#include "nnue.h"
#include "position.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef MOMOKU_VERSION
#define MOMOKU_VERSION "0.0.9"
#endif

namespace {

constexpr size_t MIN_HASH_MB = 16;
constexpr int64_t UNLIMITED_TIME_LEFT = 2147483647LL;

std::string_view trim_sv(std::string_view s) {
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1);
	return s;
}

std::string to_upper_ascii(std::string_view s) {
	std::string out;
	out.reserve(s.size());
	for (unsigned char c : s)
		out.push_back(static_cast<char>(std::toupper(c)));
	return out;
}

template <typename T> std::optional<T> parse_int(std::string_view text) {
	text = trim_sv(text);
	if (text.empty())
		return std::nullopt;
	T val{};
	const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), val);
	if (ec != std::errc{} || end != text.data() + text.size())
		return std::nullopt;
	return val;
}

bool parse_xy(std::string_view token, int boardSize, Square& out) {
	token = trim_sv(token);
	const size_t comma = token.find(',');
	if (comma == std::string_view::npos || comma == 0 || comma + 1 >= token.size() ||
		token.find(',', comma + 1) != std::string_view::npos)
		return false;
	auto x = parse_int<int>(token.substr(0, comma));
	auto y = parse_int<int>(token.substr(comma + 1));
	if (!x || !y || *x < 0 || *x >= boardSize || *y < 0 || *y >= boardSize)
		return false;
	out = Square(*x, *y);
	return true;
}

std::string format_alg_square(Square sq) {
	if (sq == Square::NONE)
		return "(NONE)";
	return std::string(1, static_cast<char>('A' + sq.x())) + std::to_string(sq.y() + 1);
}

std::string format_ev_value(Value v) {
	if (!is_valid(v))
		return "0";
	if (is_win(v)) {
		const int plies = std::max(1, VALUE_MATE - v);
		return "+M" + std::to_string(plies);
	}
	if (is_loss(v)) {
		const int plies = std::max(1, VALUE_MATE + v);
		return "-M" + std::to_string(plies);
	}
	return std::to_string(v);
}

std::string format_nodes_compact(uint64_t n) {
	if (n >= 1'000'000ULL) {
		std::ostringstream os;
		os << (n / 1'000'000ULL) << '.' << ((n % 1'000'000ULL) / 100'000ULL) << 'M';
		return os.str();
	}
	if (n >= 10'000ULL)
		return std::to_string(n / 1'000ULL) + "K";
	return std::to_string(n);
}

std::filesystem::path env_path(const char* name) {
	const char* v = std::getenv(name);
	if (!v || !*v)
		return {};
	return std::filesystem::path(v);
}

bool is_occupied(const std::vector<Square>& moves, Square sq) {
	return std::find(moves.begin(), moves.end(), sq) != moves.end();
}

} // namespace

bool PiskvorkSession::looks_like_piskvork_command(std::string_view line) {
	line = trim_sv(line);
	if (line.empty())
		return false;
	size_t sp = 0;
	while (sp < line.size() && !std::isspace(static_cast<unsigned char>(line[sp])))
		++sp;
	const std::string cmd = to_upper_ascii(line.substr(0, sp));
	return cmd == "START" || cmd == "RECTSTART" || cmd == "ABOUT" || cmd == "INFO" || cmd == "RESTART" ||
		   cmd == "BEGIN" || cmd == "TURN" || cmd == "BOARD" || cmd == "YXBOARD" || cmd == "TAKEBACK" || cmd == "END" ||
		   cmd == "YXHASHCLEAR" || cmd == "YXSHOWHASHUSAGE" || cmd == "YXSHOWFORBID" || cmd == "YXSTOP" ||
		   cmd == "SWAP2BOARD";
}

PiskvorkSession::PiskvorkSession(LineEmitter emitLine) : PiskvorkSession(std::move(emitLine), Config{}) {}

PiskvorkSession::PiskvorkSession(LineEmitter emitLine, Config config, Limits limits)
	: engine_(), emitLine_(std::move(emitLine)), config_(std::move(config)), limits_(limits) {
	attach_callbacks();
	apply_initial_config();
}

void PiskvorkSession::emit(const std::string& line) const {
	if (!emitLine_)
		return;
	std::lock_guard<std::mutex> lock(emitMutex_);
	emitLine_(line);
}

void PiskvorkSession::attach_callbacks() {
	engine_.set_on_update_no_moves([this](const InfoShort& info) {
		if (showDetail_ <= 0)
			return;
		std::ostringstream out;
		out << "MESSAGE depth " << info.depth << "-0 ev " << format_ev_value(info.score)
			<< " n 0 n/ms 0 tm 0 pv (NONE)";
		emit(out.str());
	});

	engine_.set_on_iter([](const InfoIteration&) {});

	engine_.set_on_update_full([this](const InfoFull& info) {
		if (showDetail_ <= 0 || info.multiPV > 1)
			return;
		std::ostringstream out;
		out << "MESSAGE depth " << info.depth << '-' << info.selDepth << " ev " << format_ev_value(info.score) << " n "
			<< format_nodes_compact(info.nodes) << " n/ms " << (info.nps / 1000) << " tm " << info.timeMs << " pv";
		if (info.pv.empty()) {
			out << " (NONE)";
		} else {
			for (Square sq : info.pv)
				out << ' ' << format_alg_square(sq);
		}
		emit(out.str());
	});

	engine_.set_on_bestmove([this](const std::vector<RootMove>& rootMoves) {
		if (!rootMoves.empty() && !rootMoves.front().pv.empty())
			lastBestMove_ = rootMoves.front().pv.front();
		else
			lastBestMove_ = Square::NONE;
	});
}

void PiskvorkSession::apply_initial_config() {
	if (config_.initialRule != Rule::Freestyle) {
		std::string err;
		engine_.set_rule(config_.initialRule, err);
	}
	if (config_.initialHashMb > 0) {
		const size_t mb = std::clamp(config_.initialHashMb, MIN_HASH_MB, limits_.maxHashMb);
		engine_.set_options("max_memory", mb * 1024ULL * 1024ULL);
	}
	if (config_.initialThreads > 0) {
		const size_t th = std::clamp(config_.initialThreads, size_t(1), limits_.maxThreads);
		engine_.set_options("Threads", th);
	}
}

bool PiskvorkSession::try_load_weights_from_dir(const std::filesystem::path& dir, Rule rule) {
	if (dir.empty())
		return false;
	std::error_code ec;
	if (!std::filesystem::is_directory(dir, ec))
		return false;

	std::string err;
	if (rule == Rule::Renju) {
		const auto blackPath = dir / "mix9svqrenju_bs15_black.bin.lz4";
		const auto whitePath = dir / "mix9svqrenju_bs15_white.bin.lz4";
		if (std::filesystem::is_regular_file(blackPath, ec) && std::filesystem::is_regular_file(whitePath, ec)) {
			if (engine_.load_nnue_pair(blackPath, whitePath, err)) {
				emit("MESSAGE Loaded Mix9SVQ NNUE (renju): " + blackPath.filename().string() + " + " +
					 whitePath.filename().string());
				return true;
			}
			emit("MESSAGE Failed to load Renju NNUE: " + err);
		}
		return false;
	}

	const char* fname = (rule == Rule::Standard) ? "mix9svqstandard_bs15.bin.lz4" : "mix9svqfreestyle_bsmix.bin.lz4";
	const auto weightPath = dir / fname;
	if (std::filesystem::is_regular_file(weightPath, ec)) {
		if (engine_.load_nnue(weightPath, err)) {
			emit("MESSAGE Loaded Mix9SVQ NNUE: " + weightPath.filename().string());
			return true;
		}
		emit("MESSAGE Failed to load NNUE: " + err);
	}
	return false;
}

void PiskvorkSession::ensure_nnue_loaded(bool forceReload) {
	const Rule curRule = engine_.rule();
	if (!forceReload && Nnue::enabled() && Nnue::supportsRule(curRule))
		return;
	if (!forceReload && nnueAttemptedForRule_ && nnueAttemptedRule_ == curRule)
		return;
	nnueAttemptedForRule_ = true;
	nnueAttemptedRule_ = curRule;

	std::string err;
	// 1. Explicit CLI / INFO overrides
	if (curRule == Rule::Renju) {
		const auto b = !config_.nnueBlackFile.empty() ? config_.nnueBlackFile : env_path("MOMOKU_NNUE_BLACK_WEIGHT");
		const auto w = !config_.nnueWhiteFile.empty() ? config_.nnueWhiteFile : env_path("MOMOKU_NNUE_WHITE_WEIGHT");
		if (!b.empty() && !w.empty()) {
			if (engine_.load_nnue_pair(b, w, err)) {
				emit("MESSAGE Loaded Mix9SVQ NNUE (renju): " + b.filename().string() + " + " + w.filename().string());
				return;
			}
			emit("MESSAGE Failed to load Renju NNUE: " + err);
		}
	} else {
		const auto p = !config_.nnueFile.empty() ? config_.nnueFile : env_path("MOMOKU_NNUE_WEIGHT");
		if (!p.empty()) {
			if (engine_.load_nnue(p, err)) {
				emit("MESSAGE Loaded Mix9SVQ NNUE: " + p.filename().string());
				return;
			}
			emit("MESSAGE Failed to load NNUE: " + err);
		}
	}

	// 2. Local directory discovery (MOMOKU_NNUE_DIR -> exeDir -> cwd)
	std::error_code ec;
	const auto cwd = std::filesystem::current_path(ec);
	const std::vector<std::filesystem::path> dirs = {
		env_path("MOMOKU_NNUE_DIR"),
		config_.exeDir,
		config_.exeDir.empty() ? std::filesystem::path{} : config_.exeDir / "weights",
		cwd,
		cwd.empty() ? std::filesystem::path{} : cwd / "weights",
	};
	for (const auto& d : dirs) {
		if (try_load_weights_from_dir(d, curRule))
			return;
	}
}

void PiskvorkSession::handle_start(int size) {
	engine_.stop();
	engine_.wait_for_search_finished();
	if (size != RULE_BOARD_SIZE) {
		emit("ERROR Unsupported board size (only 15x15 is supported)");
		return;
	}
	boardSize_ = size;
	started_ = true;
	moves_.clear();
	engine_.search_clear();
	ensure_nnue_loaded();
	emit("OK");
}

void PiskvorkSession::handle_restart() {
	engine_.stop();
	engine_.wait_for_search_finished();
	if (!started_) {
		boardSize_ = RULE_BOARD_SIZE;
		started_ = true;
	}
	moves_.clear();
	engine_.search_clear();
	ensure_nnue_loaded();
	emit("OK");
}

void PiskvorkSession::handle_begin() {
	if (!started_) {
		emit("ERROR Game not started");
		return;
	}
	if (!moves_.empty()) {
		emit("ERROR Board is not empty");
		return;
	}
	run_search_and_reply();
}

void PiskvorkSession::handle_turn(std::string_view arg) {
	if (!started_) {
		emit("ERROR Game not started");
		return;
	}
	Square sq = Square::NONE;
	if (!parse_xy(arg, boardSize_, sq)) {
		emit("ERROR Invalid coordinates");
		return;
	}
	if (is_occupied(moves_, sq)) {
		emit("ERROR Square is already occupied");
		return;
	}
	if (engine_.rule() == Rule::Renju && (moves_.size() % 2 == 0)) {
		Position pos(boardSize_, false, Rule::Renju);
		for (Square m : moves_)
			pos.make_move(m);
		if (pos.isForbidden(sq)) {
			emit("ERROR Forbidden move in Renju");
			return;
		}
	}
	moves_.push_back(sq);
	run_search_and_reply();
}

void PiskvorkSession::handle_takeback(std::string_view arg) {
	engine_.stop();
	engine_.wait_for_search_finished();
	if (!started_ || moves_.empty()) {
		emit("ERROR Board is empty");
		return;
	}
	Square sq = Square::NONE;
	if (!parse_xy(arg, boardSize_, sq) || moves_.back() != sq) {
		emit("ERROR Takeback square does not match last move");
		return;
	}
	moves_.pop_back();
	emit("OK");
}

void PiskvorkSession::handle_info(std::string_view args) {
	args = trim_sv(args);
	if (args.empty())
		return;
	size_t sp = 0;
	while (sp < args.size() && !std::isspace(static_cast<unsigned char>(args[sp])))
		++sp;
	const std::string key = to_upper_ascii(args.substr(0, sp));
	const std::string_view val = trim_sv(args.substr(sp));

	if (key == "TIMEOUT_TURN") {
		if (auto v = parse_int<int64_t>(val)) {
			timeoutTurnMs_ = std::max<int64_t>(0, *v);
			timeoutTurnSet_ = true;
		}
	} else if (key == "TIMEOUT_MATCH") {
		if (auto v = parse_int<int64_t>(val)) {
			timeoutMatchMs_ = std::max<int64_t>(0, *v);
			timeoutMatchSet_ = true;
		}
	} else if (key == "TIME_LEFT") {
		if (auto v = parse_int<int64_t>(val)) {
			timeLeftMs_ = *v;
			timeLeftSet_ = true;
		}
	} else if (key == "TIME_INCREMENT") {
		if (auto v = parse_int<int64_t>(val))
			timeIncrementMs_ = std::max<int64_t>(0, *v);
	} else if (key == "MAX_MEMORY") {
		if (auto v = parse_int<int64_t>(val)) {
			size_t mb = 256;
			if (*v > 0) {
				const size_t totalMb = static_cast<size_t>(*v / (1024LL * 1024LL));
				// Reserve ~16 MiB for process/NNUE weights when budget allows so RSS stays within MAX_MEMORY.
				mb = totalMb >= 32 ? (totalMb - 16) : totalMb;
			}
			mb = std::clamp(mb, MIN_HASH_MB, limits_.maxHashMb);
			engine_.set_options("max_memory", mb * 1024ULL * 1024ULL);
		}
	} else if (key == "HASH_SIZE") {
		// Yixin-Board extension: TT size directly in KiB.
		if (auto v = parse_int<int64_t>(val); v && *v > 0) {
			const size_t mb = std::clamp(static_cast<size_t>(*v / 1024LL), MIN_HASH_MB, limits_.maxHashMb);
			engine_.set_options("max_memory", mb * 1024ULL * 1024ULL);
		}
	} else if (key == "THREAD_NUM") {
		if (auto v = parse_int<int64_t>(val); v && *v >= 1) {
			const size_t th = std::clamp(static_cast<size_t>(*v), size_t(1), limits_.maxThreads);
			engine_.set_options("Threads", th);
		}
	} else if (key == "RULE") {
		if (auto v = parse_int<int>(val)) {
			Rule target = Rule::Freestyle;
			if (*v == 1)
				target = Rule::Standard;
			else if (*v == 2 || *v == 4)
				target = Rule::Renju;
			else
				target = Rule::Freestyle;
			if (target != engine_.rule()) {
				std::string err;
				engine_.set_rule(target, err);
				moves_.clear();
				engine_.search_clear();
				nnueAttemptedForRule_ = false;
				if (started_)
					ensure_nnue_loaded();
			}
		}
	} else if (key == "MAX_DEPTH") {
		if (auto v = parse_int<int>(val))
			maxDepth_ = std::clamp(*v, 0, MAX_PLY - 1);
	} else if (key == "MAX_NODE") {
		if (auto v = parse_int<uint64_t>(val))
			maxNodes_ = static_cast<size_t>(*v);
	} else if (key == "SHOW_DETAIL") {
		if (auto v = parse_int<int>(val))
			showDetail_ = std::clamp(*v, 0, 3);
	} else if (key == "NNUE_FILE") {
		if (!val.empty()) {
			config_.nnueFile = std::filesystem::path(std::string(val));
			nnueAttemptedForRule_ = false;
			if (started_ && engine_.rule() != Rule::Renju)
				ensure_nnue_loaded(/*forceReload=*/true);
		}
	} else if (key == "NNUE_BLACK_FILE") {
		if (!val.empty()) {
			config_.nnueBlackFile = std::filesystem::path(std::string(val));
			nnueAttemptedForRule_ = false;
			const auto w =
				!config_.nnueWhiteFile.empty() ? config_.nnueWhiteFile : env_path("MOMOKU_NNUE_WHITE_WEIGHT");
			if (started_ && engine_.rule() == Rule::Renju && !w.empty())
				ensure_nnue_loaded(/*forceReload=*/true);
		}
	} else if (key == "NNUE_WHITE_FILE") {
		if (!val.empty()) {
			config_.nnueWhiteFile = std::filesystem::path(std::string(val));
			nnueAttemptedForRule_ = false;
			const auto b =
				!config_.nnueBlackFile.empty() ? config_.nnueBlackFile : env_path("MOMOKU_NNUE_BLACK_WEIGHT");
			if (started_ && engine_.rule() == Rule::Renju && !b.empty())
				ensure_nnue_loaded(/*forceReload=*/true);
		}
	}
	// Standard Piskvork/Yixin no-op INFO keys (GAME_TYPE, FOLDER, PONDERING, EVALUATE,
	// CAUTION_FACTOR, THREAD_SPLIT_DEPTH, CHECKMATE, NBESTSYM, VCTHREAD, USEDATABASE, SWAPABLE)
	// are accepted silently per protocol.
}

void PiskvorkSession::handle_show_forbid() const {
	std::ostringstream out;
	out << "FORBID ";
	if (started_ && engine_.rule() == Rule::Renju && (moves_.size() % 2 == 0)) {
		Position pos(boardSize_, false, Rule::Renju);
		for (Square m : moves_)
			pos.make_move(m);
		for (int x = 0; x < boardSize_; ++x) {
			for (int y = 0; y < boardSize_; ++y) {
				const Square sq(x, y);
				if (pos[sq] == Empty && pos.isForbidden(sq))
					out << std::setfill('0') << std::setw(2) << x << std::setw(2) << y;
			}
		}
	}
	out << '.';
	emit(out.str());
}

void PiskvorkSession::handle_board_line(std::string_view trimmed) {
	if (to_upper_ascii(trimmed) == "DONE") {
		finalize_board();
		return;
	}
	if (boardHadError_)
		return;

	const size_t c1 = trimmed.find(',');
	if (c1 == std::string_view::npos) {
		boardHadError_ = true;
		return;
	}
	const size_t c2 = trimmed.find(',', c1 + 1);
	if (c2 == std::string_view::npos || trimmed.find(',', c2 + 1) != std::string_view::npos) {
		boardHadError_ = true;
		return;
	}
	auto x = parse_int<int>(trimmed.substr(0, c1));
	auto y = parse_int<int>(trimmed.substr(c1 + 1, c2 - c1 - 1));
	auto field = parse_int<int>(trimmed.substr(c2 + 1));
	if (!x || !y || !field || *x < 0 || *x >= boardSize_ || *y < 0 || *y >= boardSize_ ||
		(*field != 1 && *field != 2)) {
		boardHadError_ = true;
		return;
	}
	pendingBoard_.push_back({Square(*x, *y), *field});
}

void PiskvorkSession::finalize_board() {
	readingBoard_ = false;
	const bool doThink = boardThinkOnDone_;
	boardThinkOnDone_ = false;

	if (!started_) {
		pendingBoard_.clear();
		boardHadError_ = false;
		emit("ERROR Game not started");
		return;
	}
	if (boardHadError_) {
		pendingBoard_.clear();
		boardHadError_ = false;
		emit("ERROR Invalid BOARD entry");
		return;
	}

	// Build strictly alternating Black/White move sequence.
	// Piskvork convention: field 1 = engine's own stones, field 2 = opponent's stones.
	// In BOARD (doThink == true), it is always field 1 (engine)'s turn after DONE:
	//   - count(f1) == count(f2)     -> field 1 moved first (Black), field 2 is White.
	//   - count(f2) == count(f1) + 1 -> field 2 moved first (Black), field 1 is White.
	// In YXBOARD (doThink == false), arbitrary balanced positions (|f1 - f2| <= 1) are allowed.
	std::vector<Square> f1;
	std::vector<Square> f2;
	f1.reserve(pendingBoard_.size());
	f2.reserve(pendingBoard_.size());
	for (const auto& e : pendingBoard_) {
		if (e.field == 1)
			f1.push_back(e.sq);
		else
			f2.push_back(e.sq);
	}

	const bool balanced = doThink
							  ? (f1.size() == f2.size() || f2.size() == f1.size() + 1)
							  : (f1.size() == f2.size() || f1.size() == f2.size() + 1 || f2.size() == f1.size() + 1);
	if (!balanced) {
		pendingBoard_.clear();
		emit("ERROR Unbalanced BOARD stone counts");
		return;
	}

	int firstField = 1;
	if (f2.size() > f1.size())
		firstField = 2;
	else if (f1.size() > f2.size())
		firstField = 1;
	else if (!doThink && !pendingBoard_.empty())
		firstField = pendingBoard_.front().field;

	bool validAlternating = true;
	for (size_t i = 0; i < pendingBoard_.size(); ++i) {
		const int expected = (i % 2 == 0) ? firstField : (3 - firstField);
		if (pendingBoard_[i].field != expected) {
			validAlternating = false;
			break;
		}
	}

	std::vector<Square> ordered;
	ordered.reserve(pendingBoard_.size());
	if (validAlternating) {
		for (const auto& e : pendingBoard_)
			ordered.push_back(e.sq);
	} else {
		const auto& first = (firstField == 2) ? f2 : f1;
		const auto& second = (firstField == 2) ? f1 : f2;
		for (size_t i = 0; i < first.size(); ++i) {
			ordered.push_back(first[i]);
			if (i < second.size())
				ordered.push_back(second[i]);
		}
	}
	pendingBoard_.clear();

	// Reject duplicate squares
	for (size_t i = 0; i < ordered.size(); ++i) {
		for (size_t j = i + 1; j < ordered.size(); ++j) {
			if (ordered[i] == ordered[j]) {
				emit("ERROR Duplicate square in BOARD");
				return;
			}
		}
	}

	moves_ = std::move(ordered);
	if (doThink)
		run_search_and_reply();
}

void PiskvorkSession::run_search_and_reply() {
	engine_.stop();
	engine_.wait_for_search_finished();
	ensure_nnue_loaded();

	// Configure time / node / depth budgets cleanly.
	const bool matchLimited = !timeoutMatchSet_ || timeoutMatchMs_ > 0;
	const int64_t effectiveTimeLeft =
		timeLeftSet_ ? timeLeftMs_ : (timeoutMatchSet_ && timeoutMatchMs_ > 0 ? timeoutMatchMs_ : UNLIMITED_TIME_LEFT);
	const bool hasMatchClock = matchLimited && effectiveTimeLeft < UNLIMITED_TIME_LEFT;

	if (hasMatchClock) {
		const size_t clk = static_cast<size_t>(std::max<int64_t>(1, effectiveTimeLeft));
		const size_t inc = static_cast<size_t>(std::max<int64_t>(0, timeIncrementMs_));
		engine_.set_options("clock_p1", clk);
		engine_.set_options("clock_p2", clk);
		engine_.set_options("inc_p1", inc);
		engine_.set_options("inc_p2", inc);
		// If timeout_turn is a tighter per-move cap than remaining match time, enforce both;
		// otherwise keep timeout_turn=0 so full game-clock mode (singleForcedMove, singularRootStop) applies.
		if (timeoutTurnSet_ && timeoutTurnMs_ > 0 && timeoutTurnMs_ < effectiveTimeLeft)
			engine_.set_options("timeout_turn", static_cast<size_t>(timeoutTurnMs_));
		else
			engine_.set_options("timeout_turn", 0);
	} else {
		engine_.set_options("clock_p1", 0);
		engine_.set_options("clock_p2", 0);
		engine_.set_options("inc_p1", 0);
		engine_.set_options("inc_p2", 0);
		if (timeoutTurnSet_ && timeoutTurnMs_ > 0) {
			engine_.set_options("timeout_turn", static_cast<size_t>(timeoutTurnMs_));
		} else if (timeoutTurnSet_ && timeoutTurnMs_ == 0 && maxNodes_ == 0 && maxDepth_ == 0) {
			// Piskvork: timeout_turn=0 without match/node/depth limits means "play as fast as possible".
			engine_.set_options("timeout_turn", 50);
		} else if (maxNodes_ == 0 && maxDepth_ == 0) {
			engine_.set_options("timeout_turn", static_cast<size_t>(std::max<int64_t>(100, timeoutTurnMs_)));
		} else {
			engine_.set_options("timeout_turn", 0);
		}
	}

	engine_.set_options("nodes_limit", maxNodes_);
	engine_.set_options("depth_limit", static_cast<size_t>(maxDepth_));
	engine_.set_options("MultiPV", 1);
	engine_.set_options("swap1", 0);
	engine_.set_options("swapable", 0);

	lastBestMove_ = Square::NONE;
	const auto t0 = std::chrono::steady_clock::now();
	engine_.go(boardSize_, moves_);
	engine_.wait_for_search_finished();
	const int64_t elapsedMs =
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
	if (hasMatchClock) {
		timeLeftMs_ = std::max<int64_t>(0, effectiveTimeLeft - elapsedMs + timeIncrementMs_);
		timeLeftSet_ = true;
	}

	if (lastBestMove_ == Square::NONE) {
		emit("ERROR No legal moves");
		return;
	}
	moves_.push_back(lastBestMove_);
	emit(lastBestMove_.gomocupMove());
}

bool PiskvorkSession::handle_line(std::string_view rawLine) {
	const std::string_view trimmed = trim_sv(rawLine);
	if (trimmed.empty())
		return true;

	if (readingBoard_) {
		handle_board_line(trimmed);
		return true;
	}

	size_t sp = 0;
	while (sp < trimmed.size() && !std::isspace(static_cast<unsigned char>(trimmed[sp])))
		++sp;
	const std::string cmd = to_upper_ascii(trimmed.substr(0, sp));
	const std::string_view rest = trim_sv(trimmed.substr(sp));

	if (cmd == "END") {
		engine_.stop();
		engine_.wait_for_search_finished();
		return false;
	}
	if (cmd == "ABOUT") {
		emit("name=\"Momoku\", version=\"" MOMOKU_VERSION
			 "\", author=\"Momoku contributors\", country=\"CN\", www=\"https://github.com/mglyn/momoku\"");
		return true;
	}
	if (cmd == "START") {
		auto sz = parse_int<int>(rest);
		handle_start(sz ? *sz : -1);
		return true;
	}
	if (cmd == "RECTSTART") {
		const size_t comma = rest.find(',');
		if (comma != std::string_view::npos) {
			auto w = parse_int<int>(rest.substr(0, comma));
			auto h = parse_int<int>(rest.substr(comma + 1));
			if (w && h && *w == RULE_BOARD_SIZE && *h == RULE_BOARD_SIZE) {
				handle_start(*w);
				return true;
			}
		}
		emit("ERROR Rectangular board is not supported");
		return true;
	}
	if (cmd == "RESTART") {
		handle_restart();
		return true;
	}
	if (cmd == "BEGIN") {
		handle_begin();
		return true;
	}
	if (cmd == "TURN") {
		handle_turn(rest);
		return true;
	}
	if (cmd == "TAKEBACK") {
		handle_takeback(rest);
		return true;
	}
	if (cmd == "BOARD" || cmd == "YXBOARD") {
		readingBoard_ = true;
		boardThinkOnDone_ = (cmd == "BOARD");
		boardHadError_ = false;
		pendingBoard_.clear();
		return true;
	}
	if (cmd == "INFO") {
		handle_info(rest);
		return true;
	}
	if (cmd == "YXHASHCLEAR") {
		engine_.stop();
		engine_.wait_for_search_finished();
		engine_.search_clear();
		emit("MESSAGE Transposition table cleared.");
		return true;
	}
	if (cmd == "YXSHOWHASHUSAGE") {
		emit("MESSAGE Transposition table size: " + std::to_string(engine_.hash_size_mb()) + " MB");
		return true;
	}
	if (cmd == "YXSHOWFORBID") {
		handle_show_forbid();
		return true;
	}
	if (cmd == "YXSTOP" || cmd == "STOP") {
		engine_.stop();
		engine_.wait_for_search_finished();
		return true;
	}

	emit("UNKNOWN Unsupported command: " + std::string(trimmed));
	return true;
}
