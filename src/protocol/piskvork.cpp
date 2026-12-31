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
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef MOMOKU_VERSION
#define MOMOKU_VERSION "0.0.9"
#endif

namespace {

constexpr size_t MEBIBYTE = 1024ULL * 1024ULL;
constexpr size_t MIN_HASH_MB = 16;
constexpr size_t DEFAULT_PISKVORK_MEMORY_MB = 350;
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

std::vector<std::string_view> split_ws(std::string_view s) {
	std::vector<std::string_view> tokens;
	size_t i = 0;
	while (i < s.size()) {
		while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i])))
			++i;
		if (i >= s.size())
			break;
		const size_t start = i;
		while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i])))
			++i;
		tokens.push_back(s.substr(start, i - start));
	}
	return tokens;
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

bool is_internal_token(const std::filesystem::path& p) {
	const std::string s = p.string();
	return s == "<internal>" || s == "default";
}

bool is_occupied(const std::vector<Square>& moves, Square sq) {
	return std::find(moves.begin(), moves.end(), sq) != moves.end();
}

} // namespace

size_t PiskvorkSession::initial_hash_bytes(const Config& config, const Limits& limits) {
	// Start at the minimum 16 MiB TT unless --hash was passed explicitly so
	// hosts that immediately send INFO MAX_MEMORY (e.g. 64 MiB) never see an
	// upfront 300 MiB working-set spike on startup.
	const size_t mb =
		(config.initialHashMb > 0) ? std::clamp(config.initialHashMb, MIN_HASH_MB, limits.maxHashMb) : MIN_HASH_MB;
	return mb * MEBIBYTE;
}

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
	: engine_(initial_hash_bytes(config, limits)), emitLine_(std::move(emitLine)), config_(std::move(config)),
	  limits_(limits) {
	attach_callbacks();
	apply_initial_config();
}

PiskvorkSession::~PiskvorkSession() {
	// On normal EOF (without END), let any in-flight search finish cleanly so
	// its best move is emitted and no worker callback outlives `this`.
	engine_.wait_for_search_finished();
}

void PiskvorkSession::emit(const std::string& line) const {
	if (!emitLine_)
		return;
	std::lock_guard<std::mutex> lock(emitMutex_);
	emitLine_(line);
}

size_t PiskvorkSession::reserved_memory_mb() const {
	// Reserve realistic headroom for process image, per-thread search stacks/histories,
	// per-thread dual-perspective NNUE Evaluators (~6.5 MiB for 2x Accumulator),
	// the root-search NNUE policy cache (~1 MiB shared across all workers),
	// and shared Mix9SVQ weights (codebook 16 MiB + mapping_index 1.69 MiB + FC layers:
	// ~22 MiB single network, ~40 MiB dual Renju pair).
	const size_t threads = std::max<size_t>(1, static_cast<size_t>(engine_.get_options()["Threads"]));
	const size_t perThreadMb = explicitClassical_ ? 4 : 8;
	const size_t baseAndThreadsMb = 12 + perThreadMb * threads;
	size_t nnueMb = 0;
	if (!explicitClassical_) {
		const bool dualNetwork = (engine_.rule() == Rule::Renju);
		nnueMb = (dualNetwork ? 40 : 22) + 2;
	}
	return baseAndThreadsMb + nnueMb;
}

void PiskvorkSession::apply_memory_limit() {
	engine_.wait_for_search_finished();
	const size_t reservedMb = reserved_memory_mb();
	size_t targetMb = MIN_HASH_MB;

	if (maxMemoryBudgetBytes_ > 0) {
		const size_t totalMb = maxMemoryBudgetBytes_ / MEBIBYTE;
		const size_t maxAllowedTtMb = (totalMb > reservedMb) ? (totalMb - reservedMb) : MIN_HASH_MB;
		targetMb = (requestedHashMb_ > 0) ? std::min(requestedHashMb_, maxAllowedTtMb) : maxAllowedTtMb;
	} else if (requestedHashMb_ > 0) {
		targetMb = requestedHashMb_;
	} else {
		targetMb = (DEFAULT_PISKVORK_MEMORY_MB > reservedMb) ? (DEFAULT_PISKVORK_MEMORY_MB - reservedMb) : MIN_HASH_MB;
	}

	targetMb = std::clamp(targetMb, MIN_HASH_MB, limits_.maxHashMb);
	if (engine_.hash_size_mb() != targetMb)
		engine_.set_options("max_memory", targetMb * MEBIBYTE);
}

void PiskvorkSession::attach_callbacks() {
	engine_.set_on_update_no_moves([this](const InfoShort& info) {
		if (showDetail_.load(std::memory_order_relaxed) <= 0)
			return;
		std::ostringstream out;
		out << "MESSAGE depth " << info.depth << "-0 ev " << format_ev_value(info.score)
			<< " n 0 n/ms 0 tm 0 pv (NONE)";
		emit(out.str());
	});

	engine_.set_on_iter([](const InfoIteration&) {});

	engine_.set_on_update_full([this](const InfoFull& info) {
		if (showDetail_.load(std::memory_order_relaxed) <= 0 || info.multiPV > 1)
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
		const Square bestMove =
			(!rootMoves.empty() && !rootMoves.front().pv.empty()) ? rootMoves.front().pv.front() : Square::NONE;
		const auto finishedAt = std::chrono::steady_clock::now();
		std::string reply;
		{
			std::lock_guard<std::mutex> lock(stateMutex_);
			if (activeSearchHasMatchClock_) {
				const int64_t elapsedMs =
					std::chrono::duration_cast<std::chrono::milliseconds>(finishedAt - activeSearchStartTime_).count();
				timeLeftMs_ =
					std::max<int64_t>(0, activeSearchEffectiveTimeLeft_ - elapsedMs + activeSearchTimeIncrement_);
				timeLeftSet_ = true;
				timeLeftConsumed_ = true;
			}
			if (!suppressBestMove_.load(std::memory_order_acquire)) {
				if (bestMove == Square::NONE) {
					reply = "ERROR No legal moves";
				} else {
					moves_.push_back(bestMove);
					reply = bestMove.gomocupMove();
				}
			}
		}
		if (!reply.empty())
			emit(reply);
	});
}

void PiskvorkSession::apply_initial_config() {
	if (config_.initialRule != Rule::Freestyle) {
		std::string err;
		engine_.set_rule(config_.initialRule, err);
	}
	if (config_.initialHashMb > 0) {
		requestedHashMb_ = std::clamp(config_.initialHashMb, MIN_HASH_MB, limits_.maxHashMb);
		memoryConfigured_ = true;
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
				explicitClassical_ = false;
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
			explicitClassical_ = false;
			emit("MESSAGE Loaded Mix9SVQ NNUE: " + weightPath.filename().string());
			return true;
		}
		emit("MESSAGE Failed to load NNUE: " + err);
	}
	return false;
}

bool PiskvorkSession::ensure_nnue_loaded(bool forceReload, std::string& errorOut) {
	errorOut.clear();
	const Rule curRule = engine_.rule();
	if (!forceReload && nnueAttemptedForRule_ && nnueAttemptedRule_ == curRule) {
		if (!lastNnueOk_) {
			errorOut = lastNnueError_;
			return false;
		}
		return true;
	}

	nnueAttemptedForRule_ = true;
	nnueAttemptedRule_ = curRule;
	lastNnueOk_ = true;
	lastNnueError_.clear();

	auto failExplicit = [&](std::string msg) {
		lastNnueOk_ = false;
		lastNnueError_ = std::move(msg);
		errorOut = lastNnueError_;
		return false;
	};

	std::string err;
	// 1. Explicit CLI / INFO / environment overrides (fail closed — never fall back silently).
	if (!config_.nnueFile.empty() && is_internal_token(config_.nnueFile)) {
		if (!engine_.load_nnue(config_.nnueFile, err))
			return failExplicit("Failed to switch to classical evaluation: " + err);
		explicitClassical_ = true;
		emit("MESSAGE Using classical evaluation (<internal>)");
		return true;
	}
	if (curRule == Rule::Renju) {
		if (!config_.nnueFile.empty()) {
			if (!engine_.load_nnue(config_.nnueFile, err))
				return failExplicit("Failed to load Renju NNUE: " + err);
			explicitClassical_ = false;
			emit("MESSAGE Loaded Mix9SVQ NNUE: " + config_.nnueFile.filename().string());
			return true;
		}
		const auto b = !config_.nnueBlackFile.empty() ? config_.nnueBlackFile : env_path("MOMOKU_NNUE_BLACK_WEIGHT");
		const auto w = !config_.nnueWhiteFile.empty() ? config_.nnueWhiteFile : env_path("MOMOKU_NNUE_WHITE_WEIGHT");
		if (!b.empty() || !w.empty()) {
			if (b.empty() || w.empty()) {
				return failExplicit(
					"Incomplete Renju NNUE config: both black and white weight paths must be specified");
			}
			if (is_internal_token(b) && is_internal_token(w)) {
				if (!engine_.load_nnue_pair(b, w, err))
					return failExplicit("Failed to switch to classical evaluation: " + err);
				explicitClassical_ = true;
				emit("MESSAGE Using classical evaluation (<internal>)");
				return true;
			}
			if (is_internal_token(b) || is_internal_token(w)) {
				return failExplicit(
					"Invalid Renju NNUE config: specify both weight files or <internal> for both sides");
			}
			if (!engine_.load_nnue_pair(b, w, err))
				return failExplicit("Failed to load Renju NNUE: " + err);
			explicitClassical_ = false;
			emit("MESSAGE Loaded Mix9SVQ NNUE (renju): " + b.filename().string() + " + " + w.filename().string());
			return true;
		}
	} else {
		const auto p = !config_.nnueFile.empty() ? config_.nnueFile : env_path("MOMOKU_NNUE_WEIGHT");
		if (!p.empty()) {
			if (is_internal_token(p)) {
				if (!engine_.load_nnue(p, err))
					return failExplicit("Failed to switch to classical evaluation: " + err);
				explicitClassical_ = true;
				emit("MESSAGE Using classical evaluation (<internal>)");
				return true;
			}
			if (!engine_.load_nnue(p, err))
				return failExplicit("Failed to load NNUE: " + err);
			explicitClassical_ = false;
			emit("MESSAGE Loaded Mix9SVQ NNUE: " + p.filename().string());
			return true;
		}
	}

	if (explicitClassical_)
		return true;
	if (!forceReload && Nnue::enabled() && Nnue::supportsRule(curRule))
		return true;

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
			return true;
	}
	return true;
}

void PiskvorkSession::cancel_active_search() {
	suppressBestMove_.store(true, std::memory_order_release);
	engine_.stop();
	engine_.wait_for_search_finished();
	suppressBestMove_.store(false, std::memory_order_release);
}

void PiskvorkSession::handle_start(int width, int height) {
	cancel_active_search();
	if (width != RULE_BOARD_SIZE || height != RULE_BOARD_SIZE) {
		emit("ERROR Unsupported board size (only 15x15 is supported)");
		return;
	}
	std::string nnueErr;
	if (!ensure_nnue_loaded(/*forceReload=*/false, nnueErr)) {
		started_ = false;
		emit("ERROR " + nnueErr);
		return;
	}
	// Keep the initial 16 MiB TT until explicit memory config arrives (c-gomoku-cli
	// sends INFO MAX_MEMORY after START -> OK) or until the first search starts.
	if (memoryConfigured_)
		apply_memory_limit();
	{
		std::lock_guard<std::mutex> lock(stateMutex_);
		boardSize_ = width;
		started_ = true;
		moves_.clear();
		if (timeLeftConsumed_) {
			timeLeftSet_ = false;
			timeLeftConsumed_ = false;
		}
	}
	engine_.search_clear();
	emit("OK");
}

void PiskvorkSession::handle_restart() {
	cancel_active_search();
	std::string nnueErr;
	if (!ensure_nnue_loaded(/*forceReload=*/false, nnueErr)) {
		started_ = false;
		emit("ERROR " + nnueErr);
		return;
	}
	if (memoryConfigured_)
		apply_memory_limit();
	{
		std::lock_guard<std::mutex> lock(stateMutex_);
		if (!started_) {
			boardSize_ = RULE_BOARD_SIZE;
			started_ = true;
		}
		moves_.clear();
		if (timeLeftConsumed_) {
			timeLeftSet_ = false;
			timeLeftConsumed_ = false;
		}
	}
	engine_.search_clear();
	emit("OK");
}

void PiskvorkSession::handle_begin() {
	engine_.wait_for_search_finished();
	{
		std::lock_guard<std::mutex> lock(stateMutex_);
		if (!started_) {
			emit("ERROR Game not started");
			return;
		}
		if (!moves_.empty()) {
			emit("ERROR Board is not empty");
			return;
		}
	}
	start_search_async();
}

void PiskvorkSession::handle_turn(std::string_view arg) {
	engine_.wait_for_search_finished();
	std::string nnueErr;
	if (!ensure_nnue_loaded(/*forceReload=*/false, nnueErr)) {
		emit("ERROR " + nnueErr);
		return;
	}
	{
		std::lock_guard<std::mutex> lock(stateMutex_);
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
	}
	start_search_async();
}

void PiskvorkSession::handle_takeback(std::string_view arg) {
	engine_.wait_for_search_finished();
	std::lock_guard<std::mutex> lock(stateMutex_);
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

	if (key == "SHOW_DETAIL") {
		if (auto v = parse_int<int>(val))
			showDetail_.store(std::clamp(*v, 0, 3), std::memory_order_relaxed);
		return;
	}

	if (key == "TIMEOUT_TURN") {
		if (auto v = parse_int<int64_t>(val)) {
			std::lock_guard<std::mutex> lock(stateMutex_);
			timeoutTurnMs_ = std::max<int64_t>(0, *v);
			timeoutTurnSet_ = true;
		}
	} else if (key == "TIMEOUT_MATCH") {
		if (auto v = parse_int<int64_t>(val)) {
			std::lock_guard<std::mutex> lock(stateMutex_);
			timeoutMatchMs_ = std::max<int64_t>(0, *v);
			timeoutMatchSet_ = true;
			if (timeLeftConsumed_) {
				timeLeftSet_ = false;
				timeLeftConsumed_ = false;
			}
		}
	} else if (key == "TIME_LEFT") {
		if (auto v = parse_int<int64_t>(val)) {
			std::lock_guard<std::mutex> lock(stateMutex_);
			timeLeftMs_ = *v;
			timeLeftSet_ = true;
			timeLeftConsumed_ = false;
		}
	} else if (key == "TIME_INCREMENT") {
		if (auto v = parse_int<int64_t>(val)) {
			std::lock_guard<std::mutex> lock(stateMutex_);
			timeIncrementMs_ = std::max<int64_t>(0, *v);
		}
	} else if (key == "MAX_DEPTH") {
		if (auto v = parse_int<int>(val)) {
			std::lock_guard<std::mutex> lock(stateMutex_);
			maxDepth_ = std::clamp(*v, 0, MAX_PLY - 1);
		}
	} else if (key == "MAX_NODE") {
		// Yixin-Board sends -1 (or ULLONG_MAX) to clear an earlier node limit.
		std::lock_guard<std::mutex> lock(stateMutex_);
		if (auto sv = parse_int<int64_t>(val); sv && *sv < 0) {
			maxNodes_ = 0;
		} else if (auto uv = parse_int<uint64_t>(val)) {
			maxNodes_ = (*uv == std::numeric_limits<uint64_t>::max()) ? 0 : static_cast<size_t>(*uv);
		}
	} else if (key == "MAX_MEMORY") {
		if (auto v = parse_int<int64_t>(val)) {
			engine_.wait_for_search_finished();
			maxMemoryBudgetBytes_ = (*v > 0) ? static_cast<size_t>(*v) : 0;
			memoryConfigured_ = true;
			apply_memory_limit();
		}
	} else if (key == "HASH_SIZE") {
		// Yixin-Board extension: TT size in KiB (still capped by MAX_MEMORY if set).
		if (auto v = parse_int<int64_t>(val); v && *v > 0) {
			engine_.wait_for_search_finished();
			requestedHashMb_ = std::clamp(static_cast<size_t>(*v / 1024LL), MIN_HASH_MB, limits_.maxHashMb);
			memoryConfigured_ = true;
			apply_memory_limit();
		}
	} else if (key == "THREAD_NUM") {
		if (auto v = parse_int<int64_t>(val); v && *v >= 1) {
			engine_.wait_for_search_finished();
			const size_t th = std::clamp(static_cast<size_t>(*v), size_t(1), limits_.maxThreads);
			engine_.set_options("Threads", th);
			if (memoryConfigured_)
				apply_memory_limit();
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
			engine_.wait_for_search_finished();
			if (target != engine_.rule()) {
				std::string err;
				engine_.set_rule(target, err);
				{
					std::lock_guard<std::mutex> lock(stateMutex_);
					moves_.clear();
				}
				engine_.search_clear();
				nnueAttemptedForRule_ = false;
				if (started_) {
					std::string nnueErr;
					if (!ensure_nnue_loaded(/*forceReload=*/false, nnueErr))
						emit("ERROR " + nnueErr);
				}
				if (memoryConfigured_)
					apply_memory_limit();
			}
		}
	} else if (key == "NNUE_FILE") {
		if (!val.empty()) {
			engine_.wait_for_search_finished();
			config_.nnueFile = std::filesystem::path(std::string(val));
			explicitClassical_ = is_internal_token(config_.nnueFile);
			nnueAttemptedForRule_ = false;
			if (started_) {
				std::string nnueErr;
				if (!ensure_nnue_loaded(/*forceReload=*/true, nnueErr))
					emit("ERROR " + nnueErr);
				if (memoryConfigured_)
					apply_memory_limit();
			}
		}
	} else if (key == "NNUE_BLACK_FILE") {
		if (!val.empty()) {
			engine_.wait_for_search_finished();
			config_.nnueBlackFile = std::filesystem::path(std::string(val));
			if (!is_internal_token(config_.nnueBlackFile))
				explicitClassical_ = false;
			nnueAttemptedForRule_ = false;
			const auto w =
				!config_.nnueWhiteFile.empty() ? config_.nnueWhiteFile : env_path("MOMOKU_NNUE_WHITE_WEIGHT");
			if (started_ && engine_.rule() == Rule::Renju && !w.empty()) {
				std::string nnueErr;
				if (!ensure_nnue_loaded(/*forceReload=*/true, nnueErr))
					emit("ERROR " + nnueErr);
				if (memoryConfigured_)
					apply_memory_limit();
			}
		}
	} else if (key == "NNUE_WHITE_FILE") {
		if (!val.empty()) {
			engine_.wait_for_search_finished();
			config_.nnueWhiteFile = std::filesystem::path(std::string(val));
			if (!is_internal_token(config_.nnueWhiteFile))
				explicitClassical_ = false;
			nnueAttemptedForRule_ = false;
			const auto b =
				!config_.nnueBlackFile.empty() ? config_.nnueBlackFile : env_path("MOMOKU_NNUE_BLACK_WEIGHT");
			if (started_ && engine_.rule() == Rule::Renju && !b.empty()) {
				std::string nnueErr;
				if (!ensure_nnue_loaded(/*forceReload=*/true, nnueErr))
					emit("ERROR " + nnueErr);
				if (memoryConfigured_)
					apply_memory_limit();
			}
		}
	}
	// Standard Piskvork/Yixin no-op INFO keys (GAME_TYPE, FOLDER, PONDERING, EVALUATE,
	// CAUTION_FACTOR, THREAD_SPLIT_DEPTH, CHECKMATE, NBESTSYM, VCTHREAD, USEDATABASE, SWAPABLE)
	// are accepted silently per protocol.
}

void PiskvorkSession::handle_show_forbid() const {
	std::vector<Square> snapshot;
	bool isStarted = false;
	int bSize = RULE_BOARD_SIZE;
	{
		std::lock_guard<std::mutex> lock(stateMutex_);
		snapshot = moves_;
		isStarted = started_;
		bSize = boardSize_;
	}
	std::ostringstream out;
	out << "FORBID ";
	if (isStarted && engine_.rule() == Rule::Renju && (snapshot.size() % 2 == 0)) {
		Position pos(bSize, false, Rule::Renju);
		for (Square m : snapshot)
			pos.make_move(m);
		for (int x = 0; x < bSize; ++x) {
			for (int y = 0; y < bSize; ++y) {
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

	engine_.wait_for_search_finished();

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

	{
		std::lock_guard<std::mutex> lock(stateMutex_);
		moves_ = std::move(ordered);
	}
	if (doThink)
		start_search_async();
}

void PiskvorkSession::start_search_async() {
	engine_.wait_for_search_finished();
	std::string nnueErr;
	if (!ensure_nnue_loaded(/*forceReload=*/false, nnueErr)) {
		emit("ERROR " + nnueErr);
		return;
	}
	if (!memoryConfigured_) {
		apply_memory_limit();
		memoryConfigured_ = true;
	}

	int64_t effectiveTimeLeft = UNLIMITED_TIME_LEFT;
	bool hasMatchClock = false;
	int64_t turnMs = 0;
	bool turnSet = false;
	int64_t incMs = 0;
	size_t nodeLim = 0;
	int depthLim = 0;
	std::vector<Square> snapshot;
	int bSize = RULE_BOARD_SIZE;
	{
		std::lock_guard<std::mutex> lock(stateMutex_);
		const bool matchLimited = !timeoutMatchSet_ || timeoutMatchMs_ > 0;
		effectiveTimeLeft = timeLeftSet_
								? timeLeftMs_
								: (timeoutMatchSet_ && timeoutMatchMs_ > 0 ? timeoutMatchMs_ : UNLIMITED_TIME_LEFT);
		hasMatchClock = matchLimited && effectiveTimeLeft < UNLIMITED_TIME_LEFT;
		turnMs = timeoutTurnMs_;
		turnSet = timeoutTurnSet_;
		incMs = std::max<int64_t>(0, timeIncrementMs_);
		nodeLim = maxNodes_;
		depthLim = maxDepth_;
		activeSearchHasMatchClock_ = hasMatchClock;
		activeSearchEffectiveTimeLeft_ = effectiveTimeLeft;
		activeSearchTimeIncrement_ = incMs;
		activeSearchStartTime_ = std::chrono::steady_clock::now();
		snapshot = moves_;
		bSize = boardSize_;
	}

	if (hasMatchClock) {
		const size_t clk = static_cast<size_t>(std::max<int64_t>(1, effectiveTimeLeft));
		const size_t inc = static_cast<size_t>(incMs);
		engine_.set_options("clock_p1", clk);
		engine_.set_options("clock_p2", clk);
		engine_.set_options("inc_p1", inc);
		engine_.set_options("inc_p2", inc);
		// If timeout_turn is a tighter per-move cap than remaining match time, enforce both;
		// otherwise keep timeout_turn=0 so full game-clock mode (singleForcedMove, singularRootStop) applies.
		if (turnSet && turnMs > 0 && turnMs < effectiveTimeLeft)
			engine_.set_options("timeout_turn", static_cast<size_t>(turnMs));
		else
			engine_.set_options("timeout_turn", 0);
	} else {
		engine_.set_options("clock_p1", 0);
		engine_.set_options("clock_p2", 0);
		engine_.set_options("inc_p1", 0);
		engine_.set_options("inc_p2", 0);
		if (turnSet && turnMs > 0) {
			engine_.set_options("timeout_turn", static_cast<size_t>(turnMs));
		} else if (turnSet && turnMs == 0 && nodeLim == 0 && depthLim == 0) {
			// Piskvork: timeout_turn=0 without match/node/depth limits means "play as fast as possible".
			engine_.set_options("timeout_turn", 50);
		} else if (nodeLim == 0 && depthLim == 0) {
			engine_.set_options("timeout_turn", static_cast<size_t>(std::max<int64_t>(100, turnMs)));
		} else {
			engine_.set_options("timeout_turn", 0);
		}
	}

	engine_.set_options("nodes_limit", nodeLim);
	engine_.set_options("depth_limit", static_cast<size_t>(depthLim));
	engine_.set_options("MultiPV", 1);
	engine_.set_options("swap1", 0);
	engine_.set_options("swapable", 0);

	suppressBestMove_.store(false, std::memory_order_release);
	engine_.go(bSize, std::move(snapshot));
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
		cancel_active_search();
		return false;
	}
	if (cmd == "YXSTOP" || cmd == "STOP") {
		// Interrupt any running search immediately without blocking the protocol thread;
		// the search worker will emit its best move via on_bestmove.
		engine_.stop();
		return true;
	}
	if (cmd == "ABOUT") {
		emit("name=\"Momoku\", version=\"" MOMOKU_VERSION
			 "\", author=\"Momoku contributors\", country=\"CN\", www=\"https://github.com/mglyn/momoku\"");
		return true;
	}
	if (cmd == "START") {
		const auto tokens = split_ws(rest);
		if (tokens.size() == 1) {
			auto sz = parse_int<int>(tokens[0]);
			handle_start(sz ? *sz : -1, sz ? *sz : -1);
		} else if (tokens.size() == 2) {
			auto w = parse_int<int>(tokens[0]);
			auto h = parse_int<int>(tokens[1]);
			handle_start(w ? *w : -1, h ? *h : -1);
		} else {
			handle_start(-1, -1);
		}
		return true;
	}
	if (cmd == "RECTSTART") {
		const size_t comma = rest.find(',');
		if (comma != std::string_view::npos) {
			auto w = parse_int<int>(rest.substr(0, comma));
			auto h = parse_int<int>(rest.substr(comma + 1));
			if (w && h && *w == RULE_BOARD_SIZE && *h == RULE_BOARD_SIZE) {
				handle_start(*w, *h);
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
		engine_.wait_for_search_finished();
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
		engine_.wait_for_search_finished();
		handle_show_forbid();
		return true;
	}

	emit("UNKNOWN Unsupported command: " + std::string(trimmed));
	return true;
}
