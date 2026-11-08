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

#include <cctype>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int MIN_BOARD_SIZE = RULE_BOARD_SIZE;
constexpr int MAX_BOARD_SIZE = RULE_BOARD_SIZE;
constexpr size_t MEBIBYTE = 1024ULL * 1024ULL;
constexpr size_t MIN_HASH_MB = 16;
constexpr size_t MAX_HASH_MB = 8192;
constexpr size_t MAX_THREADS = 128;
constexpr size_t MAX_MULTIPV = 64;

void info_string(const std::string& message) {
	std::cout << "info string " << message << std::endl;
}

bool command_with_arguments(std::string_view line, std::string_view command) {
	return line == command || (line.starts_with(command) && line.size() > command.size() &&
							   std::isspace(static_cast<unsigned char>(line[command.size()])));
}

template <typename T> std::optional<T> parse_integer(std::string_view text) {
	T value{};
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	if (error != std::errc{} || end != text.data() + text.size())
		return std::nullopt;
	return value;
}

std::string format_move(Square square) {
	return square == Square::NONE ? "none" : square.gomocupMove();
}

bool parse_move_token(const std::string& token, Square& out, int boardSize) {
	const size_t comma = token.find(',');
	if (comma == std::string::npos || comma == 0 || comma + 1 >= token.size() ||
		token.find(',', comma + 1) != std::string::npos)
		return false;

	auto x = parse_integer<int>(std::string_view(token).substr(0, comma));
	auto y = parse_integer<int>(std::string_view(token).substr(comma + 1));
	if (!x || !y || *x < 0 || *x >= boardSize || *y < 0 || *y >= boardSize)
		return false;

	out = Square(*x, *y);
	return true;
}

bool parse_position(const std::string& line, int boardSize, std::vector<Square>& moves, std::string& error) {
	std::istringstream input(line);
	std::string command;
	std::string token;
	input >> command >> token;
	if (token != "startpos") {
		error = "position only supports 'position startpos [moves x,y ...]'";
		return false;
	}

	std::vector<bool> occupied(static_cast<size_t>(boardSize * boardSize), false);
	std::vector<Square> parsedMoves;
	if (!(input >> token)) {
		moves = std::move(parsedMoves);
		return true;
	}
	if (token != "moves") {
		error = "expected 'moves' after startpos";
		return false;
	}

	while (input >> token) {
		Square square;
		if (!parse_move_token(token, square, boardSize)) {
			error = "invalid move '" + token + "'";
			return false;
		}

		const size_t index = static_cast<size_t>(square.x() * boardSize + square.y());
		if (occupied[index]) {
			error = "duplicate move '" + token + "'";
			return false;
		}
		occupied[index] = true;
		parsedMoves.push_back(square);
	}

	moves = std::move(parsedMoves);
	return true;
}

bool parse_setoption(const std::string& line, std::string& name, std::string& value) {
	std::istringstream input(line);
	std::string token;
	input >> token >> token;
	if (token != "name")
		return false;

	name.clear();
	while (input >> token && token != "value") {
		if (!name.empty())
			name += ' ';
		name += token;
	}
	if (token != "value")
		return false;

	std::getline(input, value);
	const size_t first = value.find_first_not_of(" \t\r\n");
	if (first == std::string::npos)
		return false;
	const size_t last = value.find_last_not_of(" \t\r\n");
	value = value.substr(first, last - first + 1);

	return !name.empty();
}

bool set_option(Engine& engine, int& boardSize, const std::string& name, const std::string& value, std::string& error) {
	if (name == "NNUERazorScale" || name == "NNUEFutilityScale" || name == "NNUEMoveCountScale") {
		auto v = parse_integer<size_t>(value);
		return v && *v >= 50 && *v <= 250 && engine.set_options(name, *v);
	}
	if (name == "NNUEValueScale" || name == "NNUEPruning") {
		auto v = parse_integer<size_t>(value);
		if (!v || (name == "NNUEValueScale" ? (*v < 25 || *v > 400) : *v > 2))
			return false;
		return engine.set_options(name, *v);
	}
	if (name == "NNUEFile") {
		engine.wait_for_search_finished();
		if (boardSize != 15) {
			error = "Rapfi NNUE requires BoardSize 15";
			return false;
		}
		if (!Nnue::load(value, error))
			return false;
		engine.search_clear();
		return true;
	}
	if (name == "Threads") {
		auto threads = parse_integer<size_t>(value);
		return threads && *threads >= 1 && *threads <= MAX_THREADS && engine.set_options("Threads", *threads);
	}
	if (name == "Hash") {
		auto hashMb = parse_integer<size_t>(value);
		return hashMb && *hashMb >= MIN_HASH_MB && *hashMb <= MAX_HASH_MB &&
			   engine.set_options("max_memory", *hashMb * MEBIBYTE);
	}
	if (name == "MultiPV") {
		auto multiPv = parse_integer<size_t>(value);
		return multiPv && *multiPv >= 1 && *multiPv <= MAX_MULTIPV && engine.set_options("MultiPV", *multiPv);
	}
	if (name == "BoardSize") {
		auto size = parse_integer<int>(value);
		if (!size || *size < MIN_BOARD_SIZE || *size > MAX_BOARD_SIZE)
			return false;
		if (Nnue::enabled() && *size != 15) {
			error = "Rapfi NNUE requires BoardSize 15";
			return false;
		}
		boardSize = *size;
		return true;
	}
	if (name == "EvalFile" || name == "PolicyFile") {
		const Eval::WeightTableKind kind =
			name == "EvalFile" ? Eval::WeightTableKind::EmptyPoint : Eval::WeightTableKind::Policy;
		return engine.load_weight_table(kind, value, error);
	}
	error = "unsupported option or invalid value: " + name + "=" + value;
	return false;
}

struct GoLimits {
	std::optional<TimePoint> moveTime;
	std::optional<size_t> nodes;
};

bool parse_go(const std::string& line, GoLimits& limits, std::string& error) {
	std::istringstream input(line);
	std::string token;
	input >> token;
	while (input >> token) {
		if (token == "infinite") {
			limits.moveTime = TimePoint(0);
			continue;
		}
		if (token != "movetime" && token != "nodes") {
			error = "unsupported go argument '" + token + "'";
			return false;
		}

		std::string value;
		if (!(input >> value)) {
			error = "missing value after '" + token + "'";
			return false;
		}
		if (token == "movetime") {
			auto moveTime = parse_integer<TimePoint>(value);
			if (!moveTime || *moveTime <= 0) {
				error = "movetime must be a positive integer";
				return false;
			}
			limits.moveTime = *moveTime;
		} else {
			auto nodes = parse_integer<size_t>(value);
			if (!nodes || *nodes == 0) {
				error = "nodes must be a positive integer";
				return false;
			}
			limits.nodes = *nodes;
		}
	}
	return true;
}

void print_uci_options(const Engine& engine) {
	const Options& options = engine.get_options();
	std::cout << "id name momoku" << std::endl;
	std::cout << "id author momoku-team" << std::endl;
	std::cout << "option name Threads type spin default " << options["Threads"] << " min 1 max " << MAX_THREADS
			  << std::endl;
	std::cout << "option name Hash type spin default " << options["max_memory"] / MEBIBYTE << " min " << MIN_HASH_MB
			  << " max " << MAX_HASH_MB << std::endl;
	std::cout << "option name MultiPV type spin default " << options["MultiPV"] << " min 1 max " << MAX_MULTIPV
			  << std::endl;
	std::cout << "option name BoardSize type spin default 15 min " << MIN_BOARD_SIZE << " max " << MAX_BOARD_SIZE
			  << std::endl;
	std::cout << "option name NNUEValueScale type spin default 100 min 25 max 400" << std::endl;
	std::cout << "option name NNUEPruning type spin default 0 min 0 max 2" << std::endl;
	for (const char* name : {"NNUERazorScale", "NNUEFutilityScale", "NNUEMoveCountScale"})
		std::cout << "option name " << name << " type spin default 100 min 50 max 250" << std::endl;
	std::cout << "option name NNUEFile type string default <internal>" << std::endl;
	std::cout << "option name EvalFile type string default <internal>" << std::endl;
	std::cout << "option name PolicyFile type string default <internal>" << std::endl;
	std::cout << "uciok" << std::endl;
}

} // namespace

int main() {
	std::ios::sync_with_stdio(false);

	Engine engine;
	int boardSize = 15;
	std::vector<Square> moves;

	engine.set_on_update_no_moves([](const InfoShort& info) {
		std::cout << "info depth " << info.depth << " score cp " << info.score << std::endl;
	});

	engine.set_on_iter([](const InfoIteration&) {});

	engine.set_on_update_full([](const InfoFull& info) {
		std::cout << "info depth " << info.depth;
		if (info.selDepth)
			std::cout << " seldepth " << info.selDepth;
		std::cout << " score cp " << info.score << " nodes " << info.nodes << " nps " << info.nps << " time "
				  << info.timeMs << " pv";
		for (Square move : info.pv)
			std::cout << ' ' << format_move(move);
		std::cout << std::endl;
	});

	engine.set_on_bestmove([&engine](const std::vector<RootMove>& rootMoves) {
		std::cout << "info nodes " << engine.nodes_searched() << std::endl;
		if (rootMoves.empty() || rootMoves.front().pv.empty()) {
			std::cout << "bestmove none" << std::endl;
			return;
		}
		std::cout << "bestmove " << format_move(rootMoves.front().pv.front()) << std::endl;
	});

	std::string line;
	while (std::getline(std::cin, line)) {
		if (line == "uci") {
			print_uci_options(engine);
		} else if (line == "isready") {
			std::cout << "readyok" << std::endl;
		} else if (line == "ucinewgame") {
			moves.clear();
			engine.search_clear();
		} else if (command_with_arguments(line, "setoption")) {
			std::string name;
			std::string value;
			std::string error;
			if (!parse_setoption(line, name, value))
				info_string("invalid option: " + line);
			else if (!set_option(engine, boardSize, name, value, error))
				info_string(error.empty() ? "invalid option: " + line : error);
		} else if (command_with_arguments(line, "position")) {
			std::vector<Square> parsedMoves;
			std::string error;
			if (!parse_position(line, boardSize, parsedMoves, error))
				info_string(error);
			else
				moves = std::move(parsedMoves);
		} else if (command_with_arguments(line, "go")) {
			GoLimits limits;
			std::string error;
			if (!parse_go(line, limits, error)) {
				info_string(error);
				continue;
			}

			engine.set_options("timeout_turn", limits.moveTime.value_or(TimePoint(0)));
			engine.set_options("nodes_limit", limits.nodes.value_or(0));
			engine.go(boardSize, moves);
		} else if (line == "stop") {
			engine.stop();
			engine.wait_for_search_finished();
		} else if (line == "quit") {
			engine.stop();
			engine.wait_for_search_finished();
			break;
		} else if (!line.empty()) {
			info_string("unknown command: " + line);
		}
	}

	return 0;
}
