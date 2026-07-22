#include "../../engine.h"
#include <iostream>
#include <sstream>
#include <cctype>

namespace {

std::string format_move(Square sq) {
	if (sq == Square::NONE) return "none";
	// Use chess-like coord: a1 = (0,0)
	char file = static_cast<char>('a' + sq.x());
	int rank = sq.y() + 1;
	return std::string(1, file) + std::to_string(rank);
}

bool parse_move_token(const std::string& tok, Square& out, int gameSize) {
	if (tok == "none") { out = Square::NONE; return true; }

	// Accept "a1" style
	if (tok.size() >= 2 && std::isalpha(tok[0])) {
		int x = std::tolower(tok[0]) - 'a';
		int y = std::stoi(tok.substr(1)) - 1;
		if (x >= 0 && x < gameSize && y >= 0 && y < gameSize) {
			out = Square(x, y);
			return true;
		}
	}

	// Accept "x,y" style
	auto comma = tok.find(',');
	if (comma != std::string::npos) {
		int x = std::stoi(tok.substr(0, comma));
		int y = std::stoi(tok.substr(comma + 1));
		if (x >= 0 && x < gameSize && y >= 0 && y < gameSize) {
			out = Square(x, y);
			return true;
		}
	}
	return false;
}

}  // namespace

int main() {
	std::ios::sync_with_stdio(false);

	Engine engine;
	int gameSize = 15;
	std::vector<Square> moves;

	// Hook search info to UCI-like "info" lines
	engine.set_on_update_no_moves([](const InfoShort& info) {
		std::stringstream ss;
		ss << " depth " << info.depth
			<< " score " << info.score;
		std::cout << ss.str() << std::endl;
	});

	engine.set_on_iter([](const InfoIteration& info) {
		std::stringstream ss;
		ss << " depth " << info.depth
			<< " currmove " << (std::to_string(info.currmove.x()) + "," + std::to_string(info.currmove.y()))
			<< " currmovenumber " << info.currmovenumber;
		std::cout << ss.str() << std::endl;
	});

	engine.set_on_update_full([](const InfoFull& info) {
		std::ostringstream ss;
		ss << "info depth " << info.depth;
		if (info.selDepth) ss << " seldepth " << info.selDepth;
		ss << " score cp " << info.score;
		ss << " nodes " << info.nodes;
		ss << " nps " << info.nps;
		ss << " time " << info.timeMs;
		ss << " pv";
		for (auto& m : info.pv) ss << ' ' << format_move(m);
		std::cout << ss.str() << std::endl;
	});

	engine.set_on_bestmove([](const std::vector<RootMove>& rootMoves) {
		if (rootMoves.empty() || rootMoves[0].pv.empty()) {
			std::cout << "bestmove none" << std::endl;
			return;
		}
		std::cout << "bestmove " << format_move(rootMoves[0].pv[0]) << std::endl;
	});

	std::string line;
	while (std::getline(std::cin, line)) {
		if (line == "uci") {
			std::cout << "id name momoku" << std::endl;
			std::cout << "id author momoku-team" << std::endl;
			std::cout << "option name Threads type spin default 8 min 1 max 128" << std::endl;
			std::cout << "option name HashMB type spin default 300 min 16 max 8192" << std::endl;
			std::cout << "option name MoveTime type spin default 1000 min 0 max 600000" << std::endl;
			std::cout << "option name GameSize type spin default 15 min 5 max 20" << std::endl;
			std::cout << "uciok" << std::endl;
		}
		else if (line == "isready") {
			std::cout << "readyok" << std::endl;
		}
		else if (line == "ucinewgame") {
			moves.clear();
			engine.search_clear();
		}
		else if (line.rfind("setoption", 0) == 0) {
			std::istringstream ss(line);
			std::string token, name, value;
			ss >> token; // setoption
			while (ss >> token) {
				if (token == "name") {
					std::string rest;
					while (ss >> token && token != "value") {
						if (!rest.empty()) rest += " ";
						rest += token;
					}
					name = rest;
					if (token != "value") continue;
					if (!(ss >> value)) value.clear();
					break;
				}
			}
			if (name == "Threads" && !value.empty())
				engine.set_options("Threads", static_cast<size_t>(std::stoul(value)));
			else if (name == "HashMB" && !value.empty())
				engine.set_options("max_memory", static_cast<size_t>(std::stoull(value) * 1024ULL * 1024ULL));
			else if (name == "MoveTime" && !value.empty())
				engine.set_options("timeout_turn", static_cast<size_t>(std::stoul(value)));
			else if (name == "GameSize" && !value.empty())
				gameSize = static_cast<int>(std::stoi(value));
		}
		else if (line.rfind("position", 0) == 0) {
			std::istringstream ss(line);
			std::string token;
			ss >> token; // position
			moves.clear();
			while (ss >> token) {
				if (token == "startpos") {
					continue;
				}
				else if (token == "moves") {
					while (ss >> token) {
						Square sq;
						if (parse_move_token(token, sq, gameSize))
							moves.push_back(sq);
					}
				}
			}
		}
		else if (line.rfind("go", 0) == 0) {
			std::istringstream ss(line);
			std::string token;
			ss >> token; // go
			int movetime = 0;
			int nodes = 0;
			while (ss >> token) {
				if (token == "movetime" && ss >> token) movetime = std::stoi(token);
				else if (token == "nodes" && ss >> token) nodes = std::stoi(token);
			}
			if (movetime > 0) engine.set_options("timeout_turn", movetime);
			if (nodes > 0) engine.set_options("nodes_limit", nodes);
			engine.go(gameSize, moves);
		}
		else if (line == "stop") {
			engine.stop();
			engine.wait_for_search_finished();
		}
		else if (line == "quit") {
			engine.stop();
			engine.wait_for_search_finished();
			break;
		}
	}
	return 0;
}
