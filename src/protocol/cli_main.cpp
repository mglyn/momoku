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

#include "misc.h"
#include "protocol/piskvork.h"
#include "protocol/uci.h"

#include <charconv>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace {

template <typename T> std::optional<T> parse_integer(std::string_view text) {
	T value{};
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	if (error != std::errc{} || end != text.data() + text.size())
		return std::nullopt;
	return value;
}

} // namespace

int main(int argc, char** argv) {
	std::ios::sync_with_stdio(false);
	// Search replies explicitly flush cout. Reading a command must not also flush it.
	std::cin.tie(nullptr);

	if (argc >= 2 && std::string_view(argv[1]) == "bench") {
		int depthLimit = 12;
		size_t nodesPerPos = 0;
		std::string nnuePath;
		std::string nnueBlackPath;
		std::string nnueWhitePath;
		Rule rule = Rule::Freestyle;
		for (int i = 2; i < argc; ++i) {
			std::string_view arg(argv[i]);
			if (arg == "--nnue" && i + 1 < argc) {
				nnuePath = argv[++i];
			} else if (arg == "--nnue-black") {
				if (i + 1 >= argc || std::string_view(argv[i + 1]).empty()) {
					std::cerr << "bench: missing value for --nnue-black\n";
					return 1;
				}
				nnueBlackPath = argv[++i];
			} else if (arg == "--nnue-white") {
				if (i + 1 >= argc || std::string_view(argv[i + 1]).empty()) {
					std::cerr << "bench: missing value for --nnue-white\n";
					return 1;
				}
				nnueWhitePath = argv[++i];
			} else if (arg == "--rule" && i + 1 < argc) {
				auto parsed = parseRule(argv[++i]);
				if (!parsed) {
					std::cerr << "bench: unsupported rule '" << argv[i] << "'\n";
					return 1;
				}
				rule = *parsed;
			} else if (arg == "--nodes" && i + 1 < argc) {
				if (auto v = parse_integer<size_t>(argv[++i]); v && *v > 0)
					nodesPerPos = *v;
			} else if (arg == "--depth" && i + 1 < argc) {
				if (auto v = parse_integer<int>(argv[++i]); v && *v > 0)
					depthLimit = *v;
			} else if (auto v = parse_integer<int>(arg); v && *v > 0) {
				if (*v <= 30)
					depthLimit = *v;
				else
					nodesPerPos = static_cast<size_t>(*v);
			} else {
				nnuePath = std::string(arg);
			}
		}
		return UciSession::run_builtin_bench(nullptr, depthLimit, nodesPerPos, nnuePath, rule, nnueBlackPath,
											 nnueWhitePath);
	}

	enum class ProtocolMode { Auto, Uci, Piskvork };
	ProtocolMode mode = ProtocolMode::Auto;
	PiskvorkSession::Config piskvorkCfg;

	if (argc > 0 && argv[0] && *argv[0]) {
		std::error_code ec;
		auto exePath = std::filesystem::weakly_canonical(std::filesystem::path(argv[0]), ec);
		if (!ec && exePath.has_parent_path())
			piskvorkCfg.exeDir = exePath.parent_path();
		else
			piskvorkCfg.exeDir = std::filesystem::path(argv[0]).parent_path();
	}

	for (int i = 1; i < argc; ++i) {
		const std::string_view arg(argv[i]);
		if (arg == "--piskvork") {
			mode = ProtocolMode::Piskvork;
		} else if (arg == "--uci") {
			mode = ProtocolMode::Uci;
		} else if (arg == "--nnue") {
			if (i + 1 >= argc || std::string_view(argv[i + 1]).empty()) {
				std::cerr << "momoku: missing value for --nnue\n";
				return 1;
			}
			piskvorkCfg.nnueFile = argv[++i];
		} else if (arg == "--nnue-black") {
			if (i + 1 >= argc || std::string_view(argv[i + 1]).empty()) {
				std::cerr << "momoku: missing value for --nnue-black\n";
				return 1;
			}
			piskvorkCfg.nnueBlackFile = argv[++i];
		} else if (arg == "--nnue-white") {
			if (i + 1 >= argc || std::string_view(argv[i + 1]).empty()) {
				std::cerr << "momoku: missing value for --nnue-white\n";
				return 1;
			}
			piskvorkCfg.nnueWhiteFile = argv[++i];
		} else if (arg == "--rule") {
			if (i + 1 >= argc) {
				std::cerr << "momoku: missing value for --rule\n";
				return 1;
			}
			auto parsed = parseRule(argv[++i]);
			if (!parsed) {
				std::cerr << "momoku: unsupported rule '" << argv[i] << "'\n";
				return 1;
			}
			piskvorkCfg.initialRule = *parsed;
		} else if (arg == "--hash") {
			if (i + 1 >= argc) {
				std::cerr << "momoku: missing value for --hash\n";
				return 1;
			}
			auto v = parse_integer<size_t>(argv[++i]);
			if (!v || *v == 0) {
				std::cerr << "momoku: invalid --hash value '" << argv[i] << "'\n";
				return 1;
			}
			piskvorkCfg.initialHashMb = *v;
		} else if (arg == "--threads") {
			if (i + 1 >= argc) {
				std::cerr << "momoku: missing value for --threads\n";
				return 1;
			}
			auto v = parse_integer<size_t>(argv[++i]);
			if (!v || *v == 0) {
				std::cerr << "momoku: invalid --threads value '" << argv[i] << "'\n";
				return 1;
			}
			piskvorkCfg.initialThreads = *v;
		} else {
			std::cerr << "momoku: unknown option '" << arg << "'\n";
			return 1;
		}
	}

	const bool hasPair = !piskvorkCfg.nnueBlackFile.empty() || !piskvorkCfg.nnueWhiteFile.empty();
	if (!piskvorkCfg.nnueFile.empty() && hasPair) {
		std::cerr << "momoku: --nnue cannot be combined with --nnue-black / --nnue-white\n";
		return 1;
	}
	if (piskvorkCfg.nnueBlackFile.empty() != piskvorkCfg.nnueWhiteFile.empty()) {
		std::cerr << "momoku: both --nnue-black and --nnue-white must be specified together\n";
		return 1;
	}

	auto emitLine = [](const std::string& outLine) { sync_cout << outLine << sync_endl; };

	std::unique_ptr<UciSession> uciSession;
	std::unique_ptr<PiskvorkSession> piskvorkSession;
	if (mode == ProtocolMode::Uci)
		uciSession = std::make_unique<UciSession>(emitLine);
	else if (mode == ProtocolMode::Piskvork)
		piskvorkSession = std::make_unique<PiskvorkSession>(emitLine, std::move(piskvorkCfg));

	std::string line;
	while (std::getline(std::cin, line)) {
		if (!uciSession && !piskvorkSession) {
			const auto firstNonSpace = line.find_first_not_of(" \t\r\n");
			if (firstNonSpace == std::string::npos)
				continue;
			if (PiskvorkSession::looks_like_piskvork_command(line))
				piskvorkSession = std::make_unique<PiskvorkSession>(emitLine, std::move(piskvorkCfg));
			else
				uciSession = std::make_unique<UciSession>(emitLine);
		}
		if (piskvorkSession) {
			if (!piskvorkSession->handle_line(line))
				break;
		} else {
			if (!uciSession->handle_line(line))
				break;
		}
	}

	if (uciSession) {
		std::string exitError;
		if (!uciSession->flush_database_on_exit(exitError)) {
			sync_cout << "info string db error " << exitError << sync_endl;
			std::cerr << "database flush on exit failed: " << exitError << '\n';
			return 1;
		}
	}

	return 0;
}
