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
#include "protocol/uci.h"

#include <charconv>
#include <iostream>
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

	UciSession session([](const std::string& line) { sync_cout << line << sync_endl; });

	std::string line;
	while (std::getline(std::cin, line)) {
		if (!session.handle_line(line))
			break;
	}

	std::string exitError;
	if (!session.flush_database_on_exit(exitError)) {
		sync_cout << "info string db error " << exitError << sync_endl;
		std::cerr << "database flush on exit failed: " << exitError << '\n';
		return 1;
	}

	return 0;
}
