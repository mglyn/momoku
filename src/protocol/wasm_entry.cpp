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

#include "nnue.h"
#include "protocol/uci.h"

#include <cstdlib>
#include <cstring>
#include <emscripten.h>
#include <memory>
#include <string>

namespace {

std::unique_ptr<UciSession> gSession;

void emit_to_js(const std::string& line) {
	// clang-format off
#ifdef __EMSCRIPTEN_PTHREADS__
	char* copy = static_cast<char*>(std::malloc(line.size() + 1));
	if (!copy)
		return;
	std::memcpy(copy, line.c_str(), line.size() + 1);
	MAIN_THREAD_ASYNC_EM_ASM(
		{
			const text = UTF8ToString($0);
			_free($0);
			if (typeof Module !== 'undefined' && typeof Module.onLine === 'function') {
				Module.onLine(text);
			}
		},
		copy);
#else
	EM_ASM(
		{
			const text = UTF8ToString($0);
			if (typeof Module !== 'undefined' && typeof Module.onLine === 'function') {
				Module.onLine(text);
			}
		},
		line.c_str());
#endif
	// clang-format on
}

constexpr size_t WASM_MAX_HASH_MB = 512;
#ifdef __EMSCRIPTEN_PTHREADS__
#ifdef MOMOKU_WASM_MAX_THREADS
constexpr size_t WASM_MAX_THREADS = MOMOKU_WASM_MAX_THREADS;
#else
constexpr size_t WASM_MAX_THREADS = 32;
#endif
#else
constexpr size_t WASM_MAX_THREADS = 1;
#endif

UciSession& ensure_session() {
	if (!gSession)
		gSession = std::make_unique<UciSession>(emit_to_js, UciSession::Limits{WASM_MAX_HASH_MB, WASM_MAX_THREADS});
	return *gSession;
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
void momoku_init() {
	(void)ensure_session();
}

EMSCRIPTEN_KEEPALIVE
void momoku_command(const char* command) {
	if (!command)
		return;
	ensure_session().handle_line(command, false);
}

EMSCRIPTEN_KEEPALIVE
void momoku_stop() {
	if (gSession)
		gSession->stop_async();
}

EMSCRIPTEN_KEEPALIVE
int momoku_has_pthreads() {
#ifdef __EMSCRIPTEN_PTHREADS__
	return 1;
#else
	return 0;
#endif
}

EMSCRIPTEN_KEEPALIVE
const char* momoku_isa() {
	return Nnue::isa();
}

EMSCRIPTEN_KEEPALIVE
int momoku_hash_mb() {
	return static_cast<int>(ensure_session().hash_size_mb());
}

} // extern "C"
