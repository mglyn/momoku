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
	sync_rule_default_params();

	// A single thread is the deterministic baseline for correctness tests and
	// bench signatures. Users can still opt into parallel search through UCI.
	options["Threads"] = 1;
	Nnue::setThreadCount(options["Threads"]);

	threads.set({options, threads, tt}, updateContext);
	tt.resize(normalized_hash_bytes(options["max_memory"]));
	options["max_memory"] = static_cast<int64_t>(tt.size_bytes());
}

void Engine::sync_rule_default_params() {
	const SearchParams resolved =
		resolveSearchParams(ruleProfile(rule_), [&](std::string_view name) -> std::optional<int> {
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

	if (options.count(option)) {
		wait_for_search_finished();
		if (option == "Threads")
			value = std::max<size_t>(1, value);
		options[option] = value;

		if (option == "Threads") {
			Nnue::setThreadCount(value);
			threads.set({options, threads, tt}, updateContext);
		}
		if (option == "max_memory") {
			tt.resize(normalized_hash_bytes(options["max_memory"]));
			options["max_memory"] = static_cast<int64_t>(tt.size_bytes());
		}
		return true;
	} else
		return false;
}

bool Engine::set_rule(Rule rule, std::string& error) {
	const RuleProfile& profile = ruleProfile(rule);
	if (!profile.implemented) {
		error = "Rule '" + std::string(profile.name) + "' is not yet implemented";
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

	threads.start_thinking(pos, limits);
}

void Engine::stop() {
	threads.stop = true;
}

void Engine::search_clear() {
	wait_for_search_finished();

	tt.clear();
	threads.clear();
}

void Engine::wait_for_search_finished() {
	threads.main_thread()->wait_for_search_finished();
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
