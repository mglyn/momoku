// SPDX-License-Identifier: GPL-3.0-only
#include "nnue.h"
#include "position.h"
#include <memory>
#include <stdexcept>
#ifdef MOMOKU_RAPFI_NNUE
#include "rapfi_bridge.h"
namespace {
using Handle = std::unique_ptr<void, decltype(&momoku_nnue_destroy)>;
Handle anchor(nullptr, momoku_nnue_destroy);
std::string weightPath;
size_t generation = 0;
Handle create(const std::string& path) {
	char error[1024]{};
	Handle handle(momoku_nnue_create(path.c_str(), error, sizeof(error)), momoku_nnue_destroy);
	if (!handle)
		throw std::runtime_error(error);
	return handle;
}
} // namespace
#endif
bool Nnue::enabled() {
#ifdef MOMOKU_RAPFI_NNUE
	return bool(anchor);
#else
	return false;
#endif
}
bool Nnue::load(const std::string& path, std::string& error) {
#ifdef MOMOKU_RAPFI_NNUE
	try {
		if (path == "<internal>" || path == "default")
			anchor.reset();
		else {
			auto next = create(path);
			anchor = std::move(next);
		}
		weightPath = path;
		++generation;
		error.clear();
		return true;
	} catch (const std::exception& e) {
		error = e.what();
		return false;
	}
#else
	error = "Rebuild with MOMOKU_RAPFI_NNUE=ON to load Rapfi weights";
	return false;
#endif
}
int Nnue::evaluate(const Position& pos) {
#ifdef MOMOKU_RAPFI_NNUE
	thread_local Handle handle(nullptr, momoku_nnue_destroy);
	thread_local size_t loadedGeneration = 0;
	if (loadedGeneration != generation) {
		handle = create(weightPath);
		loadedGeneration = generation;
	}
	int moves[225];
	for (int i = 0; i < pos.cntMove(); ++i) {
		Square sq = pos.moveAt(i);
		moves[i] = sq.y() * 15 + sq.x();
	}
	return std::clamp(momoku_nnue_value(handle.get(), moves, pos.cntMove()), -VALUE_MATE_IN_MAX_PLY + 1,
					  VALUE_MATE_IN_MAX_PLY - 1);
#else
	throw std::runtime_error("NNUE is disabled");
#endif
}
