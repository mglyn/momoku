// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// Selected by CMake for builds without NNUE inference.
#include "../nnue.h"

#include <stdexcept>

bool Nnue::enabled() {
	return false;
}

const char* Nnue::isa() {
	return "disabled";
}

bool Nnue::load(const std::string&, std::string& error) {
	error = "Rebuild with MOMOKU_RAPFI_NNUE=ON to load Rapfi weights";
	return false;
}

int Nnue::evaluate(const Position&, float*) {
	throw std::runtime_error("NNUE is disabled");
}

bool Nnue::evaluatePolicy(const Position&, const Square*, int, float*) {
	return false;
}
