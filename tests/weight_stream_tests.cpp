// SPDX-License-Identifier: GPL-3.0-only

#include "nnue/weight_stream.h"

#include <lz4frame.h>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
std::string frame(const std::string& contents) {
	std::string compressed(LZ4F_compressFrameBound(contents.size(), nullptr), '\0');
	size_t size = LZ4F_compressFrame(compressed.data(), compressed.size(), contents.data(), contents.size(), nullptr);
	if (LZ4F_isError(size))
		throw std::runtime_error(LZ4F_getErrorName(size));
	compressed.resize(size);
	return compressed;
}

std::string decode(const std::string& data, size_t limit) {
	std::istringstream input(data);
	auto bytes = Momoku::NNUE::decodeWeightFrames(input, limit);
	return {bytes.begin(), bytes.end()};
}

void expectFailure(const std::string& data, size_t limit) {
	try {
		decode(data, limit);
	} catch (const std::runtime_error&) {
		return;
	}
	throw std::runtime_error("Invalid weight stream was accepted");
}
} // namespace

int main() {
	try {
		const std::string first = "Mix9SVQ";
		const std::string second(100000, 'a');
		const auto payload = first + second;
		auto twoFrames = frame(first) + frame(second);
		if (decode(frame(payload), payload.size()) != payload || decode(twoFrames, payload.size()) != payload)
			throw std::runtime_error("Frame boundaries changed the decoded payload");
		expectFailure(twoFrames, payload.size() - 1);
		expectFailure(twoFrames + "junk", payload.size());
		twoFrames.pop_back();
		expectFailure(twoFrames, payload.size());
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
