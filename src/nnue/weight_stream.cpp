// SPDX-License-Identifier: GPL-3.0-only

#include "weight_stream.h"

#include <lz4frame.h>

#include <array>
#include <memory>
#include <stdexcept>

namespace Momoku::NNUE {

std::vector<char> decodeWeightFrames(std::istream& file, std::size_t maxBytes) {
	LZ4F_dctx* raw = nullptr;
	if (LZ4F_isError(LZ4F_createDecompressionContext(&raw, LZ4F_VERSION)))
		throw std::runtime_error("Cannot initialize LZ4");
	std::unique_ptr<LZ4F_dctx, decltype(&LZ4F_freeDecompressionContext)> context(raw, LZ4F_freeDecompressionContext);

	std::vector<char> data(maxBytes);
	std::array<char, 65536> chunk;
	size_t written = 0;
	bool frameComplete = false;
	while (file.read(chunk.data(), chunk.size()) || file.gcount()) {
		size_t available = static_cast<size_t>(file.gcount());
		size_t offset = 0;
		while (offset < available) {
			size_t consumed = available - offset;
			size_t produced = data.size() - written;
			auto rc = LZ4F_decompress(raw, data.data() + written, &produced, chunk.data() + offset, &consumed, nullptr);
			if (LZ4F_isError(rc))
				throw std::runtime_error(LZ4F_getErrorName(rc));
			written += produced;
			offset += consumed;
			frameComplete = rc == 0;
			if (!produced && !consumed)
				throw std::runtime_error("Oversized NNUE weight frame");
		}
	}
	if (file.bad() || !frameComplete)
		throw std::runtime_error("Incomplete NNUE weight stream");
	data.resize(written);
	return data;
}

} // namespace Momoku::NNUE
