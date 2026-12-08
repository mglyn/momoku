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

#include "database.h"
#include "position.h"

#include <lz4frame.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>

namespace Database {

namespace {

constexpr uint32_t LZ4_FRAME_MAGIC = 0x184D2204u;
constexpr std::string_view UTF8_METADATA = "charset=\"UTF-8\"";

int label_priority(DBLabel label) {
	const DBLabel norm = normalize_label(label);
	if (norm == LABEL_NULL)
		return 0;
	if (norm == LABEL_NONE)
		return 1;
	if (norm == LABEL_DRAW)
		return 2;
	if (norm == LABEL_WIN || norm == LABEL_LOSE)
		return 3;
	if (norm == LABEL_FORCEMOVE || norm == LABEL_BLOCKMOVE)
		return 4;
	return 1;
}

int mate_rank(const DBRecord& r) {
	// Prefer shorter mates (larger |value| near DB_VALUE_MATE = 30000).
	const int av = std::abs(int(r.value));
	if (av >= DB_VALUE_MATE_IN_MAX_PLY)
		return av;
	return 0;
}

int depth_bound_rank(const DBRecord& r, int exactBias) {
	const int d = r.depth();
	const Bound b = r.bound();
	if (b == BOUND_EXACT)
		return d + exactBias;
	if (b == BOUND_NONE)
		return -10000;
	return d;
}

StonePos apply_transform(StonePos p, int w, int h, int trans) {
	// Square boards support all 8 D4 symmetries; rectangular boards support 4 reflections.
	switch (trans) {
	default:
	case 0:
		return p;
	case 1:
		return {int8_t(w - 1 - p.x), p.y};
	case 2:
		return {p.x, int8_t(h - 1 - p.y)};
	case 3:
		return {int8_t(w - 1 - p.x), int8_t(h - 1 - p.y)};
	case 4:
		return {p.y, p.x};
	case 5:
		return {int8_t(h - 1 - p.y), p.x};
	case 6:
		return {p.y, int8_t(w - 1 - p.x)};
	case 7:
		return {int8_t(h - 1 - p.y), int8_t(w - 1 - p.x)};
	}
}

bool decompress_lz4_stream(std::istream& is, std::string& out, std::string& error) {
	LZ4F_dctx* rawCtx = nullptr;
	if (LZ4F_isError(LZ4F_createDecompressionContext(&rawCtx, LZ4F_VERSION))) {
		error = "failed to initialize LZ4 decompression context";
		return false;
	}
	std::unique_ptr<LZ4F_dctx, decltype(&LZ4F_freeDecompressionContext)> ctx(rawCtx, LZ4F_freeDecompressionContext);

	out.clear();
	std::array<char, 65536> inBuf{};
	std::array<char, 262144> outBuf{};
	bool frameComplete = false;

	while (is.read(inBuf.data(), inBuf.size()) || is.gcount() > 0) {
		const size_t available = static_cast<size_t>(is.gcount());
		size_t offset = 0;
		while (offset < available) {
			size_t consumed = available - offset;
			size_t produced = outBuf.size();
			const size_t rc =
				LZ4F_decompress(ctx.get(), outBuf.data(), &produced, inBuf.data() + offset, &consumed, nullptr);
			if (LZ4F_isError(rc)) {
				error = std::string("LZ4 decompression failed: ") + LZ4F_getErrorName(rc);
				return false;
			}
			if (produced > 0)
				out.append(outBuf.data(), produced);
			offset += consumed;
			frameComplete = (rc == 0);
			if (consumed == 0 && produced == 0) {
				error = "stalled LZ4 decompression stream";
				return false;
			}
		}
	}

	if (is.bad() || !frameComplete) {
		error = "incomplete or corrupted LZ4 database stream";
		return false;
	}
	return true;
}

bool compress_lz4_bytes(const std::string& raw, std::ostream& os, std::string& error) {
	LZ4F_preferences_t prefs{};
	prefs.frameInfo.blockSizeID = LZ4F_max256KB;
	prefs.frameInfo.blockMode = LZ4F_blockLinked;
	prefs.frameInfo.contentChecksumFlag = LZ4F_contentChecksumEnabled;
	prefs.frameInfo.contentSize = raw.size();

	const size_t bound = LZ4F_compressFrameBound(raw.size(), &prefs);
	std::vector<char> compressed(bound);
	const size_t written = LZ4F_compressFrame(compressed.data(), compressed.size(), raw.data(), raw.size(), &prefs);
	if (LZ4F_isError(written)) {
		error = std::string("LZ4 compression failed: ") + LZ4F_getErrorName(written);
		return false;
	}
	os.write(compressed.data(), static_cast<std::streamsize>(written));
	if (!os.good()) {
		error = "failed to write compressed database bytes";
		return false;
	}
	return true;
}

std::filesystem::path make_backup_path(const std::filesystem::path& filePath, int index) {
	std::filesystem::path backupPath = filePath;
	auto stem = backupPath.stem();
	stem += "_bak" + std::to_string(index);
	const auto ext = backupPath.extension();
	backupPath.replace_filename(stem);
	backupPath.replace_extension(ext);
	return backupPath;
}

} // namespace

DBValue value_to_db(Value v, int ply) {
	if (!is_valid(v))
		return 0;
	if (is_win(v)) {
		const int step = std::clamp(VALUE_MATE - v - ply, 0, 499);
		return static_cast<DBValue>(DB_VALUE_MATE - step);
	}
	if (is_loss(v)) {
		const int step = std::clamp(VALUE_MATE + v - ply, 0, 499);
		return static_cast<DBValue>(-DB_VALUE_MATE + step);
	}
	return static_cast<DBValue>(std::clamp(v, -29000, 29000));
}

Value value_from_db(DBValue dbv, int ply) {
	const int v = int(dbv);
	if (v >= DB_VALUE_MATE_IN_MAX_PLY) {
		const int step = std::clamp(DB_VALUE_MATE - v, 0, MAX_PLY - 1);
		return mate_in(std::min(step + ply, MAX_PLY - 1));
	}
	if (v <= -DB_VALUE_MATE_IN_MAX_PLY) {
		const int step = std::clamp(DB_VALUE_MATE + v, 0, MAX_PLY - 1);
		return mated_in(std::min(step + ply, MAX_PLY - 1));
	}
	return Value(v);
}

bool check_overwrite(const DBRecord& oldRecord, const DBRecord& newRecord, OverwriteRule rule, int exactBias,
					 int depthBoundBias) {
	if (oldRecord.is_null())
		return true;

	const int labelDiff = label_priority(newRecord.label) - label_priority(oldRecord.label);
	switch (rule) {
	default:
	case OverwriteRule::Disabled:
		return false;
	case OverwriteRule::Always:
		return true;
	case OverwriteRule::BetterLabel:
		return labelDiff > 0;
	case OverwriteRule::BetterValue:
		return labelDiff > 0 ||
			   (labelDiff == 0 && is_determined_label(oldRecord.label) && mate_rank(newRecord) > mate_rank(oldRecord));
	case OverwriteRule::BetterDepthBound:
		return labelDiff > 0 ||
			   (labelDiff == 0 && !is_determined_label(oldRecord.label) &&
				depth_bound_rank(newRecord, exactBias) >= depth_bound_rank(oldRecord, exactBias) + depthBoundBias);
	case OverwriteRule::BetterValueDepthBound:
		return labelDiff > 0 || (labelDiff == 0 && (is_determined_label(oldRecord.label)
														? mate_rank(newRecord) > mate_rank(oldRecord)
														: depth_bound_rank(newRecord, exactBias) >=
															  depth_bound_rank(oldRecord, exactBias) + depthBoundBias));
	}
}

bool DBKey::operator<(const DBKey& rhs) const {
	if (rule != rhs.rule)
		return static_cast<uint8_t>(rule) < static_cast<uint8_t>(rhs.rule);
	if (boardWidth != rhs.boardWidth)
		return boardWidth < rhs.boardWidth;
	if (boardHeight != rhs.boardHeight)
		return boardHeight < rhs.boardHeight;

	const size_t lhsStones = num_stones();
	const size_t rhsStones = rhs.num_stones();
	if (lhsStones != rhsStones)
		return lhsStones < rhsStones;

	if (lhsStones > 0) {
		const int cmp = std::memcmp(stones.data(), rhs.stones.data(), lhsStones * sizeof(StonePos));
		if (cmp != 0)
			return cmp < 0;
	}
	return static_cast<uint8_t>(sideToMove) < static_cast<uint8_t>(rhs.sideToMove);
}

bool DBKey::operator==(const DBKey& rhs) const {
	return rule == rhs.rule && boardWidth == rhs.boardWidth && boardHeight == rhs.boardHeight &&
		   sideToMove == rhs.sideToMove && numBlackStones == rhs.numBlackStones &&
		   numWhiteStones == rhs.numWhiteStones && stones == rhs.stones;
}

void to_smallest_key(DBKey& key) {
	const size_t total = key.num_stones();
	if (total == 0)
		return;

	std::sort(key.stones.begin(), key.stones.begin() + key.numBlackStones);
	std::sort(key.stones.begin() + key.numBlackStones, key.stones.end());

	const int maxTrans = (key.boardWidth == key.boardHeight) ? 8 : 4;
	DBKey best = key;
	DBKey candidate;
	candidate.rule = key.rule;
	candidate.boardWidth = key.boardWidth;
	candidate.boardHeight = key.boardHeight;
	candidate.sideToMove = key.sideToMove;
	candidate.numBlackStones = key.numBlackStones;
	candidate.numWhiteStones = key.numWhiteStones;
	candidate.stones.resize(total);

	for (int trans = 1; trans < maxTrans; ++trans) {
		for (size_t i = 0; i < total; ++i)
			candidate.stones[i] = apply_transform(key.stones[i], key.boardWidth, key.boardHeight, trans);
		std::sort(candidate.stones.begin(), candidate.stones.begin() + candidate.numBlackStones);
		std::sort(candidate.stones.begin() + candidate.numBlackStones, candidate.stones.end());
		if (candidate < best)
			best.stones.swap(candidate.stones);
	}
	key.stones.swap(best.stones);
}

DBKey construct_raw_key(const Position& pos, Rule rule) {
	DBKey key;
	key.rule = rule;
	key.boardWidth = static_cast<int8_t>(pos.gameSize());
	key.boardHeight = static_cast<int8_t>(pos.gameSize());
	key.sideToMove = pos.side_to_move();

	const int n = pos.cntMove();
	key.stones.reserve(static_cast<size_t>(n));
	for (int i = 0; i < n; i += 2) {
		const Square sq = pos.moveAt(i);
		key.stones.push_back({static_cast<int8_t>(sq.x()), static_cast<int8_t>(sq.y())});
	}
	key.numBlackStones = static_cast<uint16_t>(key.stones.size());
	for (int i = 1; i < n; i += 2) {
		const Square sq = pos.moveAt(i);
		key.stones.push_back({static_cast<int8_t>(sq.x()), static_cast<int8_t>(sq.y())});
	}
	key.numWhiteStones = static_cast<uint16_t>(key.stones.size() - key.numBlackStones);
	return key;
}

DBKey construct_key(const Position& pos, Rule rule) {
	DBKey key = construct_raw_key(pos, rule);
	to_smallest_key(key);
	return key;
}

DBKey construct_child_key(const DBKey& rawParent, Square sq) {
	DBKey child;
	child.rule = rawParent.rule;
	child.boardWidth = rawParent.boardWidth;
	child.boardHeight = rawParent.boardHeight;
	child.sideToMove = ~rawParent.sideToMove;
	child.numBlackStones = rawParent.numBlackStones + (rawParent.sideToMove == P1 ? 1 : 0);
	child.numWhiteStones = rawParent.numWhiteStones + (rawParent.sideToMove == P2 ? 1 : 0);
	child.stones.reserve(rawParent.num_stones() + 1);

	const StonePos added{static_cast<int8_t>(sq.x()), static_cast<int8_t>(sq.y())};
	child.stones.insert(child.stones.end(), rawParent.stones.begin(),
						rawParent.stones.begin() + rawParent.numBlackStones);
	if (rawParent.sideToMove == P1)
		child.stones.push_back(added);
	child.stones.insert(child.stones.end(), rawParent.stones.begin() + rawParent.numBlackStones,
						rawParent.stones.end());
	if (rawParent.sideToMove == P2)
		child.stones.push_back(added);

	to_smallest_key(child);
	return child;
}

bool YXDBStorage::open(const std::filesystem::path& path, bool compress, int backups, bool ignoreCorrupted,
					   std::string& error) {
	std::unique_lock<std::shared_mutex> lock(mutex);
	filePath = path;
	compressedSave = compress;
	numBackups = std::max(0, backups);
	recordsMap.clear();
	dirty = false;
	error.clear();

	if (!std::filesystem::exists(filePath))
		return true;

	std::ifstream file(filePath, std::ios::binary);
	if (!file.is_open() || !file) {
		error = "failed to open YXDB file: " + filePath.string();
		return false;
	}

	uint32_t magic = 0;
	file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
	const bool hasMagic = file.gcount() == static_cast<std::streamsize>(sizeof(magic));
	file.clear();
	file.seekg(0);

	if (hasMagic && magic == LZ4_FRAME_MAGIC) {
		std::string decoded;
		if (!decompress_lz4_stream(file, decoded, error))
			return false;
		std::istringstream iss(decoded, std::ios::binary);
		return load_stream(iss, ignoreCorrupted, error);
	}
	return load_stream(file, ignoreCorrupted, error);
}

bool YXDBStorage::load_stream(std::istream& is, bool ignoreCorrupted, std::string& error) {
	uint32_t numRecords = 0;
	is.read(reinterpret_cast<char*>(&numRecords), sizeof(numRecords));
	if (!is) {
		error = "truncated YXDB header";
		return false;
	}

	std::vector<int8_t> buf(1024);
	auto readInt16At = [&buf](size_t offset) -> int16_t {
		int16_t v = 0;
		std::memcpy(&v, &buf[offset], sizeof(v));
		return v;
	};

	bool isUTF8 = false;
	auto hint = recordsMap.begin();

	for (uint32_t idx = 0; idx < numRecords; ++idx) {
		uint16_t numKeyBytes = 0;
		is.read(reinterpret_cast<char*>(&numKeyBytes), sizeof(numKeyBytes));
		if (!is) {
			if (ignoreCorrupted)
				break;
			error = "truncated YXDB key length at record " + std::to_string(idx);
			return false;
		}
		if (numKeyBytes == 0)
			continue;
		if (numKeyBytes < 3 || ((numKeyBytes - 3) % 2) != 0) {
			if (ignoreCorrupted)
				break;
			error = "invalid YXDB key byte length at record " + std::to_string(idx);
			return false;
		}
		if (numKeyBytes > buf.size())
			buf.resize(numKeyBytes);
		is.read(reinterpret_cast<char*>(buf.data()), numKeyBytes);
		if (!is) {
			if (ignoreCorrupted)
				break;
			error = "truncated YXDB key payload at record " + std::to_string(idx);
			return false;
		}

		const uint8_t rawRule = static_cast<uint8_t>(buf[0]);
		const int boardXLen = static_cast<int>(buf[1]);
		const int boardYLen = static_cast<int>(buf[2]);

		const uint16_t numStones = static_cast<uint16_t>((numKeyBytes - 3) / 2);
		const uint16_t numBlackSlots = static_cast<uint16_t>((numStones + 1) / 2);
		const uint16_t numWhiteSlots = static_cast<uint16_t>(numStones / 2);
		const Piece sideToMove = (numBlackSlots == numWhiteSlots) ? P1 : P2;

		uint16_t numRecordBytes = 0;
		auto readRecordPayload = [&]() -> bool {
			is.read(reinterpret_cast<char*>(&numRecordBytes), sizeof(numRecordBytes));
			if (!is)
				return false;
			if (numRecordBytes > buf.size())
				buf.resize(numRecordBytes);
			if (numRecordBytes > 0)
				is.read(reinterpret_cast<char*>(buf.data()), numRecordBytes);
			return bool(is);
		};

		// Metadata record has board size 0x0 and no stones.
		if (boardXLen == 0 && boardYLen == 0 && numStones == 0) {
			if (!readRecordPayload()) {
				if (ignoreCorrupted)
					break;
				error = "truncated YXDB metadata payload at record " + std::to_string(idx);
				return false;
			}
			if (numRecordBytes >= 5 + UTF8_METADATA.size()) {
				const std::string_view meta(reinterpret_cast<const char*>(&buf[5]), numRecordBytes - 5);
				if (meta.rfind(UTF8_METADATA, 0) == 0)
					isUTF8 = true;
			}
			continue;
		}

		if (rawRule >= static_cast<uint8_t>(Rule::RULE_NB) || boardXLen <= 0 || boardYLen <= 0 ||
			boardXLen > DB_MAX_BOARD_SIZE || boardYLen > DB_MAX_BOARD_SIZE ||
			numStones > static_cast<uint16_t>(boardXLen * boardYLen)) {
			if (!readRecordPayload())
				break;
			if (ignoreCorrupted)
				continue;
			error = "invalid YXDB key header at record " + std::to_string(idx);
			return false;
		}

		DBKey key;
		key.rule = static_cast<Rule>(rawRule);
		key.boardWidth = static_cast<int8_t>(boardXLen);
		key.boardHeight = static_cast<int8_t>(boardYLen);
		key.sideToMove = sideToMove;
		key.stones.reserve(numStones);

		bool keyValid = true;
		for (uint16_t b = 0; b < numBlackSlots; ++b) {
			const int8_t x = buf[3 + b * 2];
			const int8_t y = buf[4 + b * 2];
			if (x == -1 && y == -1)
				break;
			if (x >= 0 && y >= 0 && x < boardXLen && y < boardYLen) {
				key.stones.push_back({x, y});
			} else {
				keyValid = false;
				break;
			}
		}
		key.numBlackStones = static_cast<uint16_t>(key.stones.size());

		if (keyValid) {
			for (uint16_t w = 0; w < numWhiteSlots; ++w) {
				const int8_t x = buf[3 + (numBlackSlots + w) * 2];
				const int8_t y = buf[4 + (numBlackSlots + w) * 2];
				if (x == -1 && y == -1)
					break;
				if (x >= 0 && y >= 0 && x < boardXLen && y < boardYLen) {
					key.stones.push_back({x, y});
				} else {
					keyValid = false;
					break;
				}
			}
			key.numWhiteStones = static_cast<uint16_t>(key.stones.size() - key.numBlackStones);
		}

		if (!readRecordPayload()) {
			if (ignoreCorrupted)
				break;
			error = "truncated YXDB record payload at record " + std::to_string(idx);
			return false;
		}
		if (!keyValid) {
			if (ignoreCorrupted)
				continue;
			error = "invalid stone coordinate in YXDB record " + std::to_string(idx);
			return false;
		}

		DBRecord record;
		record.label = numRecordBytes > 0 ? static_cast<DBLabel>(buf[0]) : LABEL_NULL;
		record.value = numRecordBytes > 2 ? DBValue(readInt16At(1)) : DBValue(0);
		record.depthbound = numRecordBytes > 4 ? DBDepthBound(readInt16At(3)) : DBDepthBound(0);
		if (numRecordBytes > 5)
			record.text.assign(reinterpret_cast<const char*>(&buf[5]), static_cast<size_t>(numRecordBytes - 5));

		hint = recordsMap.emplace_hint(hint, std::move(key), std::move(record));
	}

	if (!isUTF8 && !recordsMap.empty())
		dirty = true;
	return true;
}

void YXDBStorage::save_stream(std::ostream& os) const {
	const uint32_t numRecords = static_cast<uint32_t>(recordsMap.size() + 1);
	os.write(reinterpret_cast<const char*>(&numRecords), sizeof(numRecords));

	// Write UTF-8 metadata sentinel record (board size 0x0).
	{
		const uint16_t numMetaKeyBytes = 3;
		const char metaKeyData[3] = {0, 0, 0};
		os.write(reinterpret_cast<const char*>(&numMetaKeyBytes), sizeof(numMetaKeyBytes));
		os.write(metaKeyData, 3);

		const uint16_t numRecordBytes = static_cast<uint16_t>(5 + UTF8_METADATA.size());
		const char metaRecordData[5] = {0, 0, 0, 0, 0};
		os.write(reinterpret_cast<const char*>(&numRecordBytes), sizeof(numRecordBytes));
		os.write(metaRecordData, 5);
		os.write(UTF8_METADATA.data(), static_cast<std::streamsize>(UTF8_METADATA.size()));
	}

	const int8_t passMove[2] = {-1, -1};
	for (const auto& [key, record] : recordsMap) {
		const Piece normalSTM = ((key.numBlackStones + key.numWhiteStones) % 2 == 0) ? P1 : P2;
		const bool addPassMove = (normalSTM != key.sideToMove);
		const uint16_t numKeyBytes = static_cast<uint16_t>(3 + 2 * (key.num_stones() + (addPassMove ? 1 : 0)));

		os.write(reinterpret_cast<const char*>(&numKeyBytes), sizeof(numKeyBytes));
		const int8_t header[3] = {static_cast<int8_t>(key.rule), key.boardWidth, key.boardHeight};
		os.write(reinterpret_cast<const char*>(header), 3);

		if (key.numBlackStones > 0) {
			os.write(reinterpret_cast<const char*>(key.stones.data()),
					 static_cast<std::streamsize>(key.numBlackStones * sizeof(StonePos)));
		}
		if (addPassMove && normalSTM == P1)
			os.write(reinterpret_cast<const char*>(passMove), 2);
		if (key.numWhiteStones > 0) {
			os.write(reinterpret_cast<const char*>(key.stones.data() + key.numBlackStones),
					 static_cast<std::streamsize>(key.numWhiteStones * sizeof(StonePos)));
		}
		if (addPassMove && normalSTM == P2)
			os.write(reinterpret_cast<const char*>(passMove), 2);

		if (record.is_null()) {
			const uint16_t zero = 0;
			os.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
		} else {
			const size_t maxText = static_cast<size_t>(std::numeric_limits<uint16_t>::max()) - 5;
			const size_t textLen = std::min(record.text.size(), maxText);
			const uint16_t numRecordBytes = static_cast<uint16_t>(5 + textLen);
			os.write(reinterpret_cast<const char*>(&numRecordBytes), sizeof(numRecordBytes));
			os.write(reinterpret_cast<const char*>(&record.label), sizeof(DBLabel));
			os.write(reinterpret_cast<const char*>(&record.value), sizeof(DBValue));
			os.write(reinterpret_cast<const char*>(&record.depthbound), sizeof(DBDepthBound));
			if (textLen > 0)
				os.write(record.text.data(), static_cast<std::streamsize>(textLen));
		}
	}
}

bool YXDBStorage::flush(std::string& error) {
	std::unique_lock<std::shared_mutex> lock(mutex);
	error.clear();

	if (filePath.empty()) {
		error = "no database file path configured";
		return false;
	}
	if (!dirty && std::filesystem::exists(filePath))
		return true;

	if (filePath.has_parent_path()) {
		std::error_code ec;
		std::filesystem::create_directories(filePath.parent_path(), ec);
	}

	// Write to temporary file first so crashes never corrupt the live database.
	std::filesystem::path tmpPath = filePath;
	tmpPath += ".tmp";
	{
		std::ofstream outFile(tmpPath, std::ios::binary | std::ios::trunc);
		if (!outFile.is_open() || !outFile) {
			error = "failed to open temporary YXDB file for writing: " + tmpPath.string();
			return false;
		}
		if (compressedSave) {
			std::ostringstream rawBuf(std::ios::binary);
			save_stream(rawBuf);
			if (!compress_lz4_bytes(rawBuf.str(), outFile, error)) {
				outFile.close();
				std::error_code ec;
				std::filesystem::remove(tmpPath, ec);
				return false;
			}
		} else {
			save_stream(outFile);
			if (!outFile.good()) {
				error = "failed writing uncompressed YXDB file: " + tmpPath.string();
				outFile.close();
				std::error_code ec;
				std::filesystem::remove(tmpPath, ec);
				return false;
			}
		}
	}

	if (numBackups > 0 && std::filesystem::exists(filePath)) {
		for (int i = numBackups; i > 0; --i) {
			const std::filesystem::path src = (i == 1) ? filePath : make_backup_path(filePath, i - 1);
			const std::filesystem::path dst = make_backup_path(filePath, i);
			std::error_code ec;
			if (std::filesystem::exists(src, ec)) {
				std::filesystem::remove(dst, ec);
				std::filesystem::rename(src, dst, ec);
			}
		}
	}

	std::error_code ec;
	std::filesystem::remove(filePath, ec);
	ec.clear();
	std::filesystem::rename(tmpPath, filePath, ec);
	if (ec) {
		error = "failed to finalize YXDB save to " + filePath.string() + ": " + ec.message();
		std::filesystem::remove(tmpPath, ec);
		return false;
	}

	dirty = false;
	return true;
}

bool YXDBStorage::get(const DBKey& key, DBRecord& record, DBRecordMask mask) const {
	std::shared_lock<std::shared_mutex> lock(mutex);
	const auto it = recordsMap.find(key);
	if (it == recordsMap.end())
		return false;
	record.update(it->second, mask);
	return true;
}

void YXDBStorage::set(const DBKey& key, const DBRecord& record, DBRecordMask mask) {
	std::unique_lock<std::shared_mutex> lock(mutex);
	auto it = recordsMap.find(key);
	if (it != recordsMap.end())
		it->second.update(record, mask);
	else
		recordsMap.emplace(key, record);
	dirty = true;
}

bool YXDBStorage::save_with_rule(const DBKey& key, const DBRecord& record, OverwriteRule rule, DBRecordMask mask) {
	std::unique_lock<std::shared_mutex> lock(mutex);
	auto it = recordsMap.find(key);
	if (it != recordsMap.end()) {
		if (!check_overwrite(it->second, record, rule))
			return false;
		it->second.update(record, mask);
	} else {
		recordsMap.emplace(key, record);
	}
	dirty = true;
	return true;
}

bool YXDBStorage::del(const DBKey& key) {
	std::unique_lock<std::shared_mutex> lock(mutex);
	const auto it = recordsMap.find(key);
	if (it == recordsMap.end())
		return false;
	recordsMap.erase(it);
	dirty = true;
	return true;
}

size_t YXDBStorage::size() const {
	std::shared_lock<std::shared_mutex> lock(mutex);
	return recordsMap.size();
}

bool YXDBStorage::is_dirty() const {
	std::shared_lock<std::shared_mutex> lock(mutex);
	return dirty;
}

bool DBClient::query(const Position& pos, DBRecord& out, Rule rule) {
	if (!storage)
		return false;

	const Key z = pos.key();
	CacheSlot& slot = cache[z & (CACHE_SIZE - 1)];
	if (slot.valid && slot.zobrist == z) {
		if (slot.hit)
			out = slot.record;
		return slot.hit;
	}

	const DBKey key = construct_key(pos, rule);
	DBRecord rec;
	const bool found = storage->get(key, rec, RECORD_MASK_ALL);
	slot.zobrist = z;
	slot.hit = found;
	slot.valid = true;
	if (found) {
		slot.record = rec;
		out = std::move(rec);
	}
	return found;
}

std::vector<std::pair<Square, DBRecord>> DBClient::query_children(const Position& pos, Rule rule) const {
	std::vector<std::pair<Square, DBRecord>> out;
	if (!storage)
		return out;

	const DBKey rawParent = construct_raw_key(pos, rule);
	const int n = pos.gameSize();
	for (int x = 0; x < n; ++x) {
		for (int y = 0; y < n; ++y) {
			const Square sq(x, y);
			if (pos[sq] != Empty)
				continue;
			const DBKey childKey = construct_child_key(rawParent, sq);
			DBRecord rec;
			if (storage->get(childKey, rec, RECORD_MASK_ALL))
				out.emplace_back(sq, std::move(rec));
		}
	}
	return out;
}

bool DBClient::save(const Position& pos, const DBRecord& record, OverwriteRule owRule, Rule rule, DBRecordMask mask) {
	if (!storage)
		return false;
	const DBKey key = construct_key(pos, rule);
	const bool written = storage->save_with_rule(key, record, owRule, mask);
	if (written) {
		const Key z = pos.key();
		CacheSlot& slot = cache[z & (CACHE_SIZE - 1)];
		slot.zobrist = z;
		slot.hit = true;
		slot.valid = true;
		slot.record = record;
	}
	return written;
}

std::string format_label(DBLabel label) {
	const DBLabel norm = normalize_label(label);
	switch (norm) {
	case LABEL_NULL:
		return "null";
	case LABEL_NONE:
		return "none";
	case LABEL_FORCEMOVE:
		return "!";
	case LABEL_WIN:
		return "w";
	case LABEL_LOSE:
		return "l";
	case LABEL_DRAW:
		return "d";
	case LABEL_BLOCKMOVE:
		return "x";
	default:
		return std::string(1, static_cast<char>(norm));
	}
}

bool parse_label(std::string_view token, DBLabel& out) {
	if (token == "null" || token == "NULL") {
		out = LABEL_NULL;
		return true;
	}
	if (token == "none" || token == "NONE" || token == "-") {
		out = LABEL_NONE;
		return true;
	}
	if (token.size() == 1) {
		const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(token[0])));
		if (c == '!' || c == 'w' || c == 'l' || c == 'd' || c == 'x') {
			out = static_cast<DBLabel>(c);
			return true;
		}
	}
	return false;
}

std::string format_bound(Bound bound) {
	switch (bound) {
	case BOUND_EXACT:
		return "exact";
	case BOUND_LOWER:
		return "lower";
	case BOUND_UPPER:
		return "upper";
	default:
		return "none";
	}
}

bool parse_bound(std::string_view token, Bound& out) {
	if (token == "exact") {
		out = BOUND_EXACT;
		return true;
	}
	if (token == "lower") {
		out = BOUND_LOWER;
		return true;
	}
	if (token == "upper") {
		out = BOUND_UPPER;
		return true;
	}
	if (token == "none") {
		out = BOUND_NONE;
		return true;
	}
	return false;
}

} // namespace Database
