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

#include "tt.h"
#include "misc.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int TT_BUCKET_ENTRIES = 5;
constexpr int TT_MOVE_BITS = 10;
constexpr uint16_t TT_MOVE_MASK = (1U << TT_MOVE_BITS) - 1;
constexpr int TT_BOUND_SHIFT = 13;
constexpr int TT_PV_SHIFT = 15;

union TTEntryPayload {
	struct Fields {
		int16_t value;
		int16_t eval;
		uint16_t flagsMove;
		uint8_t depth;
		uint8_t generation;
	} fields;
	uint32_t words[2];
};

static_assert(sizeof(TTEntryPayload) == 8, "TT payload must use eight bytes");

} // namespace

// A TT entry uses a 32-bit checksum of its complete payload rather than a
// short partial key. A concurrent torn read normally fails the checksum and is
// treated as a miss; a valid entry remains only twelve bytes.
struct TTEntry {
  private:
	friend class TranspositionTable;
	friend struct TTWriter;

	uint32_t key32 = 0;
	TTEntryPayload payload{};

	uint32_t key() const {
		return key32 ^ payload.words[0] ^ payload.words[1];
	}
	bool occupied() const {
		return payload.fields.depth != 0;
	}
	int depth() const {
		return int(payload.fields.depth) + DEPTH_ENTRY_OFFSET;
	}
	uint8_t age(uint8_t currentGeneration) const {
		return uint8_t(currentGeneration - payload.fields.generation);
	}
	int replacement_score(uint8_t currentGeneration) const {
		return int(payload.fields.depth) - int(age(currentGeneration));
	}
	Square move() const {
		return Square(int(payload.fields.flagsMove & TT_MOVE_MASK));
	}
	Bound bound() const {
		return Bound((payload.fields.flagsMove >> TT_BOUND_SHIFT) & 0x3);
	}
	bool is_pv() const {
		return bool(payload.fields.flagsMove >> TT_PV_SHIFT);
	}
	void refresh_generation(uint8_t currentGeneration) {
		const uint32_t oldWord = payload.words[1];
		payload.fields.generation = currentGeneration;
		key32 ^= oldWord ^ payload.words[1];
	}
	void refresh_move(Square move) {
		const uint32_t oldWord = payload.words[1];
		payload.fields.flagsMove = (payload.fields.flagsMove & ~TT_MOVE_MASK) | uint16_t(move._sq);
		key32 ^= oldWord ^ payload.words[1];
	}

  public:
	TTData read() const {
		return TTData{move(), Value(payload.fields.value), Value(payload.fields.eval), depth(), bound(), is_pv()};
	}
	void save(Key key, Value value, bool pv, Bound bound, int depth, Square move, Value eval, uint8_t generation);
};

static_assert(sizeof(TTEntry) == 12, "TT entry must use twelve bytes");

struct TTBucket {
	TTEntry entry[TT_BUCKET_ENTRIES];
	char padding[4];
};

static_assert(sizeof(TTBucket) == 64, "TT bucket must occupy one cache line");

void TTEntry::save(Key key, Value value, bool pv, Bound bound, int depth, Square move, Value eval, uint8_t generation) {

	const TTEntry previous = *this;
	const uint32_t newKey = uint32_t(key);
	const bool sameKey = previous.occupied() && previous.key() == newKey;

	if (sameKey && move != Square::NONE)
		refresh_move(move);

	// Keep a substantially deeper non-exact entry for the same position.
	if (bound != BOUND_EXACT && sameKey && depth + 2 < previous.depth())
		return;

	if (move == Square::NONE && sameKey)
		move = previous.move();

	assert(depth > DEPTH_ENTRY_OFFSET && depth < DEPTH_ENTRY_OFFSET + 256);
	assert(move._sq >= 0 && move._sq <= TT_MOVE_MASK);
	assert(value >= -VALUE_INFINITE && value <= VALUE_NONE);
	assert(eval >= -VALUE_INFINITE && eval <= VALUE_NONE);

	TTEntry replacement{};
	replacement.payload.fields.value = int16_t(value);
	replacement.payload.fields.eval = int16_t(eval);
	replacement.payload.fields.flagsMove =
		uint16_t(move._sq) | uint16_t(bound) << TT_BOUND_SHIFT | uint16_t(pv) << TT_PV_SHIFT;
	replacement.payload.fields.depth = uint8_t(depth - DEPTH_ENTRY_OFFSET);
	replacement.payload.fields.generation = generation;
	replacement.key32 = newKey ^ replacement.payload.words[0] ^ replacement.payload.words[1];

	*this = replacement;
}

TTWriter::TTWriter(TTEntry* entry) : entry(entry) {}

void TTWriter::write(Key key, Value value, bool pv, Bound bound, int depth, Square move, Value eval,
					 uint8_t generation) {
	entry->save(key, value, pv, bound, depth, move, eval, generation);
}

void TranspositionTable::resize(size_t bytes) {

	const size_t requestedBuckets = std::max<size_t>(bytes / sizeof(TTBucket), 1);
	if (table && requestedBuckets == bucketCount)
		return;

	aligned_large_pages_free(table);
	table = nullptr;
	bucketCount = 0;

	for (size_t candidateBuckets = requestedBuckets; candidateBuckets; candidateBuckets /= 2) {
		const size_t allocationSize = candidateBuckets * sizeof(TTBucket);
		table = static_cast<TTBucket*>(aligned_large_pages_alloc(allocationSize));
		if (table) {
			bucketCount = candidateBuckets;
			break;
		}
	}

	if (!table) {
		std::cerr << "Failed to allocate a transposition table for " << bytes << " bytes." << std::endl;
		std::exit(EXIT_FAILURE);
	}

	clear();
}

void TranspositionTable::clear() {
	generation8 = 0;
	if (table && bucketCount)
		std::memset(table, 0, bucketCount * sizeof(TTBucket));
}

int TranspositionTable::hashfull(int maxAge) const {

	if (!table || !bucketCount)
		return 0;

	const size_t sampleBuckets = std::min<size_t>(1'000, bucketCount);
	size_t occupied = 0;
	for (size_t index = 0; index < sampleBuckets; ++index) {
		for (int slot = 0; slot < TT_BUCKET_ENTRIES; ++slot) {
			const TTEntry entry = table[index].entry[slot];
			occupied += entry.occupied() && entry.age(generation8) <= maxAge;
		}
	}

	return int(occupied * 1000 / (sampleBuckets * TT_BUCKET_ENTRIES));
}

void TranspositionTable::new_search() {
	++generation8;
}

uint8_t TranspositionTable::generation() const {
	return generation8;
}

std::tuple<bool, TTData, TTWriter> TranspositionTable::probe(Key key) const {

	TTEntry* const entries = first_entry(key);
	const uint32_t key32 = uint32_t(key);
	TTEntry* replacement = &entries[0];
	int replacementScore = replacement->replacement_score(generation8);

	for (int slot = 0; slot < TT_BUCKET_ENTRIES; ++slot) {
		const TTEntry snapshot = entries[slot];
		if (snapshot.occupied() && snapshot.key() == key32) {
			entries[slot].refresh_generation(generation8);
			return {true, snapshot.read(), TTWriter(&entries[slot])};
		}

		const int score = snapshot.replacement_score(generation8);
		if (score < replacementScore) {
			replacement = &entries[slot];
			replacementScore = score;
		}
	}

	return {false, TTData{Square::NONE, VALUE_NONE, VALUE_NONE, DEPTH_ENTRY_OFFSET, BOUND_NONE, false},
			TTWriter(replacement)};
}

TTEntry* TranspositionTable::first_entry(Key key) const {
	return table[mulhi64(key, bucketCount)].entry;
}
