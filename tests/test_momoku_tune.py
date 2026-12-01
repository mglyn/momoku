# SPDX-License-Identifier: GPL-3.0-only
#
# Copyright (C) 2024-2026 Momoku contributors
#
# This file is part of Momoku.
"""Unit tests for Momoku's Stockfish-style Pentanomial SPRT, win checker, and frozen opening books."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import momoku_tune as mt  # noqa: E402


def d4_canonical(moves: list[tuple[int, int]], n: int = 15):
    def transforms(x: int, y: int):
        return (
            (x, y),
            (y, x),
            (n - 1 - x, y),
            (x, n - 1 - y),
            (n - 1 - x, n - 1 - y),
            (n - 1 - y, x),
            (y, n - 1 - x),
            (n - 1 - y, n - 1 - x),
        )

    blacks = moves[0::2]
    whites = moves[1::2]
    best = None
    for t in range(8):
        b = tuple(sorted(transforms(x, y)[t] for x, y in blacks))
        w = tuple(sorted(transforms(x, y)[t] for x, y in whites))
        key = (len(moves), b, w)
        if best is None or key < best:
            best = key
    return best


class TestMomokuTune(unittest.TestCase):
    def test_freestyle_win_detection(self):
        # 5 in a row horizontal for Black
        moves = [(3, 7), (0, 0), (4, 7), (0, 1), (5, 7), (0, 2), (6, 7), (0, 3), (7, 7)]
        self.assertTrue(mt.is_freestyle_win(moves))
        # Overline (6 in a row) is also a win in freestyle
        overline = [(2, 7), (0, 0), (3, 7), (0, 1), (4, 7), (0, 2), (6, 7), (0, 3), (7, 7), (0, 4), (5, 7)]
        self.assertTrue(mt.is_freestyle_win(overline))
        # 4 in a row is not a win
        self.assertFalse(mt.is_freestyle_win(moves[:-1]))

    def test_pentanomial_sprt_clear_gain(self):
        # Strong positive pair score over 128 pairs: accepts [0, +20]
        stats = mt.compute_pentanomial_sprt(
            pentanomial=[12, 4, 60, 8, 44],
            wins=156,
            draws=12,
            losses=88,
            elo0=0.0,
            elo1=20.0,
        )
        self.assertGreater(stats.elo, 50.0)
        self.assertGreater(stats.llr, stats.upper_bound)
        self.assertEqual(stats.status, "H1_ACCEPTED")
        self.assertGreater(stats.los, 0.99)

    def test_pentanomial_sprt_clear_regression(self):
        stats = mt.compute_pentanomial_sprt(
            pentanomial=[44, 8, 60, 4, 12],
            wins=88,
            draws=12,
            losses=156,
            elo0=0.0,
            elo1=20.0,
        )
        self.assertLess(stats.elo, -50.0)
        self.assertLess(stats.llr, stats.lower_bound)
        self.assertEqual(stats.status, "H0_REJECTED")
        self.assertLess(stats.los, 0.01)

    def test_pentanomial_sprt_equal_simplification(self):
        # Perfectly equal engines with realistic low pair variance over 256 pairs accept non-regression [-15, +2]
        stats = mt.compute_pentanomial_sprt(
            pentanomial=[6, 0, 244, 0, 6],
            wins=256,
            draws=0,
            losses=256,
            elo0=-15.0,
            elo1=2.0,
        )
        self.assertAlmostEqual(stats.elo, 0.0, places=5)
        self.assertGreater(stats.llr, stats.upper_bound)
        self.assertEqual(stats.status, "H1_ACCEPTED")
        self.assertTrue(math.isfinite(stats.nelo))

    def test_frozen_opening_books_valid_and_d4_disjoint(self):
        stc = json.loads(mt.DEFAULT_STC_OPENINGS.read_text(encoding="utf-8"))
        ltc = json.loads(mt.DEFAULT_LTC_OPENINGS.read_text(encoding="utf-8"))

        self.assertEqual(stc["count"], 256)
        self.assertEqual(ltc["count"], 256)
        self.assertEqual(stc["count"], len(stc["openings"]))
        self.assertEqual(ltc["count"], len(ltc["openings"]))

        def extract_keys(book):
            keys = set()
            ids = set()
            for item in book["openings"]:
                self.assertNotIn(item["id"], ids)
                ids.add(item["id"])
                coords = [tuple(map(int, m.split(","))) for m in item["moves"]]
                self.assertGreaterEqual(len(coords), 1)
                self.assertEqual(len(coords), len(set(coords)))
                for x, y in coords:
                    self.assertTrue(0 <= x < 15 and 0 <= y < 15)
                key = d4_canonical(coords)
                self.assertNotIn(key, keys, f"Duplicate D4 opening in book: {item['id']}")
                keys.add(key)
            return keys

        stc_keys = extract_keys(stc)
        ltc_keys = extract_keys(ltc)
        self.assertTrue(
            stc_keys.isdisjoint(ltc_keys),
            f"STC and LTC books overlap on {len(stc_keys & ltc_keys)} D4-equivalent openings!",
        )

    def test_review_verdict_logic(self):
        v, _ = mt.evaluate_review_verdict(["VERSION modified"], None, None)
        self.assertEqual(v, "BLOCKED_GUARDRAIL")

        v, _ = mt.evaluate_review_verdict([], {"non_functional_identical": True, "median_delta_pct": 2.4}, None)
        self.assertEqual(v, "APPROVE_NFC_PERF")

        v, _ = mt.evaluate_review_verdict([], {"non_functional_identical": True, "median_delta_pct": -2.1}, None)
        self.assertEqual(v, "REJECT_NFC_SLOWDOWN")

        v, _ = mt.evaluate_review_verdict(
            [],
            {"non_functional_identical": False, "median_delta_pct": -0.3},
            {"sprt": {"status": "H1_ACCEPTED", "elo": 24.5, "llr": 3.01}},
        )
        self.assertEqual(v, "APPROVE_SPRT_PASS")

        v, _ = mt.evaluate_review_verdict(
            [],
            {"non_functional_identical": False, "median_delta_pct": 0.1},
            {"sprt": {"status": "H0_REJECTED", "elo": -12.0, "llr": -3.05}},
        )
        self.assertEqual(v, "REJECT_SPRT_FAIL")


if __name__ == "__main__":
    unittest.main()
