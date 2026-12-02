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

        v, _ = mt.evaluate_review_verdict(
            [],
            {"non_functional_identical": False, "median_delta_pct": 0.1},
            {"sprt": {"status": "H1_ACCEPTED", "elo": 30.0, "llr": 3.0}, "audit": {"status": "FAIL", "summary": "x"}},
        )
        self.assertEqual(v, "BLOCKED_AUDIT_FAIL")

    def test_parse_search_info_takes_final_iteration(self):
        lines = [
            "info depth 6 seldepth 5 score cp -76 nodes 416 nps 208000 time 2 pv 4,7 9,7",
            "info depth 7 seldepth 5 score cp -116 upperbound nodes 788 nps 262666 time 3 pv 4,7 7,8",
            "info depth 9 seldepth 7 score cp -147 nodes 2000 nps 285714 time 7 pv 8,7 8,6 9,5",
            "info nodes 2000",
            "bestmove 8,7",
        ]
        info = mt.parse_search_info(lines)
        self.assertEqual((info["depth"], info["seldepth"], info["score"], info["nodes"]), (9, 7, -147, 2000))
        self.assertIsNone(info["bound"])
        self.assertEqual(info["pv"], ["8,7", "8,6", "9,5"])

    def test_rejudge_game_detects_forged_results(self):
        opening = ["7,7", "8,8"]
        black_five = opening + ["0,0", "14,14", "1,0", "14,13", "2,0", "14,12", "3,0", "14,11", "4,0"]
        winner, problems = mt.rejudge_game({"winner": "black", "plies": len(black_five), "moves": black_five}, opening)
        self.assertEqual((winner, problems), ("black", []))

        _, problems = mt.rejudge_game({"winner": "white", "moves": black_five}, opening)
        self.assertTrue(any("re-judged winner" in p for p in problems))

        _, problems = mt.rejudge_game({"winner": "black", "moves": black_five + ["5,5"]}, opening)
        self.assertTrue(any("continued" in p for p in problems))

        _, problems = mt.rejudge_game({"winner": None, "moves": opening + ["0,0", "0,0"]}, opening)
        self.assertTrue(any("occupied" in p for p in problems))

        _, problems = mt.rejudge_game({"winner": None, "moves": opening + ["0,0"]}, opening)
        self.assertTrue(any("non-full board" in p for p in problems))

    def test_audit_and_report_roundtrip_and_tamper_detection(self):
        import dataclasses
        import tempfile

        book = json.loads(mt.DEFAULT_STC_OPENINGS.read_text(encoding="utf-8"))["openings"]
        seed, n_pairs, budget = 7, 6, 5000
        schedule = list(book)
        mt.random.Random(seed).shuffle(schedule)

        def scripted_game(opening: list[str], first_mover_wins: bool, cand_black: bool) -> dict:
            used = set(opening)
            rows = [y for y in (0, 14, 1, 13) if not any(f"{x},{y}" in used for x in range(15))][:2]
            ya, yb = rows
            # The side to move first after the opening ("A") wins with 5 in a row, or blunders a gapped line.
            a_cols = [0, 1, 2, 3, 4] if first_mover_wins else [0, 1, 2, 3, 5]
            moves = list(opening)
            for k in range(5):
                moves.append(f"{a_cols[k]},{ya}")
                if first_mover_wins and k == 4:
                    break
                moves.append(f"{10 + k},{yb}")
            first_color = "black" if len(opening) % 2 == 0 else "white"
            other = "white" if first_color == "black" else "black"
            winner = first_color if first_mover_wins else other
            n_engine = len(moves) - len(opening)
            search = [{"depth": 8, "seldepth": 9, "score": 10 * k, "bound": None, "nodes": budget - k, "ms": 3.0, "pv": []} for k in range(n_engine)]
            return {"winner": winner, "end": "five", "plies": len(moves), "opening_plies": len(opening), "moves": moves, "search": search}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pairs = []
            pent, w, d, l = [0] * 5, 0, 0, 0
            for i in range(n_pairs):
                op = schedule[i]
                ga = scripted_game(op["moves"], i % 2 == 0, True)
                gb = scripted_game(op["moves"], i % 3 == 0, False)
                pa, pb = mt.cand_points(ga, "black"), mt.cand_points(gb, "white")
                pairs.append(
                    {
                        "pair_idx": i, "opening_id": op["id"], "opening_moves": op["moves"], "pair_bin": pa + pb,
                        "cand_wins": int(pa == 2) + int(pb == 2), "draws": 0, "cand_losses": int(pa == 0) + int(pb == 0),
                        "game_cand_black": ga, "game_cand_white": gb, "seq": i + 1, "elapsed_s": float(i),
                    }
                )
                pent[pa + pb] += 1
                w += pairs[-1]["cand_wins"]
                l += pairs[-1]["cand_losses"]
            (out / "games.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs), encoding="utf-8")
            st = mt.compute_pentanomial_sprt(pent, w, d, l, 0.0, 20.0)
            report = {
                "schema": "momoku-sprt-match-v2", "preset": "stc", "mode": "nodes", "nodes": budget, "movetime": 100,
                "elo0": 0.0, "elo1": 20.0, "alpha": 0.05, "beta": 0.05, "seed": seed, "min_pairs": 12,
                "planned_pairs": n_pairs, "workers": 2, "base": "/nonexistent/base", "base_sha256": "0" * 64,
                "cand": "/nonexistent/cand", "cand_sha256": "1" * 64, "nnue": None, "nnue_sha256": None,
                "openings": str(mt.DEFAULT_STC_OPENINGS), "openings_sha256": mt.sha256_file(mt.DEFAULT_STC_OPENINGS),
                "base_options": {"Threads": 1}, "cand_options": {"Threads": 1}, "git_rev": "test",
                "games_sha256": mt.sha256_file(out / "games.jsonl"),
                "sprt": dataclasses.asdict(dataclasses.replace(st, status="INCONCLUSIVE" if st.status == "running" else st.status)),
            }
            (out / "report.json").write_text(json.dumps(report), encoding="utf-8")

            audit = mt.audit_match_dir(out)
            failed = [c for c in audit["checks"] if c["status"] == "fail"]
            self.assertEqual(audit["status"], "PASS", failed)
            by_name = {c["name"]: c["status"] for c in audit["checks"]}
            for name in ("games_log_integrity", "opening_schedule", "pair_completeness", "game_rejudge", "search_budget", "sprt_recompute", "stopping_rule"):
                self.assertEqual(by_name[name], "pass", name)

            (out / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
            html = mt.render_match_html(out).read_text(encoding="utf-8")
            self.assertNotIn(mt.REPORT_DATA_PLACEHOLDER, html)
            self.assertIn('"audit":{"schema":"momoku-match-audit-v1"', html)

            # Forge: claim a better Elo in the summary
            forged = dict(report, sprt=dict(report["sprt"], elo=report["sprt"]["elo"] + 25))
            (out / "report.json").write_text(json.dumps(forged), encoding="utf-8")
            self.assertEqual(mt.audit_match_dir(out)["status"], "FAIL")

            # Forge: silently drop a losing pair and re-sign the log + summary consistently
            kept = [p for p in pairs if p["pair_bin"] > 0][: n_pairs - 1]
            (out / "games.jsonl").write_text("".join(json.dumps(p) + "\n" for p in kept), encoding="utf-8")
            pent2 = [0] * 5
            for p in kept:
                pent2[p["pair_bin"]] += 1
            st2 = mt.compute_pentanomial_sprt(
                pent2, sum(p["cand_wins"] for p in kept), 0, sum(p["cand_losses"] for p in kept), 0.0, 20.0
            )
            resigned = dict(
                report,
                games_sha256=mt.sha256_file(out / "games.jsonl"),
                sprt=dataclasses.asdict(dataclasses.replace(st2, status="INCONCLUSIVE")),
            )
            (out / "report.json").write_text(json.dumps(resigned), encoding="utf-8")
            audit = mt.audit_match_dir(out)
            self.assertEqual(audit["status"], "FAIL")
            self.assertEqual({c["name"]: c["status"] for c in audit["checks"]}["pair_completeness"], "fail")


if __name__ == "__main__":
    unittest.main()
