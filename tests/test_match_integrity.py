# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for clock isolation, evidence binding and scheduled SPRT."""
import contextlib
import io
import json
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import momoku_tune as mt


def candidate_win(color):
    # Both games are legal and end at the first five. The opponent never has a four.
    moves = []
    for x in range(5):
        for side in ("black", "white"):
            moves.append(f"{x},0" if side == color else f"{2*x},14")
            if x == 4 and side == color:
                return {"end": "five", "winner": color, "opening_plies": 0, "plies": len(moves), "moves": moves,
                        "search": [{"ms": 1, "nodes": 1, "pv": []} for _ in moves]}


def winning_pair(idx, opening, *unused):
    return {"pair_idx": idx, "opening_id": opening["id"], "opening_moves": [], "pair_bin": 4,
            "cand_wins": 2, "draws": 0, "cand_losses": 0,
            "game_cand_black": candidate_win("black"), "game_cand_white": candidate_win("white")}


class MatchIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = self.root / "book.json"
        self.book.write_text(json.dumps({"openings": [{"id": str(i), "moves": []} for i in range(40)]}))
        self.parser = mt.build_parser()

    def match(self, name, worker, *extra):
        out = self.root / name
        args = self.parser.parse_args(["match", "--base", sys.executable, "--mode", "nodes", "--no-nnue",
                                       "--openings", str(self.book), "--output", str(out), "--workers", "4",
                                       "--min-pairs", "2", "--elo1", "200", *extra])
        with patch.object(mt, "play_opening_pair", side_effect=worker), contextlib.redirect_stdout(io.StringIO()):
            return mt.cmd_match(args), out

    def test_result_order_is_independent_of_finishing_order(self):
        later_finished = threading.Event()
        def slow_first(idx, opening, *args):
            if idx == 0:
                self.assertTrue(later_finished.wait(3))
            else:
                later_finished.set()
            return winning_pair(idx, opening)
        rc, parallel = self.match("parallel", slow_first)
        self.assertEqual(rc, 0)
        rc, serial = self.match("serial", winning_pair, "--workers", "1")
        self.assertEqual(rc, 0)
        a, b = [json.loads((p / "report.json").read_text()) for p in (parallel, serial)]
        self.assertEqual(a["sprt"], b["sprt"])
        self.assertEqual(a["sprt"]["status"], "H1_ACCEPTED")
        pairs = [json.loads(line) for line in (parallel / "games.jsonl").read_text().splitlines()]
        self.assertEqual([p["pair_idx"] for p in pairs], list(range(len(pairs))))
        with self.assertRaises(FileExistsError):
            self.match("parallel", winning_pair)
        pairs.reverse()
        (parallel / "games.jsonl").write_text("".join(json.dumps(p)+"\n" for p in pairs))
        failed = [c["name"] for c in mt.audit_match_dir(parallel)["checks"] if c["status"] == "fail"]
        self.assertIn("pair_completeness", failed)

    def test_short_cap_and_corrupt_or_partial_evidence_do_not_certify(self):
        rc, out = self.match("short", winning_pair, "--min-pairs", "20", "--max-pairs", "10")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads((out/"report.json").read_text())["sprt"]["status"], "INCONCLUSIVE")
        report = json.loads((out / "report.json").read_text())
        report["sprt"]["elo"] = float("nan")
        (out / "report.json").write_text(json.dumps(report))
        self.assertEqual(mt.audit_match_dir(out)["status"], "FAIL")
        (out / "report.json").unlink()
        args = self.parser.parse_args(["verify-games","--dir",str(out),"--no-write"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertNotEqual(mt.cmd_verify_games(args), 0)

    def test_worker_fault_retains_evidence_and_fails(self):
        def broken(idx, op, *args):
            if idx == 1:
                raise RuntimeError("engine exited")
            return winning_pair(idx, op)
        with contextlib.redirect_stderr(io.StringIO()):
            rc, out = self.match("fault", broken)
        self.assertNotEqual(rc, 0)
        report = json.loads((out/"report.json").read_text())
        self.assertEqual(report["sprt"]["status"], "INVALID")
        self.assertEqual(report["sprt"]["pairs"], 1)
        self.assertIn("pair 1", report["run_errors"][0])
        self.assertEqual(mt.audit_match_dir(out)["status"], "FAIL")

    def test_clock_forfeit_invalidates_even_without_output(self):
        def flagged(idx, opening, *args):
            pair = winning_pair(idx, opening)
            pair["game_cand_white"] = {
                "end": "time_forfeit", "winner": "white", "plies": 0, "opening_plies": 0,
                "moves": [], "search": [], "forfeit": {"side": "black", "ms": 1010, "clock_before": 1000},
            }
            # Supply genuine, clock-consistent telemetry on the other half of the pair.
            for step, info in enumerate(pair["game_cand_black"]["search"]):
                info["clock"] = 1000 - (step // 2 + 1)
            return pair

        options = ("--mode", "clock", "--tc", "1+0", "--no-tc-scaling", "--workers", "1")
        with patch.object(mt, "probe_clock_support"), contextlib.redirect_stderr(io.StringIO()):
            rc, out = self.match("flag", flagged, *options)
            self.assertNotEqual(rc, 0)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual((report["time_forfeits"], report["sprt"]["pairs"], report["sprt"]["status"]), (1, 1, "INVALID"))
            checks = {c["name"]: c["status"] for c in mt.audit_match_dir(out)["checks"]}
            self.assertEqual(checks["time_forfeits"], "fail")
            self.assertEqual(checks["game_rejudge"], "pass")
            args = self.parser.parse_args(["match", "--base", sys.executable, "--no-nnue", "--openings", str(self.book), *options])
            with patch.object(mt, "play_opening_pair", side_effect=flagged), contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(mt.cmd_match(args), 0)

    def test_gate_checks_measured_clock_and_equal_resources(self):
        preset = mt.PRESETS["stc"]
        opts = {"Threads": 1, "Hash": 32}
        report = {**preset, "preset": "stc", "mode": "clock", "tc_ms": [10000, 100], "workers": 4, "hash_mb": 32,
                  "openings_sha256": mt.sha256_file(preset["openings"]), "base_options": opts, "cand_options": opts,
                  "reference_nps": mt.REFERENCE_NPS["classical"],
                  "nps_probe": {"median_nps": mt.REFERENCE_NPS["classical"], "concurrency": 4}}
        self.assertEqual(mt.gate_configuration(report, "stc", preset["openings"]), [])
        report.update(tc_ms=[1000, 10], cand_options={"Threads": 2, "Hash": 32})
        self.assertEqual(len(mt.gate_configuration(report, "stc", preset["openings"])), 2)

    def test_extra_bestmove_is_a_protocol_fault(self):
        eng = object.__new__(mt.UciEngine)
        eng.timeout = 1
        eng._lines = queue.Queue()
        eng._lines.put(("bestmove 0,0", 1.0))
        eng._lines.put(("readyok", 2.0))
        with self.assertRaisesRegex(RuntimeError, "unexpected bestmove"):
            eng.wait("readyok")

    def test_speed_gate_checks_every_round(self):
        args = self.parser.parse_args(["bench-ab", "--base", sys.executable, "--cand", sys.executable,
                                       "--rounds", "3", "--output", str(self.root/"ab.json")])
        results = [{"signature": s, "nodes": 50, "nps": 100} for s in "aabaaaaa"]
        with patch.object(mt, "run_builtin_bench_once", side_effect=results), contextlib.redirect_stdout(io.StringIO()):
            mt.cmd_bench_ab(args)
        self.assertFalse(json.loads((self.root/"ab.json").read_text())["non_functional_identical"])

    def test_held_out_spsa_and_missing_audit(self):
        args = self.parser.parse_args(["spsa", "--engine", sys.executable, "--openings", str(mt.DEFAULT_LTC_OPENINGS),
                                       "--output", str(self.root)])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            mt.cmd_spsa(args)
        verdict, _ = mt.evaluate_review_verdict([], None, {"sprt": {"status": "H1_ACCEPTED", "elo": 99, "llr": 5}})
        self.assertEqual(verdict, "BLOCKED_AUDIT_FAIL")
