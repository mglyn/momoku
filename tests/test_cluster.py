#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit and end-to-end tests for Momoku's cross-platform distributed cluster."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from urllib import error as urlerror
from urllib import request as urlrequest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import momoku_cluster as mc  # noqa: E402
import momoku_tune as mt  # noqa: E402


def write_tiny_openings(path: Path, count: int = 8) -> Path:
    openings = [
        {"id": f"op_{i:02d}", "moves": ["7,7", f"{7 + (i % 3) - 1},{8 + (i // 3)}"]}
        for i in range(count)
    ]
    path.write_text(json.dumps({"openings": openings}), encoding="utf-8")
    return path


class ClusterUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.book = write_tiny_openings(self.tmp_path / "book.json", 12)
        self.store = mc.ClusterStore(self.tmp_path / "cluster.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_sprt_ordered_prefix_and_early_stop(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "prefix-test",
                "preset": "stc",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "movetime": 50,
                "openings": str(self.book),
                "min_pairs": 4,
                "max_pairs": 12,
                "elo0": 0.0,
                "elo1": 20.0,
                "batch_size": 2,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        c1 = self.store.claim_tasks("w1", max_tasks=2, max_threads=4)
        c2 = self.store.claim_tasks("w2", max_tasks=2, max_threads=4)
        self.assertEqual([t["task_idx"] for t in c1["tasks"]], [0, 1])
        self.assertEqual([t["task_idx"] for t in c2["tasks"]], [2, 3])

        # Submit out-of-order tasks 2 & 3 first: prefix must stay 0!
        self.store.submit_results(
            "w2",
            jid,
            [
                {"task_idx": 2, "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
                {"task_idx": 3, "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
            ],
        )
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["done_tasks"], 2)
        self.assertEqual(detail["prefix_pairs"], 0)
        self.assertEqual(detail["sprt"]["pairs"], 0)

        # Now submit tasks 0 & 1: prefix jumps to 4 and updates SPRT!
        self.store.submit_results(
            "w1",
            jid,
            [
                {"task_idx": 0, "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
                {"task_idx": 1, "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
            ],
        )
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["prefix_pairs"], 4)
        self.assertEqual(detail["sprt"]["wins"], 8)
        self.assertEqual(len(detail["trajectory"]), 4)

    def test_spot_vm_lease_expiration_and_requeue(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "spot-requeue",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "batch_size": 2,
                "lease_ttl_s": 30.0,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        c1 = self.store.claim_tasks("spot-1", max_tasks=2, max_threads=2)
        self.assertEqual([t["task_idx"] for t in c1["tasks"]], [0, 1])

        # Simulate spot VM dying and lease expiring in SQLite
        with self.store._lock:
            self.store.conn.execute(
                "UPDATE tasks SET lease_expires_at = ? WHERE job_id = ? AND state = 'leased'",
                (time.time() - 5.0, jid),
            )
            self.store.conn.commit()

        c2 = self.store.claim_tasks("spot-2", max_tasks=2, max_threads=2)
        self.assertEqual([t["task_idx"] for t in c2["tasks"]], [0, 1])

    def test_multithread_job_filtering(self) -> None:
        self.store.create_sprt_job(
            {
                "name": "smp-4t",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "clock",
                "tc": "10+0.1",
                "threads": 4,
                "openings": str(self.book),
                "max_pairs": 6,
                "batch_size": 2,
                "no_nnue": True,
            }
        )
        # 2-thread worker cannot claim a 4-thread job
        c_small = self.store.claim_tasks("small-2t", max_tasks=4, max_threads=2)
        self.assertIsNone(c_small["job"])
        # 8-thread worker claims up to (8 // 4) * batch_size = 4 tasks
        c_big = self.store.claim_tasks("big-8t", max_tasks=10, max_threads=8)
        self.assertIsNotNone(c_big["job"])
        self.assertEqual(len(c_big["tasks"]), 4)

    def test_fault_invalidates_sprt(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "fault-check",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "clock",
                "tc": "10+0.1",
                "openings": str(self.book),
                "max_pairs": 4,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        self.store.claim_tasks("w1", max_tasks=2, max_threads=2)
        resp = self.store.submit_results(
            "w1", jid, [{"task_idx": 0, "pair_bin": 0, "wins": 0, "draws": 0, "losses": 2, "forfeit": {"side": "black"}}]
        )
        self.assertEqual(resp["job_status"], "INVALID")
        self.assertIn("time_forfeit", self.store.get_job_detail(jid)["fault_reason"])

    def test_tournament_bradley_terry_and_crosstable(self) -> None:
        participants = [
            mc.parse_participant_spec("v1-1T|ref1|Threads=1"),
            mc.parse_participant_spec("v2-2T|ref2|Threads=2"),
            mc.parse_participant_spec("v3-4T|ref3|Threads=4"),
        ]
        created = self.store.create_tournament_job(
            {
                "name": "scaling-ladder",
                "format": "round-robin",
                "participants": participants,
                "pairs_per_matchup": 2,
                "mode": "clock",
                "tc": "10+0.1",
                "openings": str(self.book),
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        self.assertEqual(created["total_tasks"], 6)  # 3 matchups * 2 pairs

        claim = self.store.claim_tasks("w-4t", max_tasks=10, max_threads=8)
        self.assertEqual(len(claim["tasks"]), 4)  # (8 // 4) * batch_size(2)
        claim2 = self.store.claim_tasks("w-4t", max_tasks=10, max_threads=8)
        all_tasks = claim["tasks"] + claim2["tasks"]
        self.assertEqual(len(all_tasks), 6)

        # Make v3-4T beat everyone, v2-2T beat v1-1T
        # Matchups: 0=(0 vs 1), 1=(0 vs 2), 2=(1 vs 2)
        results = []
        for t in all_tasks:
            mid = t["matchup_id"]
            if mid == 0:  # p1=v1 vs p2=v2 -> v2 wins 2-0 (p1 loses)
                results.append({"task_idx": t["task_idx"], "matchup_id": mid, "pair_bin": 0, "wins": 0, "draws": 0, "losses": 2})
            elif mid == 1:  # p1=v1 vs p2=v3 -> v3 wins 2-0
                results.append({"task_idx": t["task_idx"], "matchup_id": mid, "pair_bin": 0, "wins": 0, "draws": 0, "losses": 2})
            else:  # p1=v2 vs p2=v3 -> v3 wins 1.5-0.5
                results.append({"task_idx": t["task_idx"], "matchup_id": mid, "pair_bin": 1, "wins": 0, "draws": 1, "losses": 1})

        resp = self.store.submit_results("w-4t", jid, results)
        self.assertEqual(resp["job_status"], "COMPLETED")
        detail = self.store.get_job_detail(jid)
        rankings = detail["tournament"]["rankings"]
        self.assertEqual([r["label"] for r in rankings], ["v3-4T", "v2-2T", "v1-1T"])
        self.assertEqual(rankings[2]["elo"], 0.0)  # anchored at participant 0 (v1-1T)
        self.assertGreater(rankings[0]["elo"], rankings[1]["elo"])
        self.assertGreater(rankings[1]["elo"], rankings[2]["elo"])


class ClusterHTTPAndEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.book = write_tiny_openings(self.tmp_path / "book.json", 6)
        self.token = "secret-test-token"
        self.store = mc.ClusterStore(self.tmp_path / "http_cluster.db")
        self.srv = mc.ClusterHTTPServer(("127.0.0.1", 0), self.store, self.token)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.store.close()
        self.tmp.cleanup()

    def test_dashboard_html_and_auth(self) -> None:
        with urlrequest.urlopen(self.url + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Momoku 多节点评测与锦标赛看板", html)
        ov = mc.http_json(self.url, "/api/overview")
        self.assertEqual(ov["stats"]["online_workers"], 0)

        # Unauthorized POST must return 401
        with self.assertRaises(RuntimeError) as ctx:
            mc.http_json(self.url, "/api/jobs", "POST", {"kind": "sprt"}, token="wrong")
        self.assertIn("401", str(ctx.exception))

        # Authorized POST succeeds
        out = mc.http_json(
            self.url,
            "/api/jobs",
            "POST",
            {
                "kind": "sprt",
                "name": "auth-ok",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "no_nnue": True,
            },
            token=self.token,
        )
        self.assertIn("job_id", out)

        # Cancel via API
        can = mc.http_json(self.url, f"/api/jobs/{out['job_id']}/cancel", "POST", {}, token=self.token)
        self.assertEqual(can["status"], "CANCELLED")

    def test_worker_end_to_end_with_mocked_pair_runner(self) -> None:
        # Submit a 2-participant tournament with 2 pairs and run a real ClusterWorker against HTTP server
        out = mc.http_json(
            self.url,
            "/api/jobs",
            "POST",
            {
                "kind": "tournament",
                "name": "e2e-mini",
                "format": "round-robin",
                "participants": [
                    {"label": "engA", "ref": "engA", "threads": 1, "opts": {}},
                    {"label": "engB", "ref": "engB", "threads": 1, "opts": {}},
                ],
                "pairs_per_matchup": 2,
                "mode": "movetime",
                "movetime": 10,
                "openings": str(self.book),
                "no_nnue": True,
                "no_tc_scaling": True,
            },
            token=self.token,
        )
        jid = out["job_id"]
        dummy_bin = self.tmp_path / ("dummy.exe" if sys.platform == "win32" else "dummy")
        dummy_bin.write_bytes(b"mock-binary")

        orig_play = mt.play_opening_pair

        def fake_play_opening_pair(**kwargs: object) -> dict[str, object]:
            return {
                "pair_idx": kwargs["pair_idx"],
                "opening_id": kwargs["opening"]["id"],  # type: ignore[index]
                "opening_moves": kwargs["opening"]["moves"],  # type: ignore[index]
                "pair_bin": 3,
                "cand_wins": 1,
                "draws": 1,
                "cand_losses": 0,
                "game_cand_black": {"winner": "black", "end": "five", "forfeit": None, "plies": 30, "search": [{"depth": 10, "nodes": 5000, "ms": 10.0}]},
                "game_cand_white": {"winner": None, "end": "draw_adj", "forfeit": None, "plies": 108, "search": [{"depth": 11, "nodes": 6000, "ms": 10.0}]},
            }

        mt.play_opening_pair = fake_play_opening_pair  # type: ignore[assignment]
        try:
            args = mc.build_parser().parse_args(
                [
                    "worker",
                    "--server", self.url,
                    "--token", self.token,
                    "--name", "test-node",
                    "--work-dir", str(self.tmp_path / "work"),
                    "--local-bin", f"engA={dummy_bin}",
                    "--local-bin", f"engB={dummy_bin}",
                    "--max-threads", "2",
                    "--slots", "2",
                    "--poll", "0.05",
                    "--no-tc-scaling",
                    "--max-loops", "3",
                ]
            )
            mc.ClusterWorker(args).run()
        finally:
            mt.play_opening_pair = orig_play  # type: ignore[assignment]

        detail = mc.http_json(self.url, f"/api/jobs/{jid}")
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertEqual(detail["done_tasks"], 2)
        self.assertEqual(detail["tournament"]["rankings"][0]["label"], "engA")
        ov = mc.http_json(self.url, "/api/overview")
        self.assertEqual(ov["stats"]["online_workers"], 1)
        self.assertEqual(ov["workers"][0]["pairs_done"], 2)


if __name__ == "__main__":
    unittest.main()
