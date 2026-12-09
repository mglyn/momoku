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
from urllib import request as urlrequest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import momoku_cluster as mc  # noqa: E402
import momoku_tune as mt  # noqa: E402


def write_tiny_openings(path: Path, count: int = 8) -> Path:
    openings = [
        {"id": f"op_{i:02d}", "moves": ["7,7", f"{(i % 13) + 1},{((i // 13) % 13) + 1}"]}
        for i in range(count)
    ]
    path.write_text(json.dumps({"openings": openings}), encoding="utf-8")
    return path


class ClusterUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.book = write_tiny_openings(self.tmp_path / "book.json", 64)
        self.store = mc.ClusterStore(self.tmp_path / "cluster.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_sprt_ordered_prefix_and_incremental_computation(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "prefix-inc-test",
                "preset": "stc",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "movetime": 50,
                "openings": str(self.book),
                "min_pairs": 30,
                "max_pairs": 30,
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
                {"task_idx": 2, "lease_epoch": c2["tasks"][0]["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
                {"task_idx": 3, "lease_epoch": c2["tasks"][1]["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
            ],
        )
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["done_tasks"], 2)
        self.assertEqual(detail["prefix_pairs"], 0)
        self.assertEqual(detail["sprt"]["pairs"], 0)

        # Count calls to compute_pentanomial_sprt while advancing 24 sequential pairs: must be O(N), not O(N^2)!
        orig_sprt = mt.compute_pentanomial_sprt
        call_count = 0

        def counting_sprt(*args: object, **kwargs: object) -> object:
            nonlocal call_count
            call_count += 1
            return orig_sprt(*args, **kwargs)  # type: ignore[arg-type]

        mt.compute_pentanomial_sprt = counting_sprt  # type: ignore[assignment]
        try:
            self.store.submit_results(
                "w1",
                jid,
                [
                    {"task_idx": 0, "lease_epoch": c1["tasks"][0]["lease_epoch"], "pair_bin": 2, "wins": 0, "draws": 2, "losses": 0},
                    {"task_idx": 1, "lease_epoch": c1["tasks"][1]["lease_epoch"], "pair_bin": 2, "wins": 0, "draws": 2, "losses": 0},
                ],
            )
            for _ in range(20):
                cl = self.store.claim_tasks("w1", max_tasks=1, max_threads=1)
                t = cl["tasks"][0]
                self.store.submit_results(
                    "w1",
                    jid,
                    [{"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "pair_bin": 2, "wins": 0, "draws": 2, "losses": 0}],
                )
        finally:
            mt.compute_pentanomial_sprt = orig_sprt  # type: ignore[assignment]

        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["prefix_pairs"], 24)
        self.assertEqual(len(detail["trajectory"]), 24)
        self.assertEqual(call_count, 24)  # Exactly 1 SPRT call per newly scored prefix pair!

    def test_lease_epoch_fencing_and_idempotent_retry(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "epoch-fencing",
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
        c_a = self.store.claim_tasks("worker-A", max_tasks=2, max_threads=2)
        self.assertEqual([t["lease_epoch"] for t in c_a["tasks"]], [1, 1])

        # Expire A's lease and reassign to B (epoch advances to 2)
        with self.store._tx():
            self.store.conn.execute(
                "UPDATE tasks SET lease_expires_at = ? WHERE job_id = ? AND state = 'leased'",
                (time.time() - 5.0, jid),
            )
        c_b = self.store.claim_tasks("worker-B", max_tasks=2, max_threads=2)
        self.assertEqual([t["task_idx"] for t in c_b["tasks"]], [0, 1])
        self.assertEqual([t["lease_epoch"] for t in c_b["tasks"]], [2, 2])

        # Stale submission from A (epoch 1) MUST be rejected!
        r_stale = self.store.submit_results(
            "worker-A",
            jid,
            [{"task_idx": 0, "lease_epoch": 1, "pair_bin": 0, "wins": 0, "draws": 0, "losses": 2}],
        )
        self.assertEqual(r_stale["accepted"], 0)
        self.assertEqual(r_stale["rejected"], 1)

        # Valid submission from B (epoch 2) succeeds
        r_ok = self.store.submit_results(
            "worker-B",
            jid,
            [{"task_idx": 0, "lease_epoch": 2, "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0}],
        )
        self.assertEqual(r_ok["accepted"], 1)

        # Network retry from B with exact same epoch 2 is idempotent (duplicate, not error, no double count)
        r_dup = self.store.submit_results(
            "worker-B",
            jid,
            [{"task_idx": 0, "lease_epoch": 2, "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0}],
        )
        self.assertEqual(r_dup["accepted"], 0)
        self.assertEqual(r_dup["duplicates"], 1)
        self.assertEqual(self.store.get_job_detail(jid)["prefix_pairs"], 1)

    def test_sprt_drains_in_flight_tasks_and_catches_late_fault(self) -> None:
        # Dispatch 54 pairs; first 53 double-wins cross STC H1, pair 54 still in-flight!
        created = self.store.create_sprt_job(
            {
                "name": "drain-fault",
                "preset": "stc",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "openings": str(self.book),
                "min_pairs": 20,
                "max_pairs": 60,
                "batch_size": 30,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        c1 = self.store.claim_tasks("w1", max_tasks=30, max_threads=2)
        c2 = self.store.claim_tasks("w2", max_tasks=24, max_threads=2)
        all_54 = c1["tasks"] + c2["tasks"]
        self.assertEqual(len(all_54), 54)

        # Submit pairs 0..52 (53 double wins) -> must enter 'draining', NOT finalize yet while pair 53 is in-flight!
        res_53_w1 = [
            {"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0}
            for t in c1["tasks"]
        ]
        res_53_w2 = [
            {"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0}
            for t in c2["tasks"][:-1]
        ]
        self.store.submit_results("w1", jid, res_53_w1)
        r_drain = self.store.submit_results("w2", jid, res_53_w2)
        self.assertEqual(r_drain["job_status"], "draining")
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["status"], "draining")
        self.assertEqual(detail["pending_decision"], "H1_ACCEPTED")

        # No new claims allowed while draining
        self.assertIsNone(self.store.claim_tasks("w3", max_tasks=4, max_threads=4)["job"])

        # Pair 53 reports an engine crash -> MUST invalidate the entire match!
        last_task = c2["tasks"][-1]
        r_fault = self.store.submit_results(
            "w2",
            jid,
            [{"task_idx": last_task["task_idx"], "lease_epoch": last_task["lease_epoch"], "fault": "engine exited rc=-11"}],
        )
        self.assertEqual(r_fault["accepted"], 1)
        self.assertEqual(r_fault["job_status"], "INVALID")
        self.assertIn("engine exited", self.store.get_job_detail(jid)["fault_reason"])

    def test_sprt_draining_finalizes_cleanly_when_in_flight_succeeds(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "drain-clean",
                "preset": "stc",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "openings": str(self.book),
                "min_pairs": 20,
                "max_pairs": 60,
                "batch_size": 30,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        c1 = self.store.claim_tasks("w1", max_tasks=30, max_threads=2)
        c2 = self.store.claim_tasks("w2", max_tasks=24, max_threads=2)
        self.store.submit_results(
            "w1",
            jid,
            [{"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0} for t in c1["tasks"]],
        )
        r_drain = self.store.submit_results(
            "w2",
            jid,
            [{"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0} for t in c2["tasks"][:-1]],
        )
        self.assertEqual(r_drain["job_status"], "draining")
        frozen_prefix = self.store.get_job_detail(jid)["prefix_pairs"]

        last_task = c2["tasks"][-1]
        r_done = self.store.submit_results(
            "w2",
            jid,
            [{"task_idx": last_task["task_idx"], "lease_epoch": last_task["lease_epoch"], "pair_bin": 0, "wins": 0, "draws": 0, "losses": 2}],
        )
        self.assertEqual(r_done["job_status"], "H1_ACCEPTED")
        # Frozen prefix must NOT be mutated by extra out-of-prefix in-flight pair
        self.assertEqual(self.store.get_job_detail(jid)["prefix_pairs"], frozen_prefix)

    def test_malformed_result_rejected_atomically_without_partial_commit(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "atomic-validation",
                "base_ref": "base",
                "cand_ref": "cand",
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "batch_size": 2,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        c = self.store.claim_tasks("w1", max_tasks=2, max_threads=2)
        t0, t1 = c["tasks"][0], c["tasks"][1]

        # Batch has one valid item + one malformed item (missing 'draws') -> ENTIRE batch must fail & rollback!
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w1",
                jid,
                [
                    {"task_idx": t0["task_idx"], "lease_epoch": t0["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
                    {"task_idx": t1["task_idx"], "lease_epoch": t1["lease_epoch"], "pair_bin": 2, "wins": 1, "losses": 1},
                ],
            )
        # Wrong pair_bin must also fail
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w1",
                jid,
                [{"task_idx": t0["task_idx"], "lease_epoch": t0["lease_epoch"], "pair_bin": 3, "wins": 2, "draws": 0, "losses": 0}],
            )
        # Reading overview must not commit partial state; both tasks remain 'leased' and retry succeeds!
        _ = self.store.get_overview()
        self.assertEqual(self.store.get_job_detail(jid)["done_tasks"], 0)
        ok = self.store.submit_results(
            "w1",
            jid,
            [
                {"task_idx": t0["task_idx"], "lease_epoch": t0["lease_epoch"], "pair_bin": 4, "wins": 2, "draws": 0, "losses": 0},
                {"task_idx": t1["task_idx"], "lease_epoch": t1["lease_epoch"], "pair_bin": 2, "wins": 0, "draws": 2, "losses": 0},
            ],
        )
        self.assertEqual(ok["accepted"], 2)

    def test_commit_pinning_and_threads_option_validation(self) -> None:
        # Real git ref HEAD must be pinned to a full 40-char commit SHA at job creation
        created = self.store.create_sprt_job(
            {
                "name": "pin-head",
                "base_ref": "HEAD",
                "cand_ref": "HEAD",
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 2,
                "no_nnue": True,
            }
        )
        self.assertIsNotNone(created["base_commit"])
        self.assertRegex(created["base_commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(created["base_commit"], created["cand_commit"])

        # Conflicting Threads in base_opts or cand_opts (any casing) must be rejected
        with self.assertRaises(ValueError):
            self.store.create_sprt_job(
                {
                    "name": "bad-threads",
                    "base_ref": "base",
                    "cand_ref": "cand",
                    "threads": 1,
                    "base_opts": {"Threads": 4},
                    "mode": "movetime",
                    "openings": str(self.book),
                    "max_pairs": 2,
                    "no_nnue": True,
                }
            )
        with self.assertRaises(ValueError):
            self.store.create_sprt_job(
                {
                    "name": "bad-threads-lower",
                    "base_ref": "base",
                    "cand_ref": "cand",
                    "threads": 2,
                    "cand_opts": {"threads": 1},
                    "mode": "movetime",
                    "openings": str(self.book),
                    "max_pairs": 2,
                    "no_nnue": True,
                }
            )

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
        c_small = self.store.claim_tasks("small-2t", max_tasks=4, max_threads=2)
        self.assertIsNone(c_small["job"])
        c_big = self.store.claim_tasks("big-8t", max_tasks=10, max_threads=8)
        self.assertIsNotNone(c_big["job"])
        self.assertEqual(len(c_big["tasks"]), 4)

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
        self.assertEqual(created["total_tasks"], 6)

        claim = self.store.claim_tasks("w-4t", max_tasks=10, max_threads=8)
        claim2 = self.store.claim_tasks("w-4t", max_tasks=10, max_threads=8)
        all_tasks = claim["tasks"] + claim2["tasks"]
        self.assertEqual(len(all_tasks), 6)

        results = []
        for t in all_tasks:
            mid = t["matchup_id"]
            if mid in (0, 1):
                results.append(
                    {"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "matchup_id": mid, "pair_bin": 0, "wins": 0, "draws": 0, "losses": 2}
                )
            else:
                results.append(
                    {"task_idx": t["task_idx"], "lease_epoch": t["lease_epoch"], "matchup_id": mid, "pair_bin": 1, "wins": 0, "draws": 1, "losses": 1}
                )

        resp = self.store.submit_results("w-4t", jid, results)
        self.assertEqual(resp["job_status"], "COMPLETED")
        detail = self.store.get_job_detail(jid)
        rankings = detail["tournament"]["rankings"]
        self.assertEqual([r["label"] for r in rankings], ["v3-4T", "v2-2T", "v1-1T"])
        self.assertEqual(rankings[2]["elo"], 0.0)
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

    def test_non_loopback_requires_token_and_default_is_loopback(self) -> None:
        args = mc.build_parser().parse_args(["server"])
        self.assertEqual(args.host, "127.0.0.1")
        with self.assertRaises(ValueError):
            mc.ClusterHTTPServer(("0.0.0.0", 0), self.store, token="")

    def test_dashboard_html_and_auth(self) -> None:
        with urlrequest.urlopen(self.url + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Momoku 多节点评测与锦标赛看板", html)
        ov = mc.http_json(self.url, "/api/overview")
        self.assertEqual(ov["stats"]["online_workers"], 0)

        with self.assertRaises(RuntimeError) as ctx:
            mc.http_json(self.url, "/api/jobs", "POST", {"kind": "sprt"}, token="wrong")
        self.assertIn("401", str(ctx.exception))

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
        can = mc.http_json(self.url, f"/api/jobs/{out['job_id']}/cancel", "POST", {}, token=self.token)
        self.assertEqual(can["status"], "CANCELLED")

    def test_worker_registers_leases_before_build_and_completes_e2e(self) -> None:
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
        worker = mc.ClusterWorker(args)
        seen_active_during_resolve: list[int] = []
        orig_resolve = worker.engine_mgr.resolve

        def spy_resolve(ref: str, commit: str | None = None, label: str = "") -> tuple[Path, str, str]:
            with worker._state_lock:
                seen_active_during_resolve.append(len(worker._active_tasks))
            return orig_resolve(ref, commit, label)

        worker.engine_mgr.resolve = spy_resolve  # type: ignore[method-assign]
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
            worker.run()
        finally:
            mt.play_opening_pair = orig_play  # type: ignore[assignment]

        # Leases MUST already be registered for heartbeat renewal during engine resolution/build!
        self.assertTrue(seen_active_during_resolve and all(n == 2 for n in seen_active_during_resolve))
        detail = mc.http_json(self.url, f"/api/jobs/{jid}")
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertEqual(detail["done_tasks"], 2)
        self.assertEqual(detail["tournament"]["rankings"][0]["label"], "engA")
        ov = mc.http_json(self.url, "/api/overview")
        self.assertEqual(ov["stats"]["online_workers"], 1)
        self.assertEqual(ov["workers"][0]["pairs_done"], 2)


if __name__ == "__main__":
    unittest.main()
