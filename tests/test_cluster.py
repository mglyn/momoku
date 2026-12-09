#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit and end-to-end tests for Momoku's cross-platform distributed cluster."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import subprocess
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

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
COMMIT_C = "c" * 40
SHA_A = "1" * 64
SHA_B = "2" * 64
SHA_C = "3" * 64


def write_tiny_openings(path: Path, count: int = 8) -> Path:
    coords = [(x, y) for x in range(1, 14) for y in range(1, 14) if (x, y) != (7, 7)]
    openings = [
        {"id": f"op_{i:03d}", "moves": ["7,7", f"{coords[i % len(coords)][0]},{coords[i % len(coords)][1]}"]}
        for i in range(count)
    ]
    path.write_text(json.dumps({"openings": openings}), encoding="utf-8")
    return path


def make_git_result(
    task_idx: int,
    lease_epoch: int,
    *,
    pair_bin: int = 4,
    wins: int = 2,
    draws: int = 0,
    losses: int = 0,
    base_commit: str = COMMIT_A,
    cand_commit: str = COMMIT_B,
    base_sha256: str = SHA_A,
    cand_sha256: str = SHA_B,
    base_nnue_mode: str = "classical",
    base_nnue_sha256: str | None = None,
    cand_nnue_mode: str = "classical",
    cand_nnue_sha256: str | None = None,
    matchup_id: int = 0,
) -> dict[str, object]:
    return {
        "task_idx": task_idx,
        "lease_epoch": lease_epoch,
        "matchup_id": matchup_id,
        "pair_bin": pair_bin,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "base_source": f"git:{base_commit}",
        "cand_source": f"git:{cand_commit}",
        "base_sha256": base_sha256,
        "cand_sha256": cand_sha256,
        "base_nnue_mode": base_nnue_mode,
        "base_nnue_sha256": base_nnue_sha256,
        "cand_nnue_mode": cand_nnue_mode,
        "cand_nnue_sha256": cand_nnue_sha256,
    }


def git_run(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


class ClusterUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.book = write_tiny_openings(self.tmp_path / "book.json", 128)
        self.store = mc.ClusterStore(self.tmp_path / "cluster.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_sprt_ordered_prefix_incremental_and_cursor_streaming(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "prefix-inc-stream",
                "preset": "stc",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "mode": "movetime",
                "movetime": 50,
                "openings": str(self.book),
                "min_pairs": 120,
                "max_pairs": 120,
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
                make_git_result(2, c2["tasks"][0]["lease_epoch"]),
                make_git_result(3, c2["tasks"][1]["lease_epoch"]),
            ],
        )
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["done_tasks"], 2)
        self.assertEqual(detail["prefix_pairs"], 0)
        self.assertEqual(detail["sprt"]["pairs"], 0)

        # Count BOTH SPRT calls AND materialized SQLite rows across sequential submissions
        # on a 120-pair job: must be O(1) rows/pair, NOT 120+119+118+... = O(N^2)!
        orig_sprt = mt.compute_pentanomial_sprt
        call_count = 0

        def counting_sprt(*args: object, **kwargs: object) -> object:
            nonlocal call_count
            call_count += 1
            return orig_sprt(*args, **kwargs)  # type: ignore[arg-type]

        orig_factory = self.store.conn.row_factory
        prefix_rows_read = 0

        def counting_factory(cursor: sqlite3.Cursor, row: tuple[object, ...]) -> sqlite3.Row:
            nonlocal prefix_rows_read
            cols = [d[0] for d in cursor.description] if cursor.description else []
            if cols == ["task_idx", "state", "result_json"]:
                prefix_rows_read += 1
            return sqlite3.Row(cursor, row)

        mt.compute_pentanomial_sprt = counting_sprt  # type: ignore[assignment]
        self.store.conn.row_factory = counting_factory  # type: ignore[assignment]
        try:
            # Closing gap 0..1 advances prefix by 4 (pairs 0, 1, 2, 3) + 1 gap row = 5 rows
            self.store.submit_results(
                "w1",
                jid,
                [
                    make_git_result(0, c1["tasks"][0]["lease_epoch"], pair_bin=2, wins=0, draws=2, losses=0),
                    make_git_result(1, c1["tasks"][1]["lease_epoch"], pair_bin=2, wins=0, draws=2, losses=0),
                ],
            )
            # 20 more single-pair sequential submissions: each reads 1 done row + 1 gap row = 2 rows
            for _ in range(20):
                cl = self.store.claim_tasks("w1", max_tasks=1, max_threads=1)
                t = cl["tasks"][0]
                self.store.submit_results(
                    "w1",
                    jid,
                    [make_git_result(t["task_idx"], t["lease_epoch"], pair_bin=2, wins=0, draws=2, losses=0)],
                )
        finally:
            mt.compute_pentanomial_sprt = orig_sprt  # type: ignore[assignment]
            self.store.conn.row_factory = orig_factory

        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["prefix_pairs"], 24)
        self.assertEqual(len(detail["trajectory"]), 24)
        self.assertEqual(call_count, 24)
        # 5 rows for first burst + 20 * 2 rows = 45 rows total (would be >2,000 with fetchall!)
        self.assertEqual(prefix_rows_read, 45)

    def test_max_pairs_cap_still_enforces_min_pairs(self) -> None:
        # 53 double-wins cross STC upper LLR bound, but min_pairs=100 > max_pairs=53
        # -> MUST conclude INCONCLUSIVE, never H1_ACCEPTED!
        created = self.store.create_sprt_job(
            {
                "name": "min-pairs-cap",
                "preset": "stc",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "mode": "movetime",
                "openings": str(self.book),
                "min_pairs": 100,
                "max_pairs": 53,
                "batch_size": 30,
                "no_nnue": True,
            }
        )
        jid = created["job_id"]
        c1 = self.store.claim_tasks("w1", max_tasks=30, max_threads=2)
        c2 = self.store.claim_tasks("w2", max_tasks=30, max_threads=2)
        self.assertEqual(len(c1["tasks"]) + len(c2["tasks"]), 53)
        self.store.submit_results(
            "w1", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c1["tasks"]]
        )
        resp = self.store.submit_results(
            "w2", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c2["tasks"]]
        )
        self.assertEqual(resp["job_status"], "INCONCLUSIVE")
        self.assertEqual(self.store.get_job_detail(jid)["status"], "INCONCLUSIVE")

    def test_lease_epoch_fencing_and_idempotent_retry(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "epoch-fencing",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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
            [make_git_result(0, 1, pair_bin=0, wins=0, draws=0, losses=2)],
        )
        self.assertEqual(r_stale["accepted"], 0)
        self.assertEqual(r_stale["rejected"], 1)

        # Valid submission from B (epoch 2) succeeds
        r_ok = self.store.submit_results("worker-B", jid, [make_git_result(0, 2)])
        self.assertEqual(r_ok["accepted"], 1)

        # Network retry from B with exact same epoch 2 is idempotent
        r_dup = self.store.submit_results("worker-B", jid, [make_git_result(0, 2)])
        self.assertEqual(r_dup["accepted"], 0)
        self.assertEqual(r_dup["duplicates"], 1)
        self.assertEqual(self.store.get_job_detail(jid)["prefix_pairs"], 1)

    def test_sprt_drains_in_flight_tasks_and_catches_late_fault(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "drain-fault",
                "preset": "stc",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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
        self.assertEqual(len(c1["tasks"]) + len(c2["tasks"]), 54)

        self.store.submit_results(
            "w1", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c1["tasks"]]
        )
        r_drain = self.store.submit_results(
            "w2", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c2["tasks"][:-1]]
        )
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

    def test_sprt_draining_expired_lease_invalidates_instead_of_publishing_h1(self) -> None:
        # 53 double-wins trigger draining while pair 53 is still leased by w2.
        # If w2 disconnects and its lease expires, reading dashboard/overview MUST
        # fail closed (INVALID), NEVER publish H1_ACCEPTED!
        created = self.store.create_sprt_job(
            {
                "name": "drain-expire-fail-closed",
                "preset": "stc",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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
            "w1", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c1["tasks"]]
        )
        r_drain = self.store.submit_results(
            "w2", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c2["tasks"][:-1]]
        )
        self.assertEqual(r_drain["job_status"], "draining")

        # Simulate w2 going offline until lease expires
        with self.store._tx():
            self.store.conn.execute(
                "UPDATE tasks SET lease_expires_at = ? WHERE job_id = ? AND state = 'leased'",
                (time.time() - 5.0, jid),
            )
        _ = self.store.get_overview()
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["status"], "INVALID")
        self.assertIn("draining lease expired", detail["fault_reason"])

    def test_sprt_draining_finalizes_cleanly_when_in_flight_succeeds(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "drain-clean",
                "preset": "stc",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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
            "w1", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c1["tasks"]]
        )
        r_drain = self.store.submit_results(
            "w2", jid, [make_git_result(t["task_idx"], t["lease_epoch"]) for t in c2["tasks"][:-1]]
        )
        self.assertEqual(r_drain["job_status"], "draining")
        frozen_prefix = self.store.get_job_detail(jid)["prefix_pairs"]

        last_task = c2["tasks"][-1]
        r_done = self.store.submit_results(
            "w2",
            jid,
            [make_git_result(last_task["task_idx"], last_task["lease_epoch"], pair_bin=0, wins=0, draws=0, losses=2)],
        )
        self.assertEqual(r_done["job_status"], "H1_ACCEPTED")
        self.assertEqual(self.store.get_job_detail(jid)["prefix_pairs"], frozen_prefix)

    def test_malformed_result_rejected_atomically_without_partial_commit(self) -> None:
        created = self.store.create_sprt_job(
            {
                "name": "atomic-validation",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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

        # Batch has one valid item + one malformed item (missing 'draws') -> ENTIRE batch fails!
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w1",
                jid,
                [
                    make_git_result(t0["task_idx"], t0["lease_epoch"]),
                    {"task_idx": t1["task_idx"], "lease_epoch": t1["lease_epoch"], "pair_bin": 2, "wins": 1, "losses": 1},
                ],
            )
        # Wrong pair_bin must also fail
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w1",
                jid,
                [make_git_result(t0["task_idx"], t0["lease_epoch"], pair_bin=3, wins=2, draws=0, losses=0)],
            )
        # Reading overview must not commit partial state; both tasks remain 'leased' and retry succeeds!
        _ = self.store.get_overview()
        self.assertEqual(self.store.get_job_detail(jid)["done_tasks"], 0)
        ok = self.store.submit_results(
            "w1",
            jid,
            [
                make_git_result(t0["task_idx"], t0["lease_epoch"]),
                make_git_result(t1["task_idx"], t1["lease_epoch"], pair_bin=2, wins=0, draws=2, losses=0),
            ],
        )
        self.assertEqual(ok["accepted"], 2)

    def test_version_binding_rejects_unresolved_ref_hijack_and_mismatched_source(self) -> None:
        # 1. Unresolvable git ref MUST be rejected at creation (never stored with commit=None)
        with self.assertRaises(ValueError):
            self.store.create_sprt_job(
                {
                    "name": "bad-ref",
                    "base_ref": "nonexistent-branch-xyz-999",
                    "cand_ref": "HEAD",
                    "mode": "movetime",
                    "openings": str(self.book),
                    "max_pairs": 2,
                    "no_nnue": True,
                }
            )

        # 2. Real git ref HEAD is pinned to 40-char commit SHA
        created = self.store.create_sprt_job(
            {
                "name": "pin-head",
                "base_ref": "HEAD",
                "cand_ref": COMMIT_B,
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 2,
                "no_nnue": True,
            }
        )
        head_sha = created["base_commit"]
        self.assertRegex(head_sha, r"^[0-9a-f]{40}$")
        jid = created["job_id"]
        c = self.store.claim_tasks("w1", max_tasks=2, max_threads=2)
        t0, t1 = c["tasks"][0], c["tasks"][1]

        # 3. Submitting results with wrong cand_source (git:COMMIT_A or local:cand) MUST fail atomically!
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w1",
                jid,
                [
                    make_git_result(t0["task_idx"], t0["lease_epoch"], base_commit=head_sha, cand_commit=COMMIT_B),
                    make_git_result(t1["task_idx"], t1["lease_epoch"], base_commit=head_sha, cand_commit=COMMIT_A),
                ],
            )
        self.assertEqual(self.store.get_job_detail(jid)["done_tasks"], 0)

        with self.assertRaises(ValueError):
            bad_local = make_git_result(t0["task_idx"], t0["lease_epoch"], base_commit=head_sha, cand_commit=COMMIT_B)
            bad_local["cand_source"] = "local:cand"
            self.store.submit_results("w1", jid, [bad_local])
        self.assertEqual(self.store.get_job_detail(jid)["done_tasks"], 0)

        # 4. Conflicting Threads in base_opts or cand_opts (any casing) must be rejected
        with self.assertRaises(ValueError):
            self.store.create_sprt_job(
                {
                    "name": "bad-threads",
                    "base_ref": COMMIT_A,
                    "cand_ref": COMMIT_B,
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
                    "base_ref": COMMIT_A,
                    "cand_ref": COMMIT_B,
                    "threads": 2,
                    "cand_opts": {"threads": 1},
                    "mode": "movetime",
                    "openings": str(self.book),
                    "max_pairs": 2,
                    "no_nnue": True,
                }
            )

        # 5. Explicit external engine job binds platform-scoped allowed_sha256 on Coordinator
        ext_job = self.store.create_sprt_job(
            {
                "name": "external-pinned",
                "base_kind": "external",
                "base_ref": "extA",
                "base_allowed_sha256": {"Linux/x86_64": SHA_A},
                "cand_kind": "external",
                "cand_ref": "extB",
                "cand_allowed_sha256": {"Linux/x86_64": SHA_B},
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 2,
                "no_nnue": True,
            }
        )
        ejid = ext_job["job_id"]
        self.store.upsert_worker_heartbeat({"worker_id": "w-win", "platform": "Windows", "arch": "AMD64"})
        self.store.upsert_worker_heartbeat({"worker_id": "w-lin", "platform": "Linux", "arch": "x86_64"})
        ce = self.store.claim_tasks("w-win", max_tasks=1, max_threads=2)
        et = ce["tasks"][0]
        # Wrong platform (Windows worker submitting Linux-only digest) -> rejected!
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w-win",
                ejid,
                [{
                    "task_idx": et["task_idx"],
                    "lease_epoch": et["lease_epoch"],
                    "pair_bin": 4,
                    "wins": 2,
                    "draws": 0,
                    "losses": 0,
                    "base_source": f"external:base:{SHA_A[:12]}",
                    "cand_source": f"external:cand:{SHA_B[:12]}",
                    "base_sha256": SHA_A,
                    "cand_sha256": SHA_B,
                    "base_nnue_mode": "classical",
                    "base_nnue_sha256": None,
                    "cand_nnue_mode": "classical",
                    "cand_nnue_sha256": None,
                }],
            )
        self.store.release_tasks("w-win", ejid)
        ce2 = self.store.claim_tasks("w-lin", max_tasks=1, max_threads=2)
        et2 = ce2["tasks"][0]
        ok = self.store.submit_results(
            "w-lin",
            ejid,
            [{
                "task_idx": et2["task_idx"],
                "lease_epoch": et2["lease_epoch"],
                "pair_bin": 4,
                "wins": 2,
                "draws": 0,
                "losses": 0,
                "base_source": f"external:base:{SHA_A[:12]}",
                "cand_source": f"external:cand:{SHA_B[:12]}",
                "base_sha256": SHA_A,
                "cand_sha256": SHA_B,
                "base_nnue_mode": "classical",
                "base_nnue_sha256": None,
                "cand_nnue_mode": "classical",
                "cand_nnue_sha256": None,
            }],
        )
        self.assertEqual(ok["accepted"], 1)

    def test_worker_git_fetch_missing_pinned_commit_and_blocks_local_bin_hijack(self) -> None:
        # Reproduce exact scenario: worker cloned origin at commit A, then origin adds commit B.
        # Worker has `--local-bin cand=...`, yet resolving Git-pinned commit B MUST ignore
        # `--local-bin`, detect commit B is missing locally, run `git fetch`, and checkout B!
        origin_repo = self.tmp_path / "origin_repo"
        origin_repo.mkdir()
        git_run(origin_repo, "init")
        git_run(origin_repo, "config", "user.email", "test@example.com")
        git_run(origin_repo, "config", "user.name", "Test")
        (origin_repo / "ver.txt").write_text("commit-A\n", encoding="utf-8")
        git_run(origin_repo, "add", "ver.txt")
        git_run(origin_repo, "commit", "-m", "A")
        sha_a = git_run(origin_repo, "rev-parse", "HEAD").lower()

        worker_repo = self.tmp_path / "worker_repo"
        subprocess.check_call(
            ["git", "clone", str(origin_repo), str(worker_repo)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Add commit B to origin AFTER worker cloned!
        (origin_repo / "ver.txt").write_text("commit-B\n", encoding="utf-8")
        git_run(origin_repo, "add", "ver.txt")
        git_run(origin_repo, "commit", "-m", "B")
        sha_b = git_run(origin_repo, "rev-parse", "HEAD").lower()
        self.assertNotEqual(sha_a, sha_b)
        self.assertIsNone(mc.resolve_git_commit(sha_b, worker_repo, require_local_object=True))

        hijack_bin = self.tmp_path / ("hijack.exe" if sys.platform == "win32" else "hijack")
        hijack_bin.write_bytes(b"hijack-binary")

        mgr = mc.WorkerEngineManager(
            repo_dir=worker_repo,
            work_dir=self.tmp_path / "worker_work",
            preset="native",
            local_bins={"cand": hijack_bin, "base": hijack_bin},
            build_jobs=1,
        )
        built_worktree_heads: list[str] = []

        def stub_build_worktree(wt: Path) -> Path:
            built_worktree_heads.append(git_run(wt, "rev-parse", "HEAD").lower())
            out_bin = wt / ("built_engine.exe" if sys.platform == "win32" else "built_engine")
            out_bin.write_bytes(f"built-from-{built_worktree_heads[-1]}".encode("utf-8"))
            return out_bin

        mgr._build_worktree = stub_build_worktree  # type: ignore[method-assign]
        path_b, digest_b, src_b = mgr.resolve(sha_b, commit=sha_b, label="cand", engine_kind="git")
        self.assertEqual(src_b, f"git:{sha_b}")
        self.assertEqual(built_worktree_heads, [sha_b])
        self.assertNotEqual(path_b, hijack_bin)
        self.assertEqual(digest_b, hashlib.sha256(f"built-from-{sha_b}".encode("utf-8")).hexdigest())

        # Verify external mode enforces allowed_sha256 on worker side too
        hijack_sha = mt.sha256_file(hijack_bin)
        with self.assertRaises(RuntimeError):
            mgr.resolve("cand", label="cand", engine_kind="external", allowed_sha256={"*": [SHA_A]})
        p_ext, s_ext, src_ext = mgr.resolve(
            "cand", label="cand", engine_kind="external", allowed_sha256={"*": [hijack_sha]}
        )
        self.assertEqual(p_ext, hijack_bin)
        self.assertEqual(s_ext, hijack_sha)
        self.assertEqual(src_ext, f"external:cand:{hijack_sha[:12]}")

    def test_effective_nnue_verification_blocks_override_and_cross_worker_drift(self) -> None:
        w1_file = self.tmp_path / "weight_v1.bin.lz4"
        w2_file = self.tmp_path / "weight_v2.bin.lz4"
        w1_file.write_bytes(b"nnue-weight-v1-content")
        w2_file.write_bytes(b"nnue-weight-v2-different")
        w1_sha = mt.sha256_file(w1_file).lower()
        w2_sha = mt.sha256_file(w2_file).lower()

        # 1. Job creation rejects NNUEFile=<internal> on a use_nnue=True job
        with self.assertRaises(ValueError):
            self.store.create_sprt_job(
                {
                    "name": "nnue-override-internal",
                    "base_ref": COMMIT_A,
                    "cand_ref": COMMIT_B,
                    "cand_opts": {"NNUEFile": "<internal>"},
                    "nnue_sha256": w1_sha,
                    "mode": "movetime",
                    "openings": str(self.book),
                    "max_pairs": 2,
                    "no_nnue": False,
                }
            )

        # 2. Worker post-merge check rejects cand_opts pointing to a different weight file
        merged_cand = {"Threads": 1, "Hash": 32, "nnuefile": str(w2_file)}
        with self.assertRaises(RuntimeError):
            mc.resolve_effective_nnue_opts(
                merged_cand,
                use_nnue=True,
                default_nnue_path=w1_file,
                required_nnue_sha256=w1_sha,
                context="cand_opts",
            )

        # 3. Coordinator rejects mismatched base/cand NNUE modes & digests AND pins
        # effective_nnue_sha256 across workers even when --nnue-sha256 was omitted!
        created = self.store.create_sprt_job(
            {
                "name": "nnue-auto-pin",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "batch_size": 1,
                "no_nnue": False,
            }
        )
        jid = created["job_id"]
        c1 = self.store.claim_tasks("w1", max_tasks=1, max_threads=1, has_nnue=True, nnue_sha256=w1_sha)
        t0 = c1["tasks"][0]
        # Submitting cand_nnue_mode=classical on an NNUE job MUST fail!
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w1",
                jid,
                [make_git_result(t0["task_idx"], t0["lease_epoch"], base_nnue_mode="nnue", base_nnue_sha256=w1_sha, cand_nnue_mode="classical", cand_nnue_sha256=None)],
            )
        # Valid NNUE result from w1 pins effective_nnue_sha256 = w1_sha
        ok = self.store.submit_results(
            "w1",
            jid,
            [make_git_result(t0["task_idx"], t0["lease_epoch"], base_nnue_mode="nnue", base_nnue_sha256=w1_sha, cand_nnue_mode="nnue", cand_nnue_sha256=w1_sha)],
        )
        self.assertEqual(ok["accepted"], 1)
        self.assertEqual(self.store.get_job_detail(jid)["config"]["effective_nnue_sha256"], w1_sha)

        # Worker w2 with a different weight w2_sha is skipped on claim AND rejected on submit!
        skip_claim = self.store.claim_tasks("w2", max_tasks=1, max_threads=1, has_nnue=True, nnue_sha256=w2_sha)
        self.assertIsNone(skip_claim["job"])
        c2 = self.store.claim_tasks("w2", max_tasks=1, max_threads=1)  # legacy claim without capability filter
        t1 = c2["tasks"][0]
        with self.assertRaises(ValueError):
            self.store.submit_results(
                "w2",
                jid,
                [make_git_result(t1["task_idx"], t1["lease_epoch"], base_nnue_mode="nnue", base_nnue_sha256=w2_sha, cand_nnue_mode="nnue", cand_nnue_sha256=w2_sha)],
            )

    def test_worker_skips_incompatible_nnue_job_and_runs_queued_classical_job(self) -> None:
        nnue_job = self.store.create_sprt_job(
            {
                "name": "high-prio-nnue",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "priority": 10,
                "nnue_sha256": SHA_A,
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "no_nnue": False,
            }
        )
        cls_job = self.store.create_sprt_job(
            {
                "name": "queued-classical",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "priority": 0,
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "no_nnue": True,
            }
        )
        # Classical-only worker (has_nnue=False) and wrong-weight worker (SHA_B) MUST skip nnue_job
        # without bumping nnue_job's lease_epoch and immediately claim cls_job!
        cl1 = self.store.claim_tasks("w-classical", max_tasks=2, max_threads=2, has_nnue=False, nnue_sha256=None)
        self.assertIsNotNone(cl1["job"])
        self.assertEqual(cl1["job"]["job_id"], cls_job["job_id"])
        cl2 = self.store.claim_tasks("w-wrong-nnue", max_tasks=2, max_threads=2, has_nnue=True, nnue_sha256=SHA_B)
        self.assertIsNotNone(cl2["job"])
        self.assertEqual(cl2["job"]["job_id"], cls_job["job_id"])

        row = self.store.conn.execute(
            "SELECT state, lease_epoch FROM tasks WHERE job_id=? AND task_idx=0",
            (nnue_job["job_id"],),
        ).fetchone()
        self.assertEqual(row["state"], "pending")
        self.assertEqual(row["lease_epoch"], 0)

    def test_build_worktree_uses_built_engine_path_for_debug_preset(self) -> None:
        wt = self.tmp_path / "wt_debug"
        build_dir = wt / "build" / "cmake" / "debug"
        bin_dir = build_dir / "bin" / "debug"
        bin_dir.mkdir(parents=True)
        debug_exe = bin_dir / ("momok_debug.exe" if sys.platform == "win32" else "momok_debug")
        debug_exe.write_bytes(b"debug-engine")
        (build_dir / "engine-path-Debug.txt").write_text(str(debug_exe) + "\n", encoding="utf-8")
        # Provide minimal CMakePresets.json so mt.build_configuration resolves 'debug' -> 'Debug'
        (wt / "CMakePresets.json").write_text(
            json.dumps({
                "version": 3,
                "configurePresets": [{"name": "debug", "cacheVariables": {"CMAKE_BUILD_TYPE": "Debug"}}],
                "buildPresets": [{"name": "debug-build", "configurePreset": "debug", "configuration": "Debug"}],
            }),
            encoding="utf-8",
        )
        mgr = mc.WorkerEngineManager(
            repo_dir=REPO_ROOT,
            work_dir=self.tmp_path / "w_dbg",
            preset="debug",
            local_bins={},
            build_jobs=1,
        )
        orig_run = subprocess.run
        subprocess.run = lambda *a, **kw: subprocess.CompletedProcess(a[0], 0)  # type: ignore[assignment]
        try:
            located = mgr._build_worktree(wt)
        finally:
            subprocess.run = orig_run
        self.assertEqual(located.resolve(), debug_exe.resolve())

    def test_default_build_jobs_respects_max_threads_budget(self) -> None:
        orig_cpus = mt.available_cpus
        mt.available_cpus = lambda: 16  # type: ignore[assignment]
        try:
            args_default = mc.build_parser().parse_args(
                [
                    "worker",
                    "--server", "http://127.0.0.1:8765",
                    "--work-dir", str(self.tmp_path / "w1"),
                    "--nnue", "<internal>",
                    "--max-threads", "1",
                    "--slots", "1",
                ]
            )
            w_default = mc.ClusterWorker(args_default)
            self.assertEqual(w_default.engine_mgr.build_jobs, 1)

            args_override = mc.build_parser().parse_args(
                [
                    "worker",
                    "--server", "http://127.0.0.1:8765",
                    "--work-dir", str(self.tmp_path / "w2"),
                    "--nnue", "<internal>",
                    "--max-threads", "1",
                    "--slots", "1",
                    "--build-jobs", "4",
                ]
            )
            w_override = mc.ClusterWorker(args_override)
            self.assertEqual(w_override.engine_mgr.build_jobs, 4)
        finally:
            mt.available_cpus = orig_cpus  # type: ignore[assignment]

    def test_multithread_job_filtering(self) -> None:
        self.store.create_sprt_job(
            {
                "name": "smp-4t",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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
            mc.parse_participant_spec(f"v1-1T|{COMMIT_A}|Threads=1"),
            mc.parse_participant_spec(f"v2-2T|{COMMIT_B}|Threads=2"),
            mc.parse_participant_spec(f"v3-4T|{COMMIT_C}|Threads=4"),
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

        # Matchups: 0=(p1=v1,p2=v2), 1=(p1=v1,p2=v3), 2=(p1=v2,p2=v3)
        # In play_opening_pair: base=p2, cand=p1
        matchup_commits = {0: (COMMIT_B, COMMIT_A), 1: (COMMIT_C, COMMIT_A), 2: (COMMIT_C, COMMIT_B)}
        results = []
        for t in all_tasks:
            mid = t["matchup_id"]
            b_commit, c_commit = matchup_commits[mid]
            if mid in (0, 1):
                results.append(
                    make_git_result(
                        t["task_idx"], t["lease_epoch"],
                        pair_bin=0, wins=0, draws=0, losses=2,
                        base_commit=b_commit, cand_commit=c_commit, matchup_id=mid,
                    )
                )
            else:
                results.append(
                    make_git_result(
                        t["task_idx"], t["lease_epoch"],
                        pair_bin=1, wins=0, draws=1, losses=1,
                        base_commit=b_commit, cand_commit=c_commit, matchup_id=mid,
                    )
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
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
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

    def test_worker_keeps_leases_until_submit_confirmed_and_completes_e2e(self) -> None:
        dummy_bin = self.tmp_path / ("dummy.exe" if sys.platform == "win32" else "dummy")
        dummy_bin.write_bytes(b"mock-binary")
        dummy_sha = mt.sha256_file(dummy_bin)
        my_plat = f"{platform.system()}/{platform.machine()}"

        out = mc.http_json(
            self.url,
            "/api/jobs",
            "POST",
            {
                "kind": "tournament",
                "name": "e2e-mini",
                "format": "round-robin",
                "participants": [
                    {"label": "engA", "kind": "external", "ref": "engA", "allowed_sha256": {my_plat: dummy_sha}, "threads": 1, "opts": {}},
                    {"label": "engB", "kind": "external", "ref": "engB", "allowed_sha256": {my_plat: dummy_sha}, "threads": 1, "opts": {}},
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
        worker._submit_retry_delays = (0.02, 0.02, 0.02)  # type: ignore[attr-defined]
        seen_active_during_resolve: list[int] = []
        seen_active_during_submit: list[int] = []
        orig_resolve = worker.engine_mgr.resolve
        orig_http_json = mc.http_json
        submit_calls = 0

        def spy_resolve(*r_args: object, **r_kwargs: object) -> tuple[Path, str, str]:
            with worker._state_lock:
                seen_active_during_resolve.append(len(worker._active_tasks))
            return orig_resolve(*r_args, **r_kwargs)  # type: ignore[arg-type]

        def flaky_http_json(
            base_url: str, path: str, method: str = "GET", payload: dict[str, object] | None = None,
            token: str | None = None, timeout: float = 30.0
        ) -> dict[str, object]:
            nonlocal submit_calls
            if path == "/api/tasks/submit":
                submit_calls += 1
                with worker._state_lock:
                    seen_active_during_submit.append(len(worker._active_tasks))
                if submit_calls == 1:
                    raise RuntimeError("simulated transient disconnect on first submit")
            return orig_http_json(base_url, path, method, payload, token, timeout)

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
        mc.http_json = flaky_http_json  # type: ignore[assignment]
        try:
            worker.run()
        finally:
            mt.play_opening_pair = orig_play  # type: ignore[assignment]
            mc.http_json = orig_http_json  # type: ignore[assignment]

        # Leases MUST be active during resolve AND remain active during failed submit + retry!
        self.assertTrue(seen_active_during_resolve and all(n == 2 for n in seen_active_during_resolve))
        self.assertTrue(len(seen_active_during_submit) >= 2 and all(n >= 1 for n in seen_active_during_submit))
        with worker._state_lock:
            self.assertEqual(len(worker._active_tasks), 0)

        detail = mc.http_json(self.url, f"/api/jobs/{jid}")
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertEqual(detail["done_tasks"], 2)
        self.assertEqual(detail["tournament"]["rankings"][0]["label"], "engA")
        ov = mc.http_json(self.url, "/api/overview")
        self.assertEqual(ov["stats"]["online_workers"], 1)
        self.assertEqual(ov["workers"][0]["pairs_done"], 2)

    def test_persisted_fault_spool_invalidates_even_after_reassignment_and_h1(self) -> None:
        # Reproduce exact disconnect sequence:
        # 1. Single-slot worker A claims pair 0 and catches an engine crash (`fault`).
        # 2. Persistent network disconnect causes submit retries to fail -> fault stays spooled on disk.
        # 3. Pair 0 lease expires; worker B claims epoch 2 and finishes 53 double-wins -> job reaches H1_ACCEPTED.
        # 4. Worker A restarts/reconnects from same work_dir -> retransmits spooled epoch-1 fault
        #    -> Coordinator verifies original lease in `task_leases` and retroactively marks job INVALID!
        big_book = write_tiny_openings(self.tmp_path / "big_book.json", 64)
        dummy_bin = self.tmp_path / ("dummy_f.exe" if sys.platform == "win32" else "dummy_f")
        dummy_bin.write_bytes(b"mock-fault-binary")
        dummy_sha = mt.sha256_file(dummy_bin)
        my_plat = f"{platform.system()}/{platform.machine()}"

        out = mc.http_json(
            self.url,
            "/api/jobs",
            "POST",
            {
                "kind": "sprt",
                "name": "fault-spool-repro",
                "preset": "stc",
                "base_kind": "external",
                "base_ref": "base",
                "base_allowed_sha256": {my_plat: dummy_sha},
                "cand_kind": "external",
                "cand_ref": "cand",
                "cand_allowed_sha256": {my_plat: dummy_sha},
                "mode": "movetime",
                "openings": str(big_book),
                "min_pairs": 20,
                "max_pairs": 53,
                "batch_size": 1,
                "no_nnue": True,
                "no_tc_scaling": True,
            },
            token=self.token,
        )
        jid = out["job_id"]
        work_dir_a = self.tmp_path / "work_a"
        args_a = mc.build_parser().parse_args(
            [
                "worker",
                "--server", self.url,
                "--token", self.token,
                "--name", "node-A",
                "--worker-id", "worker-A-fixed",
                "--work-dir", str(work_dir_a),
                "--nnue", "<internal>",
                "--local-bin", f"base={dummy_bin}",
                "--local-bin", f"cand={dummy_bin}",
                "--max-threads", "1",
                "--slots", "1",
                "--poll", "0.02",
                "--no-tc-scaling",
                "--max-loops", "1",
            ]
        )
        worker_a = mc.ClusterWorker(args_a)
        worker_a._submit_retry_delays = (0.01, 0.01)  # type: ignore[attr-defined]
        orig_play = mt.play_opening_pair
        orig_http_json = mc.http_json

        def crashing_play(**kwargs: object) -> dict[str, object]:
            raise RuntimeError("cand engine crashed rc=-11")

        def disconnect_on_submit(
            base_url: str, path: str, method: str = "GET", payload: dict[str, object] | None = None,
            token: str | None = None, timeout: float = 30.0
        ) -> dict[str, object]:
            if path == "/api/tasks/submit":
                raise RuntimeError("simulated persistent network outage")
            return orig_http_json(base_url, path, method, payload, token, timeout)

        mt.play_opening_pair = crashing_play  # type: ignore[assignment]
        mc.http_json = disconnect_on_submit  # type: ignore[assignment]
        try:
            worker_a.run()
        finally:
            mt.play_opening_pair = orig_play  # type: ignore[assignment]
            mc.http_json = orig_http_json  # type: ignore[assignment]

        # Spooled fault MUST persist on disk inside server-scoped spool dir AND remain in _active_tasks!
        spool_files = list(worker_a.pending_dir.glob("*.json"))
        self.assertEqual(len(spool_files), 1)
        with worker_a._state_lock:
            self.assertIn((jid, 0), worker_a._active_tasks)

        # Expire pair 0's lease; worker B takes epoch 2 and finishes all 53 double-wins.
        # Because worker A's expired epoch-1 lease is UNRECONCILED, Coordinator MUST NOT
        # publish H1_ACCEPTED yet — it holds the job in 'draining' (provisional H1_ACCEPTED)!
        with self.store._tx():
            self.store.conn.execute(
                "UPDATE tasks SET lease_expires_at = ? WHERE job_id = ? AND state = 'leased'",
                (time.time() - 5.0, jid),
            )
        self.store.upsert_worker_heartbeat({"worker_id": "worker-B", "platform": platform.system(), "arch": platform.machine()})
        claimed_all = []
        while True:
            cl = self.store.claim_tasks("worker-B", max_tasks=30, max_threads=30)
            if not cl["job"]:
                break
            claimed_all.extend(cl["tasks"])
        self.assertEqual(len(claimed_all), 53)
        self.assertEqual(claimed_all[0]["task_idx"], 0)
        self.assertEqual(claimed_all[0]["lease_epoch"], 2)
        res_53 = [
            {
                "task_idx": t["task_idx"],
                "lease_epoch": t["lease_epoch"],
                "pair_bin": 4,
                "wins": 2,
                "draws": 0,
                "losses": 0,
                "base_source": f"external:base:{dummy_sha[:12]}",
                "cand_source": f"external:cand:{dummy_sha[:12]}",
                "base_sha256": dummy_sha,
                "cand_sha256": dummy_sha,
                "base_nnue_mode": "classical",
                "base_nnue_sha256": None,
                "cand_nnue_mode": "classical",
                "cand_nnue_sha256": None,
            }
            for t in claimed_all
        ]
        r_b = self.store.submit_results("worker-B", jid, res_53)
        self.assertEqual(r_b["job_status"], "draining")
        self.assertEqual(self.store.get_job_detail(jid)["pending_decision"], "H1_ACCEPTED")

        # Forged worker C (never held a lease) CANNOT invalidate the job!
        r_forge = self.store.submit_results(
            "worker-C-forged", jid, [{"task_idx": 0, "lease_epoch": 1, "fault": "fake crash"}]
        )
        self.assertEqual(r_forge["rejected"], 1)
        self.assertEqual(self.store.get_job_detail(jid)["status"], "draining")

        # Worker A reconnects (even as a brand-new worker instance reading same work_dir!)
        # and drains its persisted spool -> Coordinator immediately marks the job INVALID!
        args_a_restart = mc.build_parser().parse_args(
            [
                "worker",
                "--server", self.url,
                "--token", self.token,
                "--name", "node-A",
                "--work-dir", str(work_dir_a),
                "--nnue", "<internal>",
                "--local-bin", f"base={dummy_bin}",
                "--local-bin", f"cand={dummy_bin}",
                "--max-threads", "1",
                "--slots", "1",
                "--poll", "0.02",
                "--no-tc-scaling",
                "--max-loops", "1",
            ]
        )
        worker_a2 = mc.ClusterWorker(args_a_restart)
        self.assertTrue(worker_a2._drain_pending_spool(retries=0))
        self.assertEqual(list(worker_a2.pending_dir.glob("*.json")), [])
        detail = self.store.get_job_detail(jid)
        self.assertEqual(detail["status"], "INVALID")
        self.assertIn("cand engine crashed rc=-11", detail["fault_reason"])

    def test_cancel_stops_queued_unstarted_pair_before_playing(self) -> None:
        dummy_bin = self.tmp_path / ("dummy_c.exe" if sys.platform == "win32" else "dummy_c")
        dummy_bin.write_bytes(b"mock-cancel-binary")
        dummy_sha = mt.sha256_file(dummy_bin)
        my_plat = f"{platform.system()}/{platform.machine()}"

        out = mc.http_json(
            self.url,
            "/api/jobs",
            "POST",
            {
                "kind": "sprt",
                "name": "cancel-mid-batch",
                "base_kind": "external",
                "base_ref": "base",
                "base_allowed_sha256": {my_plat: dummy_sha},
                "cand_kind": "external",
                "cand_ref": "cand",
                "cand_allowed_sha256": {my_plat: dummy_sha},
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "batch_size": 2,
                "no_nnue": True,
                "no_tc_scaling": True,
            },
            token=self.token,
        )
        jid = out["job_id"]
        args = mc.build_parser().parse_args(
            [
                "worker",
                "--server", self.url,
                "--token", self.token,
                "--name", "single-slot",
                "--work-dir", str(self.tmp_path / "work_c"),
                "--nnue", "<internal>",
                "--local-bin", f"base={dummy_bin}",
                "--local-bin", f"cand={dummy_bin}",
                "--max-threads", "1",
                "--slots", "1",
                "--poll", "0.02",
                "--no-tc-scaling",
                "--max-loops", "2",
            ]
        )
        worker = mc.ClusterWorker(args)
        played_pairs: list[int] = []
        orig_play = mt.play_opening_pair

        def cancel_during_first_pair(**kwargs: object) -> dict[str, object]:
            played_pairs.append(int(kwargs["pair_idx"]))  # type: ignore[arg-type]
            # Cancel job on Coordinator & deliver cancel signal via heartbeat during pair 0!
            mc.http_json(self.url, f"/api/jobs/{jid}/cancel", "POST", {}, token=self.token)
            worker._send_heartbeat()
            return {
                "pair_idx": kwargs["pair_idx"],
                "opening_id": kwargs["opening"]["id"],  # type: ignore[index]
                "opening_moves": kwargs["opening"]["moves"],  # type: ignore[index]
                "pair_bin": 2,
                "cand_wins": 0,
                "draws": 2,
                "cand_losses": 0,
                "game_cand_black": {"winner": None, "end": "draw_adj", "forfeit": None, "plies": 100, "search": []},
                "game_cand_white": {"winner": None, "end": "draw_adj", "forfeit": None, "plies": 100, "search": []},
            }

        mt.play_opening_pair = cancel_during_first_pair  # type: ignore[assignment]
        try:
            worker.run()
        finally:
            mt.play_opening_pair = orig_play  # type: ignore[assignment]

        # Single-slot worker claimed 2 pairs, but pair 1 MUST NOT enter play_opening_pair after cancel!
        self.assertEqual(played_pairs, [0])
        self.assertEqual(self.store.get_job_detail(jid)["status"], "CANCELLED")

    def test_unreconciled_expired_lease_holds_draining_until_reconciled_or_timeout(self) -> None:
        big_book = write_tiny_openings(self.tmp_path / "rec_book.json", 64)
        for scenario in ("timeout", "clean_reconcile"):
            created = self.store.create_sprt_job(
                {
                    "name": f"reconcile-{scenario}",
                    "preset": "stc",
                    "base_ref": COMMIT_A,
                    "cand_ref": COMMIT_B,
                    "mode": "movetime",
                    "openings": str(big_book),
                    "min_pairs": 20,
                    "max_pairs": 53,
                    "batch_size": 1,
                    "lease_ttl_s": 30.0,
                    "no_nnue": True,
                }
            )
            jid = created["job_id"]
            c_a = self.store.claim_tasks("worker-A", max_tasks=1, max_threads=1)
            self.assertEqual(c_a["tasks"][0]["lease_epoch"], 1)

            # Expire worker-A's lease during running -> moves to 'expired' in task_leases
            with self.store._tx():
                self.store.conn.execute(
                    "UPDATE tasks SET lease_expires_at = ? WHERE job_id = ? AND state = 'leased'",
                    (time.time() - 5.0, jid),
                )
            claimed_b = []
            while True:
                cl = self.store.claim_tasks("worker-B", max_tasks=30, max_threads=30)
                if not cl["job"] or cl["job"]["job_id"] != jid:
                    break
                claimed_b.extend(cl["tasks"])
            self.assertEqual(len(claimed_b), 53)
            r_b = self.store.submit_results(
                "worker-B",
                jid,
                [make_git_result(t["task_idx"], t["lease_epoch"]) for t in claimed_b],
            )
            # NEVER publish H1_ACCEPTED while worker-A's expired epoch-1 lease is unreconciled!
            self.assertEqual(r_b["job_status"], "draining")
            self.assertEqual(self.store.get_job_detail(jid)["status"], "draining")
            self.assertEqual(self.store.get_job_detail(jid)["pending_decision"], "H1_ACCEPTED")

            if scenario == "timeout":
                # Simulate worker-A staying offline past draining reconciliation timeout
                with self.store._tx():
                    self.store.conn.execute(
                        "UPDATE jobs SET draining_since = ? WHERE job_id = ?",
                        (time.time() - 60.0, jid),
                    )
                _ = self.store.get_overview()
                detail = self.store.get_job_detail(jid)
                self.assertEqual(detail["status"], "INVALID")
                self.assertIn("unreconciled expired lease", detail["fault_reason"])
            else:
                # Worker-A returns a clean (fault-free) late result -> reconciles epoch 1 -> H1_ACCEPTED!
                r_late = self.store.submit_results(
                    "worker-A",
                    jid,
                    [make_git_result(0, 1, pair_bin=2, wins=0, draws=2, losses=0)],
                )
                self.assertEqual(r_late["accepted"], 0)
                self.assertEqual(r_late["rejected"], 1)
                self.assertEqual(r_late["job_status"], "H1_ACCEPTED")
                self.assertEqual(self.store.get_job_detail(jid)["status"], "H1_ACCEPTED")

    def test_nnue_pin_at_first_claim_and_409_conflict_requeues_cleanly(self) -> None:
        w1 = self.tmp_path / "nnue_w1.bin.lz4"
        w2 = self.tmp_path / "nnue_w2.bin.lz4"
        w1.write_bytes(b"weight-one")
        w2.write_bytes(b"weight-two")
        w1_sha = mt.sha256_file(w1).lower()
        w2_sha = mt.sha256_file(w2).lower()

        # 1. Atomic pin on first claim prevents worker B (w2) from ever claiming a conflicting task!
        j1 = self.store.create_sprt_job(
            {
                "name": "atomic-claim-pin",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 4,
                "batch_size": 1,
                "no_nnue": False,
            }
        )
        jid1 = j1["job_id"]
        cl_a = self.store.claim_tasks("wA", max_tasks=1, max_threads=1, has_nnue=True, nnue_sha256=w1_sha)
        self.assertIsNotNone(cl_a["job"])
        self.assertEqual(self.store.get_job_detail(jid1)["config"]["effective_nnue_sha256"], w1_sha)
        cl_b = self.store.claim_tasks("wB", max_tasks=1, max_threads=1, has_nnue=True, nnue_sha256=w2_sha)
        self.assertIsNone(cl_b["job"])
        self.store.cancel_job(jid1)

        # 2. Even if two workers somehow claimed before pin (e.g. legacy unfiltered claim),
        #    submitting conflicting weight gets HTTP 409, requeues the task, and worker B
        #    clears its spool & stops renewing instead of livelocking!
        j2 = mc.http_json(
            self.url,
            "/api/jobs",
            "POST",
            {
                "kind": "sprt",
                "name": "conflict-409-requeue",
                "base_ref": COMMIT_A,
                "cand_ref": COMMIT_B,
                "mode": "movetime",
                "openings": str(self.book),
                "max_pairs": 2,
                "batch_size": 1,
                "no_nnue": False,
            },
            token=self.token,
        )
        jid2 = j2["job_id"]
        # Legacy unfiltered claims (no nnue_sha256 sent) so both A and B hold open leases
        c_a = self.store.claim_tasks("wA-legacy", max_tasks=1, max_threads=1)
        c_b = self.store.claim_tasks("wB-legacy", max_tasks=1, max_threads=1)
        t_a, t_b = c_a["tasks"][0], c_b["tasks"][0]
        # A submits first -> pins w1_sha
        ok_a = self.store.submit_results(
            "wA-legacy",
            jid2,
            [make_git_result(t_a["task_idx"], t_a["lease_epoch"], base_nnue_mode="nnue", base_nnue_sha256=w1_sha, cand_nnue_mode="nnue", cand_nnue_sha256=w1_sha)],
        )
        self.assertEqual(ok_a["accepted"], 1)

        # Worker B attempts to flush its spooled w2_sha result over HTTP -> gets 409, drops spool,
        # clears _active_tasks, and Coordinator requeues task 1 back to 'pending' for A!
        args_b = mc.build_parser().parse_args(
            [
                "worker",
                "--server", self.url,
                "--token", self.token,
                "--worker-id", "wB-legacy",
                "--work-dir", str(self.tmp_path / "work_409"),
                "--nnue", str(w2),
                "--max-threads", "1",
                "--slots", "1",
            ]
        )
        worker_b = mc.ClusterWorker(args_b)
        res_b = make_git_result(
            t_b["task_idx"], t_b["lease_epoch"],
            base_nnue_mode="nnue", base_nnue_sha256=w2_sha,
            cand_nnue_mode="nnue", cand_nnue_sha256=w2_sha,
        )
        worker_b._save_pending_result(jid2, res_b)
        self.assertTrue(worker_b._drain_pending_spool(retries=0))
        self.assertEqual(list(worker_b.pending_dir.glob("*.json")), [])
        with worker_b._state_lock:
            self.assertEqual(len(worker_b._active_tasks), 0)
            self.assertIn(jid2, worker_b._job_skip_until)

        # Task 1 MUST now be 'pending' and immediately claimable by worker A!
        cl_a2 = self.store.claim_tasks("wA-legacy", max_tasks=1, max_threads=1, has_nnue=True, nnue_sha256=w1_sha)
        self.assertIsNotNone(cl_a2["job"])
        self.assertEqual(cl_a2["tasks"][0]["task_idx"], t_b["task_idx"])

    def test_explicit_nnue_override_claims_all_batches_and_probes_actual_weight(self) -> None:
        w_default = self.tmp_path / "default_A.bin.lz4"
        w_explicit = self.tmp_path / "explicit_B.bin.lz4"
        w_default.write_bytes(b"default-weight-A")
        w_explicit.write_bytes(b"explicit-weight-B")
        sha_b = mt.sha256_file(w_explicit).lower()

        dummy_bin = self.tmp_path / ("dummy_exp.exe" if sys.platform == "win32" else "dummy_exp")
        dummy_bin.write_bytes(b"mock-explicit-nnue-engine")
        dummy_sha = mt.sha256_file(dummy_bin)
        my_plat = f"{platform.system()}/{platform.machine()}"

        # Test BOTH preset nnue_sha256=sha_b AND omitted nnue_sha256 across 2 separate single-pair batches!
        for preset_sha in (None, sha_b):
            out = mc.http_json(
                self.url,
                "/api/jobs",
                "POST",
                {
                    "kind": "sprt",
                    "name": f"explicit-nnue-{preset_sha is not None}",
                    "base_kind": "external",
                    "base_ref": "base",
                    "base_allowed_sha256": {my_plat: dummy_sha},
                    "cand_kind": "external",
                    "cand_ref": "cand",
                    "cand_allowed_sha256": {my_plat: dummy_sha},
                    "base_opts": {"NNUEFile": str(w_explicit)},
                    "cand_opts": {"NNUEFile": str(w_explicit)},
                    "nnue_sha256": preset_sha,
                    "mode": "clock",
                    "tc": "10+0.1",
                    "openings": str(self.book),
                    "min_pairs": 10,
                    "max_pairs": 2,
                    "batch_size": 1,
                    "no_nnue": False,
                    "no_tc_scaling": False,
                },
                token=self.token,
            )
            jid = out["job_id"]
            args = mc.build_parser().parse_args(
                [
                    "worker",
                    "--server", self.url,
                    "--token", self.token,
                    "--name", "node-default-A",
                    "--work-dir", str(self.tmp_path / f"work_exp_{preset_sha is not None}"),
                    "--nnue", str(w_default),
                    "--local-bin", f"base={dummy_bin}",
                    "--local-bin", f"cand={dummy_bin}",
                    "--max-threads", "1",
                    "--slots", "1",
                    "--poll", "0.02",
                    "--max-loops", "4",
                ]
            )
            worker = mc.ClusterWorker(args)
            probed_nnue_paths: list[Path | None] = []
            played_nnue_files: list[tuple[str, str]] = []
            orig_probe = mt.measure_concurrent_nps
            orig_play = mt.play_opening_pair

            def spy_probe(bin_path: Path, nnue_path: Path | None, concurrency: int = 1, depth: int = 14) -> dict[str, object]:
                probed_nnue_paths.append(nnue_path)
                return {"median_nps": 400000, "nnue_info": "(AVX2)"}

            def spy_play(**kwargs: object) -> dict[str, object]:
                played_nnue_files.append((str(kwargs["base_opts"]["NNUEFile"]), str(kwargs["cand_opts"]["NNUEFile"])))  # type: ignore[index]
                return {
                    "pair_idx": kwargs["pair_idx"],
                    "opening_id": kwargs["opening"]["id"],  # type: ignore[index]
                    "opening_moves": kwargs["opening"]["moves"],  # type: ignore[index]
                    "pair_bin": 2,
                    "cand_wins": 0,
                    "draws": 2,
                    "cand_losses": 0,
                    "game_cand_black": {"winner": None, "end": "draw_adj", "forfeit": None, "plies": 100, "search": []},
                    "game_cand_white": {"winner": None, "end": "draw_adj", "forfeit": None, "plies": 100, "search": []},
                }

            mt.measure_concurrent_nps = spy_probe  # type: ignore[assignment]
            mt.play_opening_pair = spy_play  # type: ignore[assignment]
            try:
                worker.run()
            finally:
                mt.measure_concurrent_nps = orig_probe  # type: ignore[assignment]
                mt.play_opening_pair = orig_play  # type: ignore[assignment]

            detail = self.store.get_job_detail(jid)
            self.assertEqual(detail["done_tasks"], 2)
            self.assertEqual(detail["status"], "INCONCLUSIVE")
            self.assertEqual(detail["config"]["effective_nnue_sha256"], sha_b)
            # Clock probe MUST have received explicit weight B (NOT default weight A)!
            self.assertEqual(len(probed_nnue_paths), 1)
            self.assertEqual(probed_nnue_paths[0].resolve(), w_explicit.resolve())  # type: ignore[union-attr]
            self.assertEqual(len(played_nnue_files), 2)
            for bf, cf in played_nnue_files:
                self.assertEqual(Path(bf).resolve(), w_explicit.resolve())
                self.assertEqual(Path(cf).resolve(), w_explicit.resolve())

    def test_pending_spool_isolated_per_coordinator_url(self) -> None:
        shared_work_dir = self.tmp_path / "shared_work"
        args_a = mc.build_parser().parse_args(
            [
                "worker",
                "--server", self.url,
                "--token", self.token,
                "--worker-id", "w-shared",
                "--work-dir", str(shared_work_dir),
                "--nnue", "<internal>",
                "--max-threads", "1",
                "--slots", "1",
            ]
        )
        worker_a = mc.ClusterWorker(args_a)
        worker_a._save_pending_result("job-only-on-A", {"task_idx": 0, "lease_epoch": 1, "fault": "crash on A"})
        self.assertEqual(len(list(worker_a.pending_dir.glob("*.json"))), 1)

        # Start a second Coordinator B on a different port, pointing a worker with the SAME --work-dir at B
        store_b = mc.ClusterStore(self.tmp_path / "coord_b.db")
        srv_b = mc.ClusterHTTPServer(("127.0.0.1", 0), store_b, self.token)
        url_b = f"http://127.0.0.1:{srv_b.server_address[1]}"
        t_b = threading.Thread(target=srv_b.serve_forever, daemon=True)
        t_b.start()
        try:
            args_b = mc.build_parser().parse_args(
                [
                    "worker",
                    "--server", url_b,
                    "--token", self.token,
                    "--worker-id", "w-shared",
                    "--work-dir", str(shared_work_dir),
                    "--nnue", "<internal>",
                    "--max-threads", "1",
                    "--slots", "1",
                ]
            )
            worker_b = mc.ClusterWorker(args_b)
            self.assertNotEqual(worker_a.pending_dir, worker_b.pending_dir)

            sent_urls: list[str] = []
            orig_http = mc.http_json

            def spy_http(
                base_url: str, path: str, method: str = "GET", payload: dict[str, object] | None = None,
                token: str | None = None, timeout: float = 30.0
            ) -> dict[str, object]:
                sent_urls.append(f"{base_url}{path}")
                return orig_http(base_url, path, method, payload, token, timeout)

            mc.http_json = spy_http  # type: ignore[assignment]
            try:
                self.assertTrue(worker_b._drain_pending_spool(retries=0))
            finally:
                mc.http_json = orig_http  # type: ignore[assignment]

            # Switching --server to Coordinator B MUST NOT replay A's spooled fault to B!
            self.assertEqual(sent_urls, [])
            # And A's spool file remains safely intact for when worker reconnects to A!
            self.assertEqual(len(list(worker_a.pending_dir.glob("*.json"))), 1)
        finally:
            srv_b.shutdown()
            srv_b.server_close()
            store_b.close()


if __name__ == "__main__":
    unittest.main()
