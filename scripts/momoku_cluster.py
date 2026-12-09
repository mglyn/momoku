#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
#
# Copyright (C) 2024-2026 Momoku contributors
#
# This file is part of Momoku.
"""Momoku cross-platform distributed evaluation & tournament cluster.

Lightweight Coordinator + Multi-platform Worker (Linux / Windows / macOS) using
only the Python 3.9+ standard library (HTTP + SQLite WAL + live HTML dashboard).

Key capabilities:
- Distributed Pentanomial SPRT (ordered-prefix scoring, early stop, zero-fault rule)
- Distributed Multi-Version Tournaments (Round-Robin / Gauntlet, Bradley-Terry Elo, N x N crosstable)
- Heterogeneous CPU fairness via per-worker Fishtest/OpenBench single-core NPS scaling
- Multi-thread job scheduling (`slots = max_threads // job_threads`)
- Spot-VM fault tolerance via lease TTL expiration & automatic task requeue
- Compact metric-only wire sync (no bulky per-move PV logs uploaded to the small coordinator)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import momoku_tune as mt  # noqa: E402

DASHBOARD_TEMPLATE = SCRIPT_DIR / "cluster_dashboard_template.html"
DEFAULT_WORKER_STALE_S = 90.0
DEFAULT_LEASE_TTL_S = 600.0
DEFAULT_HEARTBEAT_S = 20.0
TOURNAMENT_PRIOR = 1e-4


def utc_now() -> float:
    return time.time()


def utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ts if ts is not None else time.time()))


def make_job_id(prefix: str) -> str:
    stamp = time.strftime("%m%d-%H%M%S", time.gmtime())
    suffix = hashlib.sha256(f"{time.time_ns()}-{random.random()}".encode()).hexdigest()[:4]
    return f"{prefix}-{stamp}-{suffix}"


def default_worker_preset() -> str:
    if sys.platform == "win32":
        return "native"
    return "linux-native"


def parse_kv_pairs(items: list[str] | None) -> dict[str, str | int]:
    out: dict[str, str | int] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"invalid KEY=VALUE option: {raw!r}")
        k, v = raw.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise ValueError(f"empty key in option: {raw!r}")
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def parse_participant_spec(spec: str) -> dict[str, Any]:
    """Parse 'label|git_ref[|k=v,k2=v2]' into a participant descriptor."""
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"invalid participant {spec!r}; expected 'label|ref' or 'label|ref|Threads=4,Hash=64'")
    label, ref = parts[0], parts[1]
    opts: dict[str, str | int] = {}
    if len(parts) >= 3 and parts[2]:
        opts = parse_kv_pairs([tok for tok in parts[2].split(",") if tok.strip()])
    threads = max(1, int(opts.pop("Threads", 1)))
    return {"label": label, "ref": ref, "threads": threads, "opts": opts}


def resolve_openings_file(spec: str) -> Path:
    low = spec.strip().lower()
    if low in ("stc", "stc_tune", "stc_tune_256"):
        return mt.DEFAULT_STC_OPENINGS
    if low in ("ltc", "ltc_validate", "ltc_validate_256"):
        return mt.DEFAULT_LTC_OPENINGS
    p = Path(spec).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"openings file not found: {p}")
    return p


def build_scheduled_openings(
    openings_path: Path, count: int, seed: int, mode: str, draw_adj: dict[str, int] | None
) -> list[dict[str, Any]]:
    openings = mt.load_match_openings(openings_path, draw_adj)
    rng = random.Random(seed)
    rng.shuffle(openings)
    if count > len(openings):
        if mode == "nodes":
            return openings
        return (openings * ((count // len(openings)) + 1))[:count]
    return openings[:count]


def format_budget_label(cfg: dict[str, Any]) -> str:
    mode = cfg["mode"]
    if mode == "clock":
        return f"clock {cfg['tc']}"
    if mode == "nodes":
        return f"{int(cfg['nodes']):,} nodes"
    return f"{int(cfg['movetime'])} ms/move"


def compute_bradley_terry(
    participants: list[dict[str, Any]], matchups: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compute regularized Bradley-Terry MLE Elo ratings and approximate 95% error bars.

    Anchored so participant 0 sits at 0.0 Elo (when >= 1 participant).
    """
    n = len(participants)
    if n == 0:
        return []

    wins = [0] * n
    draws = [0] * n
    losses = [0] * n
    games = [0] * n
    # w_mat[i][j] = effective score of i against j (win=1, draw=0.5), n_mat[i][j] = total games
    w_mat = [[0.0] * n for _ in range(n)]
    n_mat = [[0.0] * n for _ in range(n)]

    for m in matchups:
        i, j = int(m["p1"]), int(m["p2"])
        g = int(m["games"])
        if g <= 0:
            continue
        w1, d, w2 = int(m["p1_wins"]), int(m["draws"]), int(m["p2_wins"])
        wins[i] += w1
        draws[i] += d
        losses[i] += w2
        games[i] += g
        wins[j] += w2
        draws[j] += d
        losses[j] += w1
        games[j] += g
        s1 = w1 + 0.5 * d
        s2 = w2 + 0.5 * d
        w_mat[i][j] += s1
        w_mat[j][i] += s2
        n_mat[i][j] += g
        n_mat[j][i] += g

    # Tiny symmetric virtual draw prior keeps strengths finite even with 100%/0% scores
    strength = [1.0] * n
    for _ in range(200):
        max_rel = 0.0
        new_s = [1.0] * n
        for i in range(n):
            num = 0.0
            den = 0.0
            for j in range(n):
                if i == j:
                    continue
                nij = n_mat[i][j] + 2.0 * TOURNAMENT_PRIOR
                wij = w_mat[i][j] + TOURNAMENT_PRIOR
                num += wij
                den += nij / (strength[i] + strength[j])
            val = num / max(den, 1e-12)
            new_s[i] = val
        # Geometric-mean normalize for numerical stability
        gmean = math.exp(sum(math.log(max(x, 1e-12)) for x in new_s) / n)
        new_s = [x / gmean for x in new_s]
        for i in range(n):
            rel = abs(new_s[i] - strength[i]) / max(strength[i], 1e-12)
            if rel > max_rel:
                max_rel = rel
        strength = new_s
        if max_rel < 1e-9:
            break

    # Convert log-strength to Elo, anchored to participant 0 = 0.0
    scale = 400.0 / math.log(10.0)
    log_s = [math.log(max(x, 1e-12)) for x in strength]
    anchor = log_s[0]
    elos = [(ls - anchor) * scale for ls in log_s]

    # Approximate standard error via Fisher information diagonal in log-strength space
    err95: list[float] = []
    for i in range(n):
        info = 0.0
        for j in range(n):
            if i == j or n_mat[i][j] <= 0:
                continue
            p_ij = strength[i] / (strength[i] + strength[j])
            info += n_mat[i][j] * p_ij * (1.0 - p_ij)
        if info > 1e-6:
            se_elo = scale / math.sqrt(info)
            err95.append(min(999.9, 1.95996398454 * se_elo))
        else:
            err95.append(0.0)

    rankings = []
    for i, p in enumerate(participants):
        sc = (wins[i] + 0.5 * draws[i]) / games[i] if games[i] > 0 else 0.5
        rankings.append(
            {
                "idx": i,
                "label": p["label"],
                "ref": p["ref"],
                "threads": int(p.get("threads", 1)),
                "opts": p.get("opts", {}),
                "elo": round(elos[i], 2),
                "err95": round(err95[i], 2),
                "score": round(sc, 6),
                "wins": wins[i],
                "draws": draws[i],
                "losses": losses[i],
                "games": games[i],
            }
        )
    rankings.sort(key=lambda r: (-r["elo"], -r["score"], r["idx"]))
    return rankings


# ---------------------------------------------------------------------------
# Coordinator Persistent Store (SQLite WAL + RLock)
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=10000;

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    platform TEXT NOT NULL,
    arch TEXT NOT NULL,
    isa TEXT NOT NULL DEFAULT '',
    cpu_count INTEGER NOT NULL DEFAULT 1,
    max_threads INTEGER NOT NULL DEFAULT 1,
    slots INTEGER NOT NULL DEFAULT 1,
    busy_slots INTEGER NOT NULL DEFAULT 0,
    current_job_id TEXT,
    last_nps INTEGER NOT NULL DEFAULT 0,
    pairs_done INTEGER NOT NULL DEFAULT 0,
    last_seen REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'online'
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    required_threads INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    fault_reason TEXT
);

CREATE TABLE IF NOT EXISTS tasks (
    job_id TEXT NOT NULL,
    task_idx INTEGER NOT NULL,
    matchup_id INTEGER NOT NULL DEFAULT 0,
    pair_idx INTEGER NOT NULL,
    opening_id TEXT NOT NULL,
    opening_moves_json TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    lease_worker TEXT,
    lease_expires_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    completed_at REAL,
    PRIMARY KEY (job_id, task_idx)
);

CREATE INDEX IF NOT EXISTS idx_tasks_claim ON tasks (job_id, state, task_idx);
CREATE INDEX IF NOT EXISTS idx_tasks_completed ON tasks (completed_at);

CREATE TABLE IF NOT EXISTS job_trajectory (
    job_id TEXT NOT NULL,
    prefix_pairs INTEGER NOT NULL,
    llr REAL NOT NULL,
    elo REAL NOT NULL,
    elo_err95 REAL NOT NULL,
    PRIMARY KEY (job_id, prefix_pairs)
);
"""


class ClusterStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(SCHEMA_SQL)
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # -- Workers --

    def upsert_worker_heartbeat(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        wid = str(payload["worker_id"]).strip()
        if not wid:
            raise ValueError("worker_id is required")
        name = str(payload.get("name") or wid)
        plat = str(payload.get("platform") or "unknown")
        arch = str(payload.get("arch") or "unknown")
        isa = str(payload.get("isa") or "")
        cpu_count = max(1, int(payload.get("cpu_count", 1)))
        max_threads = max(1, int(payload.get("max_threads", cpu_count)))
        slots = max(1, int(payload.get("slots", 1)))
        busy_slots = max(0, int(payload.get("busy_slots", 0)))
        current_job_id = payload.get("current_job_id")
        last_nps = max(0, int(payload.get("last_nps", 0)))
        lease_ttl = max(30.0, float(payload.get("lease_ttl_s", DEFAULT_LEASE_TTL_S)))
        active_tasks = payload.get("active_tasks") or []  # list of [job_id, task_idx]
        status = "busy" if busy_slots > 0 else "online"

        with self._lock:
            self.conn.execute(
                """
                INSERT INTO workers (worker_id, name, platform, arch, isa, cpu_count, max_threads,
                                     slots, busy_slots, current_job_id, last_nps, pairs_done, last_seen, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    name=excluded.name,
                    platform=excluded.platform,
                    arch=excluded.arch,
                    isa=CASE WHEN excluded.isa != '' THEN excluded.isa ELSE workers.isa END,
                    cpu_count=excluded.cpu_count,
                    max_threads=excluded.max_threads,
                    slots=excluded.slots,
                    busy_slots=excluded.busy_slots,
                    current_job_id=excluded.current_job_id,
                    last_nps=CASE WHEN excluded.last_nps > 0 THEN excluded.last_nps ELSE workers.last_nps END,
                    last_seen=excluded.last_seen,
                    status=excluded.status
                """,
                (wid, name, plat, arch, isa, cpu_count, max_threads, slots, busy_slots,
                 current_job_id, last_nps, now, status),
            )
            # Renew leases on active tasks and collect jobs that are no longer running
            cancel_jobs: set[str] = set()
            checked_jobs: dict[str, str] = {}
            for item in active_tasks:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    continue
                jid, tidx = str(item[0]), int(item[1])
                if jid not in checked_jobs:
                    row = self.conn.execute("SELECT status FROM jobs WHERE job_id=?", (jid,)).fetchone()
                    checked_jobs[jid] = row["status"] if row else "CANCELLED"
                if checked_jobs[jid] != "running":
                    cancel_jobs.add(jid)
                else:
                    self.conn.execute(
                        "UPDATE tasks SET lease_expires_at=? WHERE job_id=? AND task_idx=? AND state='leased' AND lease_worker=?",
                        (now + lease_ttl, jid, tidx, wid),
                    )
            if current_job_id and str(current_job_id) not in checked_jobs:
                row = self.conn.execute("SELECT status FROM jobs WHERE job_id=?", (str(current_job_id),)).fetchone()
                if not row or row["status"] != "running":
                    cancel_jobs.add(str(current_job_id))
            self.conn.commit()
        return {"ok": True, "server_time": now, "cancel_jobs": sorted(cancel_jobs)}

    # -- Job Creation --

    def create_sprt_job(self, spec: dict[str, Any]) -> dict[str, Any]:
        preset = str(spec.get("preset") or "stc")
        preset_cfg = mt.PRESETS.get(preset, mt.PRESETS["stc"])
        mode = str(spec.get("mode") or "clock")
        tc = str(spec.get("tc") or preset_cfg["tc"])
        if mode == "clock":
            mt.parse_tc(tc)
        elo0 = float(spec["elo0"]) if spec.get("elo0") is not None else float(preset_cfg["elo0"])
        elo1 = float(spec["elo1"]) if spec.get("elo1") is not None else float(preset_cfg["elo1"])
        alpha = float(spec.get("alpha", preset_cfg["alpha"]))
        beta = float(spec.get("beta", preset_cfg["beta"]))
        max_pairs = int(spec.get("max_pairs") or preset_cfg["max_pairs"])
        min_pairs = int(spec.get("min_pairs", 20))
        threads = max(1, int(spec.get("threads", 1)))
        hash_mb = max(1, int(spec.get("hash_mb", 32)))
        seed = int(spec.get("seed", 42))
        batch_size = max(1, int(spec.get("batch_size", 2)))
        draw_adj = None if spec.get("no_draw_adjudication") else mt.normalize_draw_adjudication(spec.get("draw_adjudication"))
        openings_spec = str(spec.get("openings") or ("ltc" if preset in ("ltc", "simplify") else "stc"))
        openings_path = resolve_openings_file(openings_spec)
        scheduled = build_scheduled_openings(openings_path, max_pairs, seed, mode, draw_adj)
        max_pairs = len(scheduled)

        job_id = str(spec.get("job_id") or make_job_id("sprt"))
        name = str(spec.get("name") or f"{spec['cand_ref']} vs {spec['base_ref']} ({preset.upper()})")
        cfg = {
            "preset": preset,
            "base_ref": str(spec["base_ref"]),
            "cand_ref": str(spec["cand_ref"]),
            "base_opts": dict(spec.get("base_opts") or {}),
            "cand_opts": dict(spec.get("cand_opts") or {}),
            "mode": mode,
            "tc": tc if mode == "clock" else None,
            "nodes": int(spec.get("nodes", 10000)),
            "movetime": int(spec.get("movetime", 250)),
            "no_tc_scaling": bool(spec.get("no_tc_scaling", False)),
            "threads": threads,
            "hash_mb": hash_mb,
            "use_nnue": not bool(spec.get("no_nnue", False)),
            "nnue_sha256": spec.get("nnue_sha256"),
            "elo0": elo0,
            "elo1": elo1,
            "alpha": alpha,
            "beta": beta,
            "min_pairs": min_pairs,
            "max_pairs": max_pairs,
            "seed": seed,
            "batch_size": batch_size,
            "watchdog_s": float(spec.get("watchdog_s", 60.0)),
            "lease_ttl_s": float(spec.get("lease_ttl_s", DEFAULT_LEASE_TTL_S)),
            "openings_name": openings_path.name,
            "openings_sha256": mt.sha256_file(openings_path),
            "draw_adjudication": draw_adj,
        }
        empty_sprt = dataclasses.asdict(mt.compute_pentanomial_sprt([0, 0, 0, 0, 0], 0, 0, 0, elo0, elo1, alpha, beta))
        summary = {"sprt": empty_sprt, "prefix_pairs": 0}
        now = utc_now()

        with self._lock:
            self.conn.execute(
                """
                INSERT INTO jobs (job_id, name, kind, status, priority, required_threads,
                                  created_at, config_json, summary_json)
                VALUES (?, ?, 'sprt', 'queued', ?, ?, ?, ?, ?)
                """,
                (job_id, name, int(spec.get("priority", 0)), threads, now, json.dumps(cfg), json.dumps(summary)),
            )
            self.conn.executemany(
                """
                INSERT INTO tasks (job_id, task_idx, matchup_id, pair_idx, opening_id, opening_moves_json, state)
                VALUES (?, ?, 0, ?, ?, ?, 'pending')
                """,
                [(job_id, idx, idx, op["id"], json.dumps(op["moves"])) for idx, op in enumerate(scheduled)],
            )
            self.conn.commit()
        return {"job_id": job_id, "name": name, "kind": "sprt", "total_tasks": max_pairs}

    def create_tournament_job(self, spec: dict[str, Any]) -> dict[str, Any]:
        participants = list(spec.get("participants") or [])
        if len(participants) < 2:
            raise ValueError("tournament requires at least 2 participants")
        fmt = str(spec.get("format") or "round-robin").lower()
        if fmt not in ("round-robin", "gauntlet"):
            raise ValueError(f"unsupported tournament format: {fmt!r}")

        mode = str(spec.get("mode") or "clock")
        tc = str(spec.get("tc") or "10+0.1")
        if mode == "clock":
            mt.parse_tc(tc)
        pairs_per_matchup = max(1, int(spec.get("pairs_per_matchup", 50)))
        hash_mb = max(1, int(spec.get("hash_mb", 32)))
        seed = int(spec.get("seed", 42))
        batch_size = max(1, int(spec.get("batch_size", 2)))
        draw_adj = None if spec.get("no_draw_adjudication") else mt.normalize_draw_adjudication(spec.get("draw_adjudication"))
        openings_spec = str(spec.get("openings") or "stc")
        openings_path = resolve_openings_file(openings_spec)
        scheduled = build_scheduled_openings(openings_path, pairs_per_matchup, seed, mode, draw_adj)
        pairs_per_matchup = len(scheduled)

        # Build matchup pairs (p1, p2)
        matchups: list[dict[str, Any]] = []
        if fmt == "gauntlet":
            for j in range(1, len(participants)):
                matchups.append({"matchup_id": len(matchups), "p1": 0, "p2": j})
        else:
            for i in range(len(participants)):
                for j in range(i + 1, len(participants)):
                    matchups.append({"matchup_id": len(matchups), "p1": i, "p2": j})

        req_threads = max(int(p.get("threads", 1)) for p in participants)
        job_id = str(spec.get("job_id") or make_job_id("tour"))
        name = str(spec.get("name") or f"Tournament ({len(participants)} engines, {fmt})")
        cfg = {
            "format": fmt,
            "participants": participants,
            "matchups": matchups,
            "pairs_per_matchup": pairs_per_matchup,
            "mode": mode,
            "tc": tc if mode == "clock" else None,
            "nodes": int(spec.get("nodes", 10000)),
            "movetime": int(spec.get("movetime", 250)),
            "no_tc_scaling": bool(spec.get("no_tc_scaling", False)),
            "hash_mb": hash_mb,
            "use_nnue": not bool(spec.get("no_nnue", False)),
            "nnue_sha256": spec.get("nnue_sha256"),
            "seed": seed,
            "batch_size": batch_size,
            "watchdog_s": float(spec.get("watchdog_s", 60.0)),
            "lease_ttl_s": float(spec.get("lease_ttl_s", DEFAULT_LEASE_TTL_S)),
            "openings_name": openings_path.name,
            "openings_sha256": mt.sha256_file(openings_path),
            "draw_adjudication": draw_adj,
        }

        # Interleave tasks across matchups by pair_idx so every matchup progresses evenly!
        task_rows = []
        tidx = 0
        for p_idx in range(pairs_per_matchup):
            op = scheduled[p_idx]
            op_moves = json.dumps(op["moves"])
            for m in matchups:
                task_rows.append((job_id, tidx, m["matchup_id"], p_idx, op["id"], op_moves))
                tidx += 1

        empty_matchups = [
            {
                "matchup_id": m["matchup_id"],
                "p1": m["p1"],
                "p2": m["p2"],
                "p1_label": participants[m["p1"]]["label"],
                "p2_label": participants[m["p2"]]["label"],
                "pairs": 0,
                "games": 0,
                "p1_wins": 0,
                "draws": 0,
                "p2_wins": 0,
                "score": 0.5,
                "elo": 0.0,
                "elo_err95": 0.0,
                "pentanomial": [0, 0, 0, 0, 0],
            }
            for m in matchups
        ]
        summary = {"rankings": compute_bradley_terry(participants, empty_matchups), "matchups": empty_matchups}
        now = utc_now()

        with self._lock:
            self.conn.execute(
                """
                INSERT INTO jobs (job_id, name, kind, status, priority, required_threads,
                                  created_at, config_json, summary_json)
                VALUES (?, ?, 'tournament', 'queued', ?, ?, ?, ?, ?)
                """,
                (job_id, name, int(spec.get("priority", 0)), req_threads, now, json.dumps(cfg), json.dumps(summary)),
            )
            self.conn.executemany(
                """
                INSERT INTO tasks (job_id, task_idx, matchup_id, pair_idx, opening_id, opening_moves_json, state)
                VALUES (?, ?, ?, ?, ?, ?, 'pending')
                """,
                task_rows,
            )
            self.conn.commit()
        return {"job_id": job_id, "name": name, "kind": "tournament", "total_tasks": len(task_rows)}

    # -- Task Claim / Submit / Release / Cancel --

    def _reclaim_expired_locked(self, now: float) -> None:
        self.conn.execute(
            "UPDATE tasks SET state='pending', lease_worker=NULL, lease_expires_at=NULL "
            "WHERE state='leased' AND lease_expires_at < ?",
            (now,),
        )

    def claim_tasks(self, worker_id: str, max_tasks: int, max_threads: int) -> dict[str, Any]:
        now = utc_now()
        max_tasks = max(1, min(64, int(max_tasks)))
        max_threads = max(1, int(max_threads))

        with self._lock:
            self._reclaim_expired_locked(now)
            # Prefer already-running job, then highest-priority queued job that fits worker threads
            job_rows = self.conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('running', 'queued') AND required_threads <= ?
                ORDER BY CASE WHEN status='running' THEN 0 ELSE 1 END, priority DESC, created_at ASC
                """,
                (max_threads,),
            ).fetchall()

            for job in job_rows:
                jid = job["job_id"]
                cfg = json.loads(job["config_json"])
                lease_ttl = max(30.0, float(cfg.get("lease_ttl_s", DEFAULT_LEASE_TTL_S)))
                req_threads = max(1, int(job["required_threads"]))
                batch_size = max(1, int(cfg.get("batch_size", 2)))
                effective_limit = max(1, min(max_tasks, (max_threads // req_threads) * batch_size))
                rows = self.conn.execute(
                    """
                    SELECT task_idx, matchup_id, pair_idx, opening_id, opening_moves_json
                    FROM tasks
                    WHERE job_id=? AND state='pending'
                    ORDER BY task_idx ASC
                    LIMIT ?
                    """,
                    (jid, effective_limit),
                ).fetchall()
                if not rows:
                    continue

                if job["status"] == "queued":
                    self.conn.execute(
                        "UPDATE jobs SET status='running', started_at=COALESCE(started_at, ?) WHERE job_id=?",
                        (now, jid),
                    )
                t_indices = [r["task_idx"] for r in rows]
                self.conn.executemany(
                    """
                    UPDATE tasks
                    SET state='leased', lease_worker=?, lease_expires_at=?, attempts=attempts+1
                    WHERE job_id=? AND task_idx=?
                    """,
                    [(worker_id, now + lease_ttl, jid, tidx) for tidx in t_indices],
                )
                self.conn.commit()
                return {
                    "job": {
                        "job_id": jid,
                        "name": job["name"],
                        "kind": job["kind"],
                        "config": cfg,
                    },
                    "tasks": [
                        {
                            "task_idx": r["task_idx"],
                            "matchup_id": r["matchup_id"],
                            "pair_idx": r["pair_idx"],
                            "opening_id": r["opening_id"],
                            "opening_moves": json.loads(r["opening_moves_json"]),
                        }
                        for r in rows
                    ],
                }
            self.conn.commit()
        return {"job": None, "tasks": []}

    def release_tasks(self, worker_id: str, job_id: str | None = None, task_indices: list[int] | None = None) -> int:
        with self._lock:
            if job_id and task_indices:
                cur = self.conn.executemany(
                    "UPDATE tasks SET state='pending', lease_worker=NULL, lease_expires_at=NULL "
                    "WHERE job_id=? AND task_idx=? AND state='leased' AND lease_worker=?",
                    [(job_id, int(t), worker_id) for t in task_indices],
                )
                count = cur.rowcount
            elif job_id:
                cur = self.conn.execute(
                    "UPDATE tasks SET state='pending', lease_worker=NULL, lease_expires_at=NULL "
                    "WHERE job_id=? AND state='leased' AND lease_worker=?",
                    (job_id, worker_id),
                )
                count = cur.rowcount
            else:
                cur = self.conn.execute(
                    "UPDATE tasks SET state='pending', lease_worker=NULL, lease_expires_at=NULL "
                    "WHERE state='leased' AND lease_worker=?",
                    (worker_id,),
                )
                count = cur.rowcount
            self.conn.commit()
        return count

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            row = self.conn.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                raise KeyError(f"job not found: {job_id}")
            if row["status"] in ("running", "queued"):
                self.conn.execute(
                    "UPDATE jobs SET status='CANCELLED', finished_at=? WHERE job_id=?",
                    (now, job_id),
                )
                self.conn.execute(
                    "UPDATE tasks SET state='cancelled', lease_worker=NULL, lease_expires_at=NULL "
                    "WHERE job_id=? AND state IN ('pending', 'leased')",
                    (job_id,),
                )
                self.conn.commit()
                return {"job_id": job_id, "status": "CANCELLED"}
            return {"job_id": job_id, "status": row["status"]}

    def submit_results(self, worker_id: str, job_id: str, results: list[dict[str, Any]]) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            job = self.conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not job:
                raise KeyError(f"job not found: {job_id}")
            if job["status"] not in ("running", "queued"):
                return {"accepted": 0, "job_status": job["status"]}

            accepted = 0
            fault_msg: str | None = None
            for res in results:
                tidx = int(res["task_idx"])
                trow = self.conn.execute(
                    "SELECT state FROM tasks WHERE job_id=? AND task_idx=?", (job_id, tidx)
                ).fetchone()
                if not trow or trow["state"] == "done":
                    continue
                if res.get("fault"):
                    fault_msg = f"pair {tidx} ({worker_id}): {res['fault']}"
                elif res.get("forfeit"):
                    fault_msg = f"pair {tidx} ({worker_id}): time_forfeit {res['forfeit']}"

                stored = dict(res)
                stored["worker_id"] = worker_id
                self.conn.execute(
                    """
                    UPDATE tasks
                    SET state='done', lease_worker=?, lease_expires_at=NULL, result_json=?, completed_at=?
                    WHERE job_id=? AND task_idx=?
                    """,
                    (worker_id, json.dumps(stored), now, job_id, tidx),
                )
                accepted += 1

            if accepted > 0:
                self.conn.execute(
                    "UPDATE workers SET pairs_done = pairs_done + ?, last_seen=? WHERE worker_id=?",
                    (accepted, now, worker_id),
                )

            cfg = json.loads(job["config_json"])
            new_status = job["status"]
            if fault_msg:
                new_status = "INVALID"
                self.conn.execute(
                    "UPDATE jobs SET status='INVALID', fault_reason=?, finished_at=? WHERE job_id=?",
                    (fault_msg, now, job_id),
                )
                self.conn.execute(
                    "UPDATE tasks SET state='cancelled', lease_worker=NULL, lease_expires_at=NULL "
                    "WHERE job_id=? AND state IN ('pending', 'leased')",
                    (job_id,),
                )
            elif job["kind"] == "sprt":
                new_status = self._recompute_sprt_locked(job_id, cfg, now)
            elif job["kind"] == "tournament":
                new_status = self._recompute_tournament_locked(job_id, cfg, now)

            self.conn.commit()
        return {"accepted": accepted, "job_status": new_status}

    def _recompute_sprt_locked(self, job_id: str, cfg: dict[str, Any], now: float) -> str:
        # Ordered-prefix Pentanomial SPRT (0..prefix-1 contiguous)
        rows = self.conn.execute(
            "SELECT task_idx, state, result_json FROM tasks WHERE job_id=? ORDER BY task_idx ASC",
            (job_id,),
        ).fetchall()
        ptnml = [0, 0, 0, 0, 0]
        wins = draws = losses = 0
        prefix = 0
        # Load existing max trajectory point so we append new prefix points incrementally
        last_traj_row = self.conn.execute(
            "SELECT MAX(prefix_pairs) AS m FROM job_trajectory WHERE job_id=?", (job_id,)
        ).fetchone()
        last_traj = int(last_traj_row["m"] or 0)

        new_traj: list[tuple[str, int, float, float, float]] = []
        decision: str | None = None
        min_pairs = int(cfg.get("min_pairs", 20))
        max_pairs = int(cfg["max_pairs"])

        for r in rows:
            if r["state"] != "done" or r["task_idx"] != prefix:
                break
            res = json.loads(r["result_json"])
            pb = int(res["pair_bin"])
            ptnml[pb] += 1
            wins += int(res["wins"])
            draws += int(res["draws"])
            losses += int(res["losses"])
            prefix += 1

            stats = mt.compute_pentanomial_sprt(
                ptnml, wins, draws, losses, cfg["elo0"], cfg["elo1"], cfg["alpha"], cfg["beta"]
            )
            if prefix > last_traj:
                new_traj.append((job_id, prefix, round(stats.llr, 4), round(stats.elo, 3), round(stats.elo_err95, 3)))
            if prefix >= min_pairs and stats.status in ("H1_ACCEPTED", "H0_REJECTED"):
                decision = stats.status
                break

        if new_traj:
            self.conn.executemany(
                "INSERT OR REPLACE INTO job_trajectory (job_id, prefix_pairs, llr, elo, elo_err95) VALUES (?, ?, ?, ?, ?)",
                new_traj,
            )

        final_stats = mt.compute_pentanomial_sprt(
            ptnml, wins, draws, losses, cfg["elo0"], cfg["elo1"], cfg["alpha"], cfg["beta"]
        )
        if decision is None and prefix >= max_pairs:
            decision = final_stats.status if final_stats.status in ("H1_ACCEPTED", "H0_REJECTED") else "INCONCLUSIVE"

        new_status = decision or "running"
        summary = {"sprt": dataclasses.asdict(final_stats), "prefix_pairs": prefix}
        if decision:
            self.conn.execute(
                "UPDATE jobs SET status=?, summary_json=?, finished_at=? WHERE job_id=?",
                (new_status, json.dumps(summary), now, job_id),
            )
            self.conn.execute(
                "UPDATE tasks SET state='cancelled', lease_worker=NULL, lease_expires_at=NULL "
                "WHERE job_id=? AND state IN ('pending', 'leased')",
                (job_id,),
            )
        else:
            self.conn.execute(
                "UPDATE jobs SET status='running', summary_json=? WHERE job_id=?",
                (json.dumps(summary), job_id),
            )
        return new_status

    def _recompute_tournament_locked(self, job_id: str, cfg: dict[str, Any], now: float) -> str:
        participants = cfg["participants"]
        matchup_defs = cfg["matchups"]
        agg: dict[int, dict[str, Any]] = {}
        for m in matchup_defs:
            mid = int(m["matchup_id"])
            agg[mid] = {
                "matchup_id": mid,
                "p1": int(m["p1"]),
                "p2": int(m["p2"]),
                "p1_label": participants[int(m["p1"])]["label"],
                "p2_label": participants[int(m["p2"])]["label"],
                "pairs": 0,
                "games": 0,
                "p1_wins": 0,
                "draws": 0,
                "p2_wins": 0,
                "pentanomial": [0, 0, 0, 0, 0],
            }

        rows = self.conn.execute(
            "SELECT matchup_id, state, result_json FROM tasks WHERE job_id=?", (job_id,)
        ).fetchall()
        total = len(rows)
        done = 0
        for r in rows:
            if r["state"] != "done":
                continue
            done += 1
            res = json.loads(r["result_json"])
            m = agg[int(r["matchup_id"])]
            m["pairs"] += 1
            m["games"] += 2
            m["p1_wins"] += int(res["wins"])
            m["draws"] += int(res["draws"])
            m["p2_wins"] += int(res["losses"])
            m["pentanomial"][int(res["pair_bin"])] += 1

        matchups_out = []
        for mid in sorted(agg):
            m = agg[mid]
            st = mt.compute_pentanomial_sprt(
                m["pentanomial"], m["p1_wins"], m["draws"], m["p2_wins"], 0.0, 10.0
            )
            m["score"] = round(st.score, 6)
            m["elo"] = round(st.elo, 2)
            m["elo_err95"] = round(st.elo_err95, 2)
            matchups_out.append(m)

        rankings = compute_bradley_terry(participants, matchups_out)
        summary = {"rankings": rankings, "matchups": matchups_out}
        finished = total > 0 and done >= total
        new_status = "COMPLETED" if finished else "running"
        if finished:
            self.conn.execute(
                "UPDATE jobs SET status='COMPLETED', summary_json=?, finished_at=? WHERE job_id=?",
                (json.dumps(summary), now, job_id),
            )
        else:
            self.conn.execute(
                "UPDATE jobs SET status='running', summary_json=? WHERE job_id=?",
                (json.dumps(summary), job_id),
            )
        return new_status

    # -- Read Views (Dashboard & CLI) --

    def _worker_breakdown_locked(self, job_id: str) -> list[dict[str, Any]]:
        w_names = {
            r["worker_id"]: r["name"]
            for r in self.conn.execute("SELECT worker_id, name FROM workers").fetchall()
        }
        rows = self.conn.execute(
            "SELECT result_json FROM tasks WHERE job_id=? AND state='done'", (job_id,)
        ).fetchall()
        by_w: dict[str, dict[str, Any]] = {}
        for r in rows:
            res = json.loads(r["result_json"])
            wid = str(res.get("worker_id") or "unknown")
            b = by_w.setdefault(
                wid,
                {
                    "worker_id": wid,
                    "worker_name": w_names.get(wid, wid),
                    "pairs": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                    "nps_vals": [],
                    "tc_scales": [],
                    "db": [],
                    "dc": [],
                },
            )
            b["pairs"] += 1
            b["wins"] += int(res.get("wins", 0))
            b["draws"] += int(res.get("draws", 0))
            b["losses"] += int(res.get("losses", 0))
            if res.get("worker_nps"):
                b["nps_vals"].append(float(res["worker_nps"]))
            if res.get("tc_scale"):
                b["tc_scales"].append(float(res["tc_scale"]))
            if res.get("avg_depth_a") is not None:
                b["db"].append(float(res["avg_depth_a"]))
            if res.get("avg_depth_b") is not None:
                b["dc"].append(float(res["avg_depth_b"]))

        out = []
        for b in by_w.values():
            out.append(
                {
                    "worker_id": b["worker_id"],
                    "worker_name": b["worker_name"],
                    "pairs": b["pairs"],
                    "wins": b["wins"],
                    "draws": b["draws"],
                    "losses": b["losses"],
                    "median_nps": int(sum(b["nps_vals"]) / len(b["nps_vals"])) if b["nps_vals"] else 0,
                    "tc_scale": round(sum(b["tc_scales"]) / len(b["tc_scales"]), 4) if b["tc_scales"] else 1.0,
                    "avg_depth_base": round(sum(b["db"]) / len(b["db"]), 2) if b["db"] else None,
                    "avg_depth_cand": round(sum(b["dc"]) / len(b["dc"]), 2) if b["dc"] else None,
                }
            )
        out.sort(key=lambda x: (-x["pairs"], x["worker_name"]))
        return out

    def get_overview(self) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            self._reclaim_expired_locked(now)
            self.conn.commit()
            w_rows = self.conn.execute("SELECT * FROM workers ORDER BY last_seen DESC").fetchall()
            workers = []
            online_w = busy_slots = total_slots = total_threads = 0
            for w in w_rows:
                age = max(0.0, now - float(w["last_seen"]))
                if age <= DEFAULT_WORKER_STALE_S:
                    live_st = "busy" if int(w["busy_slots"]) > 0 else "online"
                    online_w += 1
                    busy_slots += int(w["busy_slots"])
                    total_slots += int(w["slots"])
                    total_threads += int(w["max_threads"])
                elif age <= DEFAULT_WORKER_STALE_S * 4:
                    live_st = "stale"
                else:
                    live_st = "offline"
                workers.append(
                    {
                        "worker_id": w["worker_id"],
                        "name": w["name"],
                        "platform": w["platform"],
                        "arch": w["arch"],
                        "isa": w["isa"],
                        "cpu_count": w["cpu_count"],
                        "max_threads": w["max_threads"],
                        "slots": w["slots"],
                        "busy_slots": w["busy_slots"] if age <= DEFAULT_WORKER_STALE_S else 0,
                        "current_job_id": w["current_job_id"] if age <= DEFAULT_WORKER_STALE_S else None,
                        "last_nps": w["last_nps"],
                        "pairs_done": w["pairs_done"],
                        "age_s": round(age, 1),
                        "live_status": live_st,
                    }
                )

            # Throughput over last 5 minutes
            recent_pairs = self.conn.execute(
                "SELECT COUNT(*) AS c FROM tasks WHERE state='done' AND completed_at >= ?",
                (now - 300.0,),
            ).fetchone()["c"]
            total_pairs_done = self.conn.execute(
                "SELECT COUNT(*) AS c FROM tasks WHERE state='done'"
            ).fetchone()["c"]

            # Task counts per job
            tc_rows = self.conn.execute(
                "SELECT job_id, state, COUNT(*) AS c FROM tasks GROUP BY job_id, state"
            ).fetchall()
            tcounts: dict[str, dict[str, int]] = {}
            for r in tc_rows:
                tcounts.setdefault(r["job_id"], {})[r["state"]] = int(r["c"])

            j_rows = self.conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 50").fetchall()
            jobs = []
            running_jobs = queued_jobs = 0
            for j in j_rows:
                jid = j["job_id"]
                cfg = json.loads(j["config_json"])
                sm = json.loads(j["summary_json"])
                cs = tcounts.get(jid, {})
                done_t = cs.get("done", 0)
                leased_t = cs.get("leased", 0)
                total_t = sum(cs.values())
                if j["status"] == "running":
                    running_jobs += 1
                elif j["status"] == "queued":
                    queued_jobs += 1
                if j["kind"] == "sprt":
                    t_label = f"{cfg.get('threads', 1)}T"
                else:
                    ts = sorted({int(p.get("threads", 1)) for p in cfg["participants"]})
                    t_label = "/".join(f"{t}T" for t in ts)
                entry = {
                    "job_id": jid,
                    "name": j["name"],
                    "kind": j["kind"],
                    "status": j["status"],
                    "budget_label": format_budget_label(cfg),
                    "threads_label": t_label,
                    "done_tasks": done_t,
                    "leased_tasks": leased_t,
                    "total_tasks": total_t,
                    "created_at": utc_iso(j["created_at"]),
                }
                if j["kind"] == "sprt":
                    entry["sprt"] = sm.get("sprt")
                else:
                    rks = sm.get("rankings") or []
                    entry["leader"] = rks[0] if rks else None
                jobs.append(entry)

        return {
            "server_host": socket.gethostname(),
            "server_time": utc_iso(now),
            "python_version": platform.python_version(),
            "stats": {
                "online_workers": online_w,
                "total_workers": len(workers),
                "busy_slots": busy_slots,
                "total_slots": total_slots,
                "total_threads": total_threads,
                "pairs_per_min": round(recent_pairs / 5.0, 2),
                "running_jobs": running_jobs,
                "queued_jobs": queued_jobs,
                "total_pairs_done": total_pairs_done,
            },
            "jobs": jobs,
            "workers": workers,
        }

    def get_job_detail(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            j = self.conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not j:
                raise KeyError(f"job not found: {job_id}")
            cfg = json.loads(j["config_json"])
            sm = json.loads(j["summary_json"])
            cs_rows = self.conn.execute(
                "SELECT state, COUNT(*) AS c FROM tasks WHERE job_id=? GROUP BY state", (job_id,)
            ).fetchall()
            cs = {r["state"]: int(r["c"]) for r in cs_rows}
            out: dict[str, Any] = {
                "job_id": job_id,
                "name": j["name"],
                "kind": j["kind"],
                "status": j["status"],
                "fault_reason": j["fault_reason"],
                "budget_label": format_budget_label(cfg),
                "draw_label": mt.format_draw_adjudication(cfg.get("draw_adjudication")),
                "done_tasks": cs.get("done", 0),
                "leased_tasks": cs.get("leased", 0),
                "total_tasks": sum(cs.values()),
                "created_at": utc_iso(j["created_at"]),
                "started_at": utc_iso(j["started_at"]) if j["started_at"] else None,
                "finished_at": utc_iso(j["finished_at"]) if j["finished_at"] else None,
                "config": cfg,
                "worker_breakdown": self._worker_breakdown_locked(job_id),
            }
            if j["kind"] == "sprt":
                trows = self.conn.execute(
                    "SELECT prefix_pairs, llr, elo, elo_err95 FROM job_trajectory WHERE job_id=? ORDER BY prefix_pairs ASC",
                    (job_id,),
                ).fetchall()
                # Downsample if huge (> 400 points) to keep UI payload tiny
                traj = [[r["prefix_pairs"], r["llr"], r["elo"], r["elo_err95"]] for r in trows]
                if len(traj) > 400:
                    step = max(1, len(traj) // 350)
                    traj = traj[::step] + ([traj[-1]] if traj[-1] != traj[::step][-1] else [])
                out["sprt"] = sm["sprt"]
                out["prefix_pairs"] = sm.get("prefix_pairs", 0)
                out["trajectory"] = traj
            else:
                out["tournament"] = sm
            return out


# ---------------------------------------------------------------------------
# HTTP Coordinator Server
# ---------------------------------------------------------------------------

class ClusterHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], store: ClusterStore, token: str | None):
        self.store = store
        self.token = token or ""
        self.dashboard_html = DASHBOARD_TEMPLATE.read_text(encoding="utf-8")
        super().__init__(addr, ClusterRequestHandler)


class ClusterRequestHandler(BaseHTTPRequestHandler):
    server: ClusterHTTPServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet normal polling logs unless DEBUG_CLUSTER=1
        if os.environ.get("DEBUG_CLUSTER") == "1":
            super().log_message(fmt, *args)

    def _send_json(self, code: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        expected = self.server.token
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            got = auth[7:].strip()
            if hmac.compare_digest(got, expected):
                return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized: valid Bearer token required"})
        return False

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 8 * 1024 * 1024:
            raise ValueError("payload too large")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse.urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                self._send_html(self.server.dashboard_html)
            elif path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "time": utc_iso()})
            elif path == "/api/overview":
                self._send_json(HTTPStatus.OK, self.server.store.get_overview())
            elif path.startswith("/api/jobs/"):
                jid = urlparse.unquote(path[len("/api/jobs/"):]).strip("/")
                self._send_json(HTTPStatus.OK, self.server.store.get_job_detail(jid))
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except KeyError as e:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(e)})
        except Exception as e:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse.urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json()
            if path == "/api/jobs":
                kind = str(payload.get("kind") or "sprt")
                if kind == "sprt":
                    out = self.server.store.create_sprt_job(payload)
                elif kind == "tournament":
                    out = self.server.store.create_tournament_job(payload)
                else:
                    raise ValueError(f"unsupported job kind: {kind!r}")
                self._send_json(HTTPStatus.CREATED, out)
            elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
                jid = urlparse.unquote(path[len("/api/jobs/"):-len("/cancel")]).strip("/")
                self._send_json(HTTPStatus.OK, self.server.store.cancel_job(jid))
            elif path == "/api/workers/heartbeat":
                self._send_json(HTTPStatus.OK, self.server.store.upsert_worker_heartbeat(payload))
            elif path == "/api/tasks/claim":
                out = self.server.store.claim_tasks(
                    worker_id=str(payload["worker_id"]),
                    max_tasks=int(payload.get("max_tasks", 2)),
                    max_threads=int(payload.get("max_threads", 1)),
                )
                self._send_json(HTTPStatus.OK, out)
            elif path == "/api/tasks/submit":
                out = self.server.store.submit_results(
                    worker_id=str(payload["worker_id"]),
                    job_id=str(payload["job_id"]),
                    results=list(payload.get("results") or []),
                )
                self._send_json(HTTPStatus.OK, out)
            elif path == "/api/tasks/release":
                released = self.server.store.release_tasks(
                    worker_id=str(payload["worker_id"]),
                    job_id=payload.get("job_id"),
                    task_indices=payload.get("task_indices"),
                )
                self._send_json(HTTPStatus.OK, {"released": released})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except KeyError as e:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(e)})
        except ValueError as e:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
        except Exception as e:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})


# ---------------------------------------------------------------------------
# HTTP Client Helper
# ---------------------------------------------------------------------------

def http_json(
    server_url: str, path: str, method: str = "GET", payload: dict[str, Any] | None = None,
    token: str | None = None, timeout: float = 30.0
) -> dict[str, Any]:
    url = server_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urlrequest.Request(url, data=data, headers=headers, method=method)
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} failed ({e.code}): {body}") from e


# ---------------------------------------------------------------------------
# Cross-Platform Worker Engine Builder & Runner
# ---------------------------------------------------------------------------

class WorkerEngineManager:
    """Resolves git refs or local binaries into cached executables across Linux/Windows/macOS."""

    def __init__(
        self,
        repo_dir: Path,
        work_dir: Path,
        preset: str,
        local_bins: dict[str, Path],
        build_jobs: int,
        keep_builds: bool = False,
    ):
        self.repo_dir = repo_dir.resolve()
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.bin_cache_dir = self.work_dir / "bins"
        self.bin_cache_dir.mkdir(parents=True, exist_ok=True)
        self.preset = default_worker_preset() if preset == "auto" else preset
        self.local_bins = local_bins
        self.build_jobs = max(1, build_jobs)
        self.keep_builds = keep_builds
        self._build_lock = threading.Lock()
        self._resolved: dict[str, tuple[Path, str]] = {}

    def resolve(self, ref: str, label: str = "") -> tuple[Path, str]:
        with self._build_lock:
            if label and label in self.local_bins:
                p = self.local_bins[label]
                return p, mt.sha256_file(p)
            if ref in self.local_bins:
                p = self.local_bins[ref]
                return p, mt.sha256_file(p)
            direct = Path(ref)
            if direct.is_file():
                p = direct.resolve()
                return p, mt.sha256_file(p)
            if ref in self._resolved and self._resolved[ref][0].is_file():
                return self._resolved[ref]

            # Resolve git ref to full commit hash
            subprocess.run(
                ["git", "-C", str(self.repo_dir), "fetch", "--all", "--prune"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            sha = subprocess.check_output(
                ["git", "-C", str(self.repo_dir), "rev-parse", f"{ref}^{{commit}}"],
                text=True,
            ).strip()
            ext = ".exe" if sys.platform == "win32" else ""
            safe_preset = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.preset)
            cached = self.bin_cache_dir / f"momoku_{sha[:12]}_{safe_preset}{ext}"
            if cached.is_file():
                h = mt.sha256_file(cached)
                self._resolved[ref] = (cached, h)
                return cached, h

            wt = self.work_dir / f"wt_{sha[:12]}_{safe_preset}"
            if wt.exists():
                subprocess.run(
                    ["git", "-C", str(self.repo_dir), "worktree", "remove", "--force", str(wt)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
                shutil.rmtree(wt, ignore_errors=True)
            subprocess.run(
                ["git", "-C", str(self.repo_dir), "worktree", "add", "--detach", str(wt), sha],
                check=True, stdout=subprocess.DEVNULL,
            )
            try:
                subprocess.run(["cmake", "--preset", self.preset], cwd=str(wt), check=True)
                subprocess.run(
                    ["cmake", "--build", "--preset", f"{self.preset}-build", "-j", str(self.build_jobs)],
                    cwd=str(wt), check=True,
                )
                path_file = wt / "build" / "cmake" / self.preset / "engine-path-Release.txt"
                if path_file.is_file():
                    built = Path(path_file.read_text(encoding="utf-8").strip())
                    if not built.is_absolute():
                        built = (wt / built).resolve()
                else:
                    built = mt.find_engine_binary(wt / "build" / "cmake" / self.preset)
                if not built or not built.is_file():
                    raise RuntimeError(f"built engine binary not found in {wt} for preset {self.preset}")
                tmp_dst = cached.with_suffix(cached.suffix + ".tmp")
                shutil.copy2(built, tmp_dst)
                os.replace(tmp_dst, cached)
            finally:
                if not self.keep_builds:
                    subprocess.run(
                        ["git", "-C", str(self.repo_dir), "worktree", "remove", "--force", str(wt)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                    )
                    shutil.rmtree(wt, ignore_errors=True)

            h = mt.sha256_file(cached)
            self._resolved[ref] = (cached, h)
            return cached, h


def summarize_game_telemetry(game: dict[str, Any]) -> tuple[float | None, int | None]:
    search = game.get("search") or []
    depths = [int(s["depth"]) for s in search if s.get("depth")]
    tot_nodes = sum(int(s.get("nodes") or 0) for s in search)
    tot_ms = sum(float(s.get("ms") or 0.0) for s in search)
    avg_d = round(sum(depths) / len(depths), 2) if depths else None
    avg_nps = int(tot_nodes * 1000.0 / tot_ms) if tot_ms > 0 and tot_nodes > 0 else None
    return avg_d, avg_nps


class ClusterWorker:
    def __init__(self, args: argparse.Namespace):
        self.server_url = args.server.rstrip("/")
        self.token = args.token or os.environ.get("MOMOKU_CLUSTER_TOKEN", "")
        self.name = args.name or socket.gethostname()
        self.worker_id = args.worker_id or f"{self.name}-{hashlib.sha256(f'{self.name}-{os.getpid()}'.encode()).hexdigest()[:6]}"
        self.cpu_count = mt.available_cpus()
        self.max_threads = args.max_threads or max(1, self.cpu_count // 2)
        self.slots = args.slots or self.max_threads
        self.lease_ttl_s = float(args.lease_ttl)
        self.poll_s = float(args.poll)
        self.no_tc_scaling = bool(args.no_tc_scaling)
        self.nnue_path: Path | None = Path(args.nnue).resolve() if args.nnue else mt.find_default_nnue()
        self.nnue_sha256 = mt.sha256_file(self.nnue_path) if self.nnue_path else None
        self.local_bins: dict[str, Path] = {}
        for spec in args.local_bin or []:
            if "=" not in spec:
                raise ValueError(f"--local-bin expects KEY=PATH, got {spec!r}")
            k, v = spec.split("=", 1)
            p = Path(v.strip()).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"local binary not found: {p}")
            self.local_bins[k.strip()] = p
        self.engine_mgr = WorkerEngineManager(
            repo_dir=Path(args.repo),
            work_dir=Path(args.work_dir),
            preset=args.preset,
            local_bins=self.local_bins,
            build_jobs=args.build_jobs or self.cpu_count,
            keep_builds=args.keep_builds,
        )
        self.isa = ""
        self.last_nps = 0
        self._nps_cache: dict[tuple[str, str, int], int] = {}
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cancel_jobs: set[str] = set()
        self._current_job_id: str | None = None
        self._busy_slots = 0
        self._active_tasks: set[tuple[str, int]] = set()
        self._max_loops = args.max_loops  # None = run forever (used by tests)

    def _probe_worker_nps(self, bin_path: Path, bin_sha: str, use_nnue: bool, load_concurrency: int) -> int:
        nnue_key = (self.nnue_sha256 or "none") if use_nnue else "classical"
        key = (bin_sha, nnue_key, max(1, load_concurrency))
        if key in self._nps_cache:
            return self._nps_cache[key]
        nnue_arg = self.nnue_path if use_nnue else None
        probe = mt.measure_concurrent_nps(bin_path, nnue_arg, concurrency=max(1, load_concurrency), depth=14)
        median_nps = int(probe["median_nps"])
        self._nps_cache[key] = median_nps
        self.last_nps = median_nps
        if probe.get("nnue_info"):
            m = re.search(r"\(([^ )]+)", str(probe["nnue_info"]))
            if m:
                self.isa = m.group(1)
        return median_nps

    def _send_heartbeat(self) -> None:
        with self._state_lock:
            payload = {
                "worker_id": self.worker_id,
                "name": self.name,
                "platform": platform.system(),
                "arch": platform.machine(),
                "isa": self.isa or self.engine_mgr.preset,
                "cpu_count": self.cpu_count,
                "max_threads": self.max_threads,
                "slots": self.slots,
                "busy_slots": self._busy_slots,
                "current_job_id": self._current_job_id,
                "last_nps": self.last_nps,
                "lease_ttl_s": self.lease_ttl_s,
                "active_tasks": [[j, t] for j, t in sorted(self._active_tasks)],
            }
        try:
            resp = http_json(self.server_url, "/api/workers/heartbeat", "POST", payload, self.token, timeout=15.0)
            for jid in resp.get("cancel_jobs") or []:
                with self._state_lock:
                    self._cancel_jobs.add(str(jid))
        except Exception as e:
            print(f"[worker:{self.name}] heartbeat failed: {e}", file=sys.stderr, flush=True)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(DEFAULT_HEARTBEAT_S):
            self._send_heartbeat()

    def _play_one_task(
        self,
        job: dict[str, Any],
        task: dict[str, Any],
        bin_a: Path,
        sha_a: str,
        bin_b: Path,
        sha_b: str,
        opts_a: dict[str, str | int],
        opts_b: dict[str, str | int],
        tc_ms: tuple[float, float] | None,
        tc_scale: float,
        worker_nps: int,
    ) -> dict[str, Any]:
        jid = job["job_id"]
        tidx = int(task["task_idx"])
        cfg = job["config"]
        t0 = time.monotonic()
        with self._state_lock:
            self._busy_slots += 1
        try:
            opening = {"id": task["opening_id"], "moves": task["opening_moves"]}
            mode = cfg["mode"]
            watchdog = float(cfg.get("watchdog_s", 60.0))
            if tc_ms is not None:
                watchdog = max(watchdog, tc_ms[0] / 1000.0 * 1.5 + 30.0)
            pair = mt.play_opening_pair(
                pair_idx=int(task["pair_idx"]),
                opening=opening,
                base_bin=bin_a,
                cand_bin=bin_b,
                base_opts=opts_a,
                cand_opts=opts_b,
                mode=mode,
                nodes_budget=int(cfg.get("nodes", 10000)),
                movetime_ms=int(cfg.get("movetime", 250)),
                watchdog_s=watchdog,
                tc_ms=tc_ms,
                draw_adj=cfg.get("draw_adjudication"),
            )
            g1, g2 = pair["game_cand_black"], pair["game_cand_white"]
            forfeit = g1.get("forfeit") or g2.get("forfeit")
            d1, n1 = summarize_game_telemetry(g1)
            d2, n2 = summarize_game_telemetry(g2)
            # In SPRT: bin_a=base, bin_b=cand -> pair["cand_wins"] is B's wins.
            # In Tournament: bin_a=p2, bin_b=p1 -> pair["cand_wins"] is p1's wins (consistent!).
            return {
                "task_idx": tidx,
                "pair_idx": int(task["pair_idx"]),
                "matchup_id": int(task["matchup_id"]),
                "opening_id": task["opening_id"],
                "pair_bin": int(pair["pair_bin"]),
                "wins": int(pair["cand_wins"]),
                "draws": int(pair["draws"]),
                "losses": int(pair["cand_losses"]),
                "plies_a": int(g1["plies"]),
                "plies_b": int(g2["plies"]),
                "end_a": g1["end"],
                "end_b": g2["end"],
                "forfeit": forfeit,
                "avg_depth_a": d1,
                "avg_depth_b": d2,
                "avg_nps_a": n1,
                "avg_nps_b": n2,
                "duration_s": round(time.monotonic() - t0, 3),
                "tc_scale": round(tc_scale, 4),
                "worker_nps": worker_nps,
                "base_sha256": sha_a,
                "cand_sha256": sha_b,
            }
        except Exception as e:
            return {
                "task_idx": tidx,
                "pair_idx": int(task["pair_idx"]),
                "matchup_id": int(task["matchup_id"]),
                "fault": str(e),
                "duration_s": round(time.monotonic() - t0, 3),
            }
        finally:
            with self._state_lock:
                self._busy_slots = max(0, self._busy_slots - 1)
                self._active_tasks.discard((jid, tidx))

    def _execute_batch(self, job: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
        jid = job["job_id"]
        cfg = job["config"]
        use_nnue = bool(cfg.get("use_nnue", True))
        if use_nnue:
            if not self.nnue_path or not self.nnue_path.is_file():
                raise RuntimeError("job requires NNUE weights, but worker has no --nnue / MOMOKU_NNUE_WEIGHT")
            if cfg.get("nnue_sha256") and self.nnue_sha256 != cfg["nnue_sha256"]:
                raise RuntimeError(f"NNUE weight sha256 mismatch: worker={self.nnue_sha256} != job={cfg['nnue_sha256']}")

        # Determine required threads and active parallel slots for this job
        if job["kind"] == "sprt":
            job_threads = max(1, int(cfg.get("threads", 1)))
        else:
            job_threads = max(int(p.get("threads", 1)) for p in cfg["participants"])
        active_slots = max(1, min(self.slots, self.max_threads // job_threads))
        # Fishtest/OpenBench SMP calibration: single-thread NPS under full physical-core load
        probe_concurrency = max(1, active_slots * job_threads)

        # Resolve required binaries
        def build_common_opts(threads: int, extra: dict[str, Any]) -> dict[str, str | int]:
            opts: dict[str, str | int] = {"Threads": threads, "Hash": int(cfg.get("hash_mb", 32))}
            if use_nnue and self.nnue_path:
                opts["NNUEFile"] = str(self.nnue_path)
            opts.update(extra or {})
            return opts

        resolved_matchups: dict[int, tuple[Path, str, Path, str, dict[str, str | int], dict[str, str | int]]] = {}
        probe_bin: Path | None = None
        probe_sha = ""
        if job["kind"] == "sprt":
            base_bin, base_sha = self.engine_mgr.resolve(cfg["base_ref"], "base")
            cand_bin, cand_sha = self.engine_mgr.resolve(cfg["cand_ref"], "cand")
            resolved_matchups[0] = (
                base_bin, base_sha, cand_bin, cand_sha,
                build_common_opts(job_threads, cfg.get("base_opts") or {}),
                build_common_opts(job_threads, cfg.get("cand_opts") or {}),
            )
            probe_bin, probe_sha = base_bin, base_sha
        else:
            ps = cfg["participants"]
            p_bins = [self.engine_mgr.resolve(p["ref"], p["label"]) for p in ps]
            probe_bin, probe_sha = p_bins[0]
            for m in cfg["matchups"]:
                mid = int(m["matchup_id"])
                i, j = int(m["p1"]), int(m["p2"])
                # Pass p2 as base and p1 as cand so cand_wins == p1_wins!
                resolved_matchups[mid] = (
                    p_bins[j][0], p_bins[j][1],
                    p_bins[i][0], p_bins[i][1],
                    build_common_opts(int(ps[j].get("threads", 1)), ps[j].get("opts") or {}),
                    build_common_opts(int(ps[i].get("threads", 1)), ps[i].get("opts") or {}),
                )

        # Compute worker-local TC scaling
        tc_ms: tuple[float, float] | None = None
        tc_scale = 1.0
        worker_nps = 0
        if cfg["mode"] == "clock":
            base_ms, inc_ms = mt.parse_tc(cfg["tc"])
            if not self.no_tc_scaling and not cfg.get("no_tc_scaling", False) and probe_bin is not None:
                worker_nps = self._probe_worker_nps(probe_bin, probe_sha, use_nnue, probe_concurrency)
                ref_nps = mt.REFERENCE_NPS["nnue" if use_nnue else "classical"]
                tc_scale = ref_nps / max(1, worker_nps)
            tc_ms = (base_ms * tc_scale, inc_ms * tc_scale)

        with self._state_lock:
            self._current_job_id = jid
            for t in tasks:
                self._active_tasks.add((jid, int(t["task_idx"])))
        self._send_heartbeat()

        pending_submit: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=active_slots) as pool:
            futs: dict[concurrent.futures.Future[dict[str, Any]], int] = {}
            for t in tasks:
                with self._state_lock:
                    if self._stop_event.is_set() or jid in self._cancel_jobs:
                        break
                mid = int(t["matchup_id"])
                ba, sa, bb, sb, oa, ob = resolved_matchups[mid]
                fut = pool.submit(self._play_one_task, job, t, ba, sa, bb, sb, oa, ob, tc_ms, tc_scale, worker_nps)
                futs[fut] = int(t["task_idx"])

            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                pending_submit.append(res)
                # Flush results every pair (or small chunk) so dashboard updates live!
                if len(pending_submit) >= 1:
                    try:
                        resp = http_json(
                            self.server_url, "/api/tasks/submit", "POST",
                            {"worker_id": self.worker_id, "job_id": jid, "results": pending_submit},
                            self.token, timeout=30.0,
                        )
                        pending_submit = []
                        if resp.get("job_status") != "running":
                            with self._state_lock:
                                self._cancel_jobs.add(jid)
                    except Exception as e:
                        print(f"[worker:{self.name}] submit failed (will retry): {e}", file=sys.stderr, flush=True)

        if pending_submit:
            http_json(
                self.server_url, "/api/tasks/submit", "POST",
                {"worker_id": self.worker_id, "job_id": jid, "results": pending_submit},
                self.token, timeout=30.0,
            )

        # Release any unstarted tasks if we stopped early
        with self._state_lock:
            leftover = [tidx for (j, tidx) in list(self._active_tasks) if j == jid]
            for tidx in leftover:
                self._active_tasks.discard((jid, tidx))
            self._current_job_id = None
        if leftover:
            try:
                http_json(
                    self.server_url, "/api/tasks/release", "POST",
                    {"worker_id": self.worker_id, "job_id": jid, "task_indices": leftover},
                    self.token, timeout=10.0,
                )
            except Exception:
                pass

    def run(self) -> None:
        self._send_heartbeat()
        hb = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb.start()
        print(
            f"[worker:{self.name}] online id={self.worker_id} platform={platform.system()}/{platform.machine()} "
            f"preset={self.engine_mgr.preset} max_threads={self.max_threads} slots={self.slots}",
            flush=True,
        )
        loops = 0
        try:
            while not self._stop_event.is_set():
                if self._max_loops is not None and loops >= self._max_loops:
                    break
                loops += 1
                try:
                    claim = http_json(
                        self.server_url,
                        "/api/tasks/claim",
                        "POST",
                        {
                            "worker_id": self.worker_id,
                            "max_tasks": max(1, min(self.slots * 2, 32)),
                            "max_threads": self.max_threads,
                        },
                        self.token,
                        timeout=20.0,
                    )
                except Exception as e:
                    print(f"[worker:{self.name}] claim failed: {e}", file=sys.stderr, flush=True)
                    self._stop_event.wait(self.poll_s)
                    continue

                job = claim.get("job")
                tasks = claim.get("tasks") or []
                if not job or not tasks:
                    self._stop_event.wait(self.poll_s)
                    continue

                print(
                    f"[worker:{self.name}] claimed {len(tasks)} pair(s) for {job['job_id']} ({job['name']})",
                    flush=True,
                )
                try:
                    self._execute_batch(job, tasks)
                except Exception as e:
                    print(f"[worker:{self.name}] batch error on {job['job_id']}: {e}", file=sys.stderr, flush=True)
                    try:
                        http_json(
                            self.server_url, "/api/tasks/release", "POST",
                            {"worker_id": self.worker_id, "job_id": job["job_id"]},
                            self.token, timeout=10.0,
                        )
                    except Exception:
                        pass
                    self._stop_event.wait(self.poll_s)
        finally:
            self._stop_event.set()
            try:
                http_json(
                    self.server_url, "/api/tasks/release", "POST",
                    {"worker_id": self.worker_id}, self.token, timeout=10.0,
                )
            except Exception:
                pass


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------

def cmd_server(args: argparse.Namespace) -> int:
    store = ClusterStore(Path(args.db))
    token = args.token or os.environ.get("MOMOKU_CLUSTER_TOKEN", "")
    srv = ClusterHTTPServer((args.host, args.port), store, token)
    print(
        f"[cluster] Coordinator listening on http://{args.host}:{args.port} "
        f"(db={args.db}, auth={'enabled' if token else 'DISABLED'})",
        flush=True,
    )

    def _shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _shutdown)
        except Exception:
            pass
    try:
        srv.serve_forever()
    finally:
        store.close()
    return 0


def cmd_submit_sprt(args: argparse.Namespace) -> int:
    token = args.token or os.environ.get("MOMOKU_CLUSTER_TOKEN", "")
    draw_adj = None if args.no_draw_adjudication else {
        "min_ply": args.draw_min_ply,
        "consec_plies": args.draw_consec_plies,
        "max_cp": args.draw_max_cp,
        "max_ply": args.draw_max_ply,
    }
    payload = {
        "kind": "sprt",
        "name": args.name,
        "preset": args.preset,
        "base_ref": args.base_ref,
        "cand_ref": args.cand_ref,
        "base_opts": parse_kv_pairs(args.base_opt),
        "cand_opts": parse_kv_pairs(args.cand_opt),
        "mode": args.mode,
        "tc": args.tc,
        "nodes": args.nodes,
        "movetime": args.movetime,
        "no_tc_scaling": args.no_tc_scaling,
        "threads": args.threads,
        "hash_mb": args.hash_mb,
        "no_nnue": args.no_nnue,
        "nnue_sha256": args.nnue_sha256,
        "elo0": args.elo0,
        "elo1": args.elo1,
        "alpha": args.alpha,
        "beta": args.beta,
        "min_pairs": args.min_pairs,
        "max_pairs": args.max_pairs,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "priority": args.priority,
        "openings": args.openings,
        "lease_ttl_s": args.lease_ttl,
        "no_draw_adjudication": args.no_draw_adjudication,
        "draw_adjudication": draw_adj,
    }
    resp = http_json(args.server, "/api/jobs", "POST", payload, token)
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    return 0


def cmd_submit_tournament(args: argparse.Namespace) -> int:
    token = args.token or os.environ.get("MOMOKU_CLUSTER_TOKEN", "")
    participants = [parse_participant_spec(s) for s in args.participant]
    draw_adj = None if args.no_draw_adjudication else {
        "min_ply": args.draw_min_ply,
        "consec_plies": args.draw_consec_plies,
        "max_cp": args.draw_max_cp,
        "max_ply": args.draw_max_ply,
    }
    payload = {
        "kind": "tournament",
        "name": args.name,
        "format": args.format,
        "participants": participants,
        "pairs_per_matchup": args.pairs_per_matchup,
        "mode": args.mode,
        "tc": args.tc,
        "nodes": args.nodes,
        "movetime": args.movetime,
        "no_tc_scaling": args.no_tc_scaling,
        "hash_mb": args.hash_mb,
        "no_nnue": args.no_nnue,
        "nnue_sha256": args.nnue_sha256,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "priority": args.priority,
        "openings": args.openings,
        "lease_ttl_s": args.lease_ttl,
        "no_draw_adjudication": args.no_draw_adjudication,
        "draw_adjudication": draw_adj,
    }
    resp = http_json(args.server, "/api/jobs", "POST", payload, token)
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    worker = ClusterWorker(args)

    def _stop(_signum: int, _frame: Any) -> None:
        worker._stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except Exception:
            pass
    worker.run()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    if args.job_id:
        data = http_json(args.server, f"/api/jobs/{urlparse.quote(args.job_id)}")
    else:
        data = http_json(args.server, "/api/overview")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    token = args.token or os.environ.get("MOMOKU_CLUSTER_TOKEN", "")
    data = http_json(args.server, f"/api/jobs/{urlparse.quote(args.job_id)}/cancel", "POST", {}, token)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def add_common_match_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--server", required=True, help="Coordinator URL, e.g. http://129.211.211.114:8765")
    p.add_argument("--token", default=None, help="Bearer token (or MOMOKU_CLUSTER_TOKEN)")
    p.add_argument("--name", default=None, help="Human-readable job name")
    p.add_argument("--mode", choices=("clock", "movetime", "nodes"), default="clock")
    p.add_argument("--tc", default=None, help="Nominal clock BASE+INC in seconds, e.g. 10+0.1 or 60+0.6")
    p.add_argument("--nodes", type=int, default=10000)
    p.add_argument("--movetime", type=int, default=250)
    p.add_argument("--no-tc-scaling", action="store_true")
    p.add_argument("--hash-mb", type=int, default=32)
    p.add_argument("--no-nnue", action="store_true")
    p.add_argument("--nnue-sha256", default=None, help="Optional required NNUE weight SHA-256")
    p.add_argument("--openings", default=None, help="'stc', 'ltc', or path on coordinator")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--lease-ttl", type=float, default=DEFAULT_LEASE_TTL_S)
    p.add_argument("--no-draw-adjudication", action="store_true")
    p.add_argument("--draw-min-ply", type=int, default=mt.DEFAULT_DRAW_ADJUDICATION["min_ply"])
    p.add_argument("--draw-consec-plies", type=int, default=mt.DEFAULT_DRAW_ADJUDICATION["consec_plies"])
    p.add_argument("--draw-max-cp", type=int, default=mt.DEFAULT_DRAW_ADJUDICATION["max_cp"])
    p.add_argument("--draw-max-ply", type=int, default=mt.DEFAULT_DRAW_ADJUDICATION["max_ply"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Momoku cross-platform distributed evaluation & tournament cluster")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("server", help="Run Coordinator HTTP API + live web dashboard")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--db", default=str(REPO_ROOT / "build" / "cluster" / "cluster.db"))
    p_srv.add_argument("--token", default=None, help="Bearer token for write/worker endpoints")
    p_srv.set_defaults(func=cmd_server)

    p_sprt = sub.add_parser("submit-sprt", help="Submit a distributed Pentanomial SPRT job")
    add_common_match_args(p_sprt)
    p_sprt.add_argument("--preset", choices=tuple(mt.PRESETS.keys()), default="stc")
    p_sprt.add_argument("--base-ref", required=True, help="Git ref/commit/label for base engine")
    p_sprt.add_argument("--cand-ref", required=True, help="Git ref/commit/label for candidate engine")
    p_sprt.add_argument("--base-opt", action="append", default=[], help="Extra base UCI option KEY=VALUE")
    p_sprt.add_argument("--cand-opt", action="append", default=[], help="Extra cand UCI option KEY=VALUE")
    p_sprt.add_argument("--threads", type=int, default=1, help="Threads per engine (supports >1 for SMP testing)")
    p_sprt.add_argument("--elo0", type=float, default=None)
    p_sprt.add_argument("--elo1", type=float, default=None)
    p_sprt.add_argument("--alpha", type=float, default=0.05)
    p_sprt.add_argument("--beta", type=float, default=0.05)
    p_sprt.add_argument("--min-pairs", type=int, default=20)
    p_sprt.add_argument("--max-pairs", type=int, default=None)
    p_sprt.set_defaults(func=cmd_submit_sprt)

    p_tour = sub.add_parser("submit-tournament", help="Submit a distributed multi-version tournament")
    add_common_match_args(p_tour)
    p_tour.add_argument("--format", choices=("round-robin", "gauntlet"), default="round-robin")
    p_tour.add_argument(
        "--participant",
        action="append",
        required=True,
        help="Participant spec 'label|git_ref[|Threads=4,Key=Val]' (repeatable, >= 2)",
    )
    p_tour.add_argument("--pairs-per-matchup", type=int, default=50)
    p_tour.set_defaults(func=cmd_submit_tournament)

    p_w = sub.add_parser("worker", help="Run a cross-platform compute worker node")
    p_w.add_argument("--server", required=True)
    p_w.add_argument("--token", default=None)
    p_w.add_argument("--name", default=None, help="Display name of this node")
    p_w.add_argument("--worker-id", default=None)
    p_w.add_argument("--repo", default=str(REPO_ROOT), help="Local Momoku git repository")
    p_w.add_argument("--work-dir", default=str(REPO_ROOT / "build" / "cluster-worker"))
    p_w.add_argument("--preset", default="auto", help="CMake preset (default: auto -> native on Win, linux-native on Linux)")
    p_w.add_argument("--nnue", default=None, help="Path to local Mix9SVQ weight (or MOMOKU_NNUE_WEIGHT)")
    p_w.add_argument("--local-bin", action="append", default=[], help="Override 'label_or_ref=/path/to/engine'")
    p_w.add_argument("--max-threads", type=int, default=None, help="Usable CPU threads budget (default: nproc//2)")
    p_w.add_argument("--slots", type=int, default=None, help="Max concurrent 1T pairs (default: max-threads)")
    p_w.add_argument("--build-jobs", type=int, default=None)
    p_w.add_argument("--lease-ttl", type=float, default=DEFAULT_LEASE_TTL_S)
    p_w.add_argument("--poll", type=float, default=3.0)
    p_w.add_argument("--no-tc-scaling", action="store_true")
    p_w.add_argument("--keep-builds", action="store_true")
    p_w.add_argument("--max-loops", type=int, default=None, help=argparse.SUPPRESS)
    p_w.set_defaults(func=cmd_worker)

    p_st = sub.add_parser("status", help="Inspect cluster overview or a single job")
    p_st.add_argument("--server", required=True)
    p_st.add_argument("--job-id", default=None)
    p_st.set_defaults(func=cmd_status)

    p_can = sub.add_parser("cancel", help="Cancel a queued or running job")
    p_can.add_argument("--server", required=True)
    p_can.add_argument("--token", default=None)
    p_can.add_argument("--job-id", required=True)
    p_can.set_defaults(func=cmd_cancel)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
