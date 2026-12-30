#!/usr/bin/env python3
"""Build verified UHO (Unbalanced Human-like Openings) books for Momoku.

Supports both Rapfi (Gomocup/Yixin YXNBEST + opengen) and native Momoku UCI
(MultiPV rollouts + Mix9SVQ NNUE dual-depth verification), plus deterministic
multi-VM sharding (`--shard i/N --shard-only`) and fail-closed offline cache
merging (`--merge-caches`).

Unlike balanced books (|eval| <= 60 cp, ~70-80% LTC draw rate in Freestyle), UHO
openings target a calibrated non-zero advantage band (min_cp <= |eval| <= max_cp,
exact 50/50 Black-advantaged / White-advantaged zero-mean split, verified at two
search depths with consistent sign and bounded drift). Paired color-swapped SPRT
eliminates first-move / bias fairness error while sharply reducing DD draw waste
and matching realistic midgame positions.

Existing frozen balanced books in bench/openings/ are NEVER modified; UHO books
are written to dedicated files (stc_uho_<rule>.json / ltc_uho_<rule>.json) and
strictly D4-deduplicated against all existing public opening books.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_books as bb  # noqa: E402

NBEST_RE = re.compile(r"^MESSAGE\s+\((\d+)\)\s+([+-]?\d+)\s*\|\s*\d+-\d+\s*\|\s*([A-Oa-o])(\d{1,2})\b")
UCI_BESTMOVE_RE = re.compile(r"^bestmove\s+(\S+)")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Default calibrated UHO windows (Mix9SVQ centipawn scale, 200*ln(p/(1-p))).
DEFAULT_UHO_BANDS: dict[str, tuple[int, int]] = {
    "freestyle": (60, 140),
    "standard": (60, 140),
    "renju": (50, 125),
}


def uho_eval_passes(
    ev: list[int | None] | None,
    min_cp: int,
    max_cp: int,
    drift: int,
) -> bool:
    """True when dual-depth evals agree on sign, lie inside [min_cp, max_cp], and stay stable."""
    if not (
        bool(ev)
        and len(ev) == 2
        and ev[0] is not None
        and ev[1] is not None
        and type(ev[0]) is int
        and type(ev[1]) is int
    ):
        return False
    e1, e2 = ev[0], ev[1]
    if max(abs(e1), abs(e2)) >= bb.MATE_THRESHOLD:
        return False
    if (e1 > 0) != (e2 > 0) or e1 == 0 or e2 == 0:
        return False
    return (
        min_cp <= abs(e1) <= max_cp
        and min_cp <= abs(e2) <= max_cp
        and abs(e1 - e2) <= drift
    )


def parse_uci_info_line(line: str) -> tuple[int, int, int, str, tuple[int, int] | None] | None:
    """Parse a Momoku UCI search `info` line into `(depth, multipv, cp, bound, first_move)`."""
    if not line.startswith("info "):
        return None
    toks = line.split()
    if len(toks) < 2 or toks[1] in ("string", "nodes", "eval", "policy"):
        return None
    depth = 0
    multipv = 1
    cp: int | None = None
    bound = ""
    first_move: tuple[int, int] | None = None
    i = 1
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok == "depth" and i + 1 < n:
            try:
                depth = int(toks[i + 1])
            except ValueError:
                return None
            i += 2
        elif tok == "multipv" and i + 1 < n:
            try:
                multipv = int(toks[i + 1])
            except ValueError:
                return None
            i += 2
        elif tok == "score" and i + 2 < n and toks[i + 1] == "cp":
            try:
                cp = int(toks[i + 2])
            except ValueError:
                return None
            i += 3
            if i < n and toks[i] in ("lowerbound", "upperbound"):
                bound = toks[i]
                i += 1
        elif tok == "pv" and i + 1 < n:
            m = bb.MOVE_RE.match(toks[i + 1])
            if m:
                first_move = (int(m.group(1)), int(m.group(2)))
            break
        else:
            i += 1
    if cp is None:
        return None
    return (depth, multipv, cp, bound, first_move)


def parse_shard_spec(spec: str | None) -> tuple[int, int] | None:
    """Parse `IDX/TOTAL` shard spec (0-based IDX < TOTAL)."""
    if spec is None or not str(spec).strip():
        return None
    parts = str(spec).strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid --shard spec {spec!r}; expected IDX/TOTAL (e.g. 0/3)")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"invalid --shard spec {spec!r}; require 0 <= IDX < TOTAL and TOTAL >= 1")
    return idx, total


def momoku_verifier_identity(
    exe: Path,
    rule: str,
    hash_mb: int,
    nnue: Path | None = None,
    nnue_black: Path | None = None,
    nnue_white: Path | None = None,
) -> dict[str, Any]:
    """Cryptographically fingerprint Momoku binary, UCI config, and Mix9SVQ NNUE weight(s)."""
    eff_rule = bb.normalize_rule(rule)
    exe_p = Path(exe).resolve()
    if not exe_p.is_file():
        raise FileNotFoundError(f"Momoku binary not found: {exe_p}")
    if hash_mb < 16:
        raise ValueError(f"hash_mb must be >= 16, got {hash_mb}")

    has_pair = nnue_black is not None or nnue_white is not None
    if has_pair and nnue is not None:
        raise ValueError("cannot combine --nnue with --nnue-black / --nnue-white")
    if (nnue_black is None) != (nnue_white is None):
        raise ValueError("both --nnue-black and --nnue-white must be provided together")

    weights: list[Path] = []
    if has_pair:
        assert nnue_black is not None and nnue_white is not None
        for wp in (nnue_black, nnue_white):
            rp = Path(wp).resolve()
            if not rp.is_file():
                raise FileNotFoundError(f"NNUE weight not found: {rp}")
            weights.append(rp)
    elif nnue is not None:
        rp = Path(nnue).resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"NNUE weight not found: {rp}")
        weights.append(rp)
    else:
        raise ValueError("--engine-type momoku requires --nnue (or --nnue-black and --nnue-white)")

    cfg_payload = {
        "board_size": bb.N,
        "hash_mb": int(hash_mb),
        "nnue_enabled": True,
        "rule": eff_rule,
        "threads": 1,
    }
    cfg_bytes = json.dumps(cfg_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "engine_type": "momoku",
        "executable_sha256": bb.file_sha256(exe_p),
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "model_sha256": [bb.file_sha256(w) for w in weights],
        "hash_mb": int(hash_mb),
    }


class MomokuEngine:
    """Single-threaded Momoku UCI worker supporting MultiPV rollouts and isolated node searches."""

    def __init__(
        self,
        exe: Path,
        rule: str = "freestyle",
        hash_mb: int = 64,
        nnue: Path | None = None,
        nnue_black: Path | None = None,
        nnue_white: Path | None = None,
        timeout: float = 900.0,
    ):
        self.rule = bb.normalize_rule(rule)
        self.timeout = float(timeout)
        self.p = subprocess.Popen(
            [str(Path(exe).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

        self._multipv = 1
        try:
            self.send("uci")
            self._until(lambda ln: ln == "uciok", allow_info_string=True)
            self.send(f"setoption name BoardSize value {bb.N}")
            self.send(f"setoption name Rule value {self.rule}")
            self.send("setoption name Threads value 1")
            self.send(f"setoption name Hash value {int(hash_mb)}")
            self.send("setoption name MultiPV value 1")
            if nnue_black is not None and nnue_white is not None:
                self.send(f"setoption name NNUEBlackFile value {Path(nnue_black).resolve()}")
                self.send(f"setoption name NNUEWhiteFile value {Path(nnue_white).resolve()}")
            elif nnue is not None:
                self.send(f"setoption name NNUEFile value {Path(nnue).resolve()}")
            else:
                raise ValueError("MomokuEngine requires NNUE weight(s)")
            self.send("isready")
            self._until(lambda ln: ln == "readyok")

            # Confirm Mix9SVQ NNUE actually activated for this rule (no silent classical fallback).
            self.send("position startpos moves 7,7")
            self.send("eval")
            eval_out = self._until(lambda ln: ln.startswith("info eval "))
            if " nnue 1" not in eval_out[-1]:
                raise RuntimeError(f"Momoku NNUE did not activate for rule={self.rule}: {eval_out[-1]}")
        except Exception:
            self.close()
            raise

    def _read_stdout(self) -> None:
        assert self.p.stdout is not None
        for line in self.p.stdout:
            self._lines.put(line.strip())
        self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self.p.stderr is not None
        for line in self.p.stderr:
            self._stderr_lines.append(line.rstrip())

    def send(self, cmd: str) -> None:
        assert self.p.stdin is not None
        rc = self.p.poll()
        if rc is not None:
            raise RuntimeError(f"Momoku exited unexpectedly ({rc}): {self._stderr_lines[-5:]}")
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def _until(self, pred, allow_info_string: bool = False) -> list[str]:
        out: list[str] = []
        deadline = time.monotonic() + self.timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Momoku timed out after {self.timeout}s")
            try:
                ln = self._lines.get(timeout=rem)
            except queue.Empty as exc:
                raise TimeoutError(f"Momoku timed out after {self.timeout}s") from exc
            if ln is None:
                rc = self.p.poll()
                raise RuntimeError(f"Momoku terminated ({rc}): {self._stderr_lines[-5:]}")
            if ln.startswith("info string ") and not allow_info_string:
                if not ln.startswith("info string nnue_isa "):
                    raise RuntimeError(f"Momoku protocol error: {ln}")
            out.append(ln)
            if pred(ln):
                return out

    def _set_multipv(self, k: int) -> None:
        k_int = max(1, int(k))
        if self._multipv != k_int:
            self.send(f"setoption name MultiPV value {k_int}")
            self.send("isready")
            self._until(lambda ln: ln == "readyok")
            self._multipv = k_int

    def _send_position(self, moves: bb.Moves) -> None:
        if moves:
            mstr = " ".join(f"{x},{y}" for x, y in moves)
            self.send(f"position startpos moves {mstr}")
        else:
            self.send("position startpos")

    def search(self, moves: bb.Moves, nodes: int) -> tuple[int, tuple[int, int]]:
        """Run isolated 1-thread node search and return `(black_pov_cp, best_move)`."""
        self._set_multipv(1)
        self.send("ucinewgame")
        self._send_position(moves)
        self.send(f"go nodes {int(nodes)}")
        out = self._until(lambda ln: ln.startswith("bestmove "))

        exact_evals: list[int] = []
        any_evals: list[int] = []
        for ln in out:
            parsed = parse_uci_info_line(ln)
            if parsed is None:
                continue
            _depth, rank, cp, bound, _mv = parsed
            if rank != 1:
                continue
            any_evals.append(cp)
            if not bound:
                exact_evals.append(cp)

        m_bm = UCI_BESTMOVE_RE.match(out[-1])
        best = (-1, -1)
        if m_bm:
            m_xy = bb.MOVE_RE.match(m_bm.group(1))
            if m_xy:
                best = (int(m_xy.group(1)), int(m_xy.group(2)))

        if exact_evals:
            value = exact_evals[-1]
        elif any_evals:
            value = any_evals[-1]
        else:
            # Immediate forced tactical reply without iterative info output -> decisive.
            value = 30000
        return (value if len(moves) % 2 == 0 else -value), best

    def nbest(self, moves: bb.Moves, k: int, nodes: int) -> list[tuple[tuple[int, int], int]]:
        """Query Momoku MultiPV and return `[((x, y), black_pov_cp), ...]` sorted by mover rank."""
        self._set_multipv(k)
        self.send("ucinewgame")
        self._send_position(moves)
        self.send(f"go nodes {int(nodes)}")
        out = self._until(lambda ln: ln.startswith("bestmove "))

        side = len(moves) % 2  # 0 = black to move
        exact_by_rank: dict[int, tuple[tuple[int, int], int]] = {}
        any_by_rank: dict[int, tuple[tuple[int, int], int]] = {}
        for ln in out:
            parsed = parse_uci_info_line(ln)
            if parsed is None:
                continue
            _depth, rank, cp, bound, mv = parsed
            if mv is None:
                continue
            black_cp = cp if side == 0 else -cp
            any_by_rank[rank] = (mv, black_cp)
            if not bound:
                exact_by_rank[rank] = (mv, black_cp)

        ranks = sorted(set(exact_by_rank.keys()) | set(any_by_rank.keys()))
        ordered: list[tuple[tuple[int, int], int]] = []
        seen_moves: set[tuple[int, int]] = set()
        for rank in ranks:
            mv, bcp = exact_by_rank.get(rank) or any_by_rank[rank]
            if mv in seen_moves:
                continue
            seen_moves.add(mv)
            ordered.append((mv, bcp))
            if len(ordered) >= k:
                break
        return ordered

    def close(self) -> None:
        try:
            if self.p.poll() is None:
                self.send("quit")
                self.p.wait(timeout=5)
        except Exception:
            pass
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()


class MomokuPool:
    """Thread-safe pool of single-threaded MomokuEngine instances."""

    def __init__(
        self,
        exe: Path,
        size: int,
        rule: str = "freestyle",
        hash_mb: int = 64,
        nnue: Path | None = None,
        nnue_black: Path | None = None,
        nnue_white: Path | None = None,
    ):
        self.engines: queue.Queue[MomokuEngine] = queue.Queue()
        self.size = max(1, int(size))
        created: list[MomokuEngine] = []
        try:
            for _ in range(self.size):
                eng = MomokuEngine(
                    exe,
                    rule=rule,
                    hash_mb=hash_mb,
                    nnue=nnue,
                    nnue_black=nnue_black,
                    nnue_white=nnue_white,
                )
                created.append(eng)
                self.engines.put(eng)
        except Exception:
            for eng in created:
                eng.close()
            raise

    def run(self, fn, items: list, label: str) -> list:
        results: list = [None] * len(items)
        done = 0
        t0 = time.monotonic()

        def work(i_item):
            i, item = i_item
            eng = self.engines.get()
            try:
                return i, fn(eng, item)
            finally:
                self.engines.put(eng)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.size) as ex:
            for i, res in ex.map(work, enumerate(items)):
                results[i] = res
                done += 1
                if done % max(1, len(items) // 20) == 0 or done == len(items):
                    print(f"  [{label}] {done}/{len(items)} ({time.monotonic() - t0:.0f}s)", flush=True)
        return results

    def close(self) -> None:
        while not self.engines.empty():
            self.engines.get().close()


def rapfi_nbest(
    eng: bb.Rapfi,
    moves: bb.Moves,
    k: int,
    nodes: int,
) -> list[tuple[tuple[int, int], int]]:
    """Query Rapfi YXNBEST and return [((x, y), black_pov_cp), ...] sorted by mover strength."""
    eng._prepare(nodes, [])
    eng._board("YXBOARD", moves)
    eng.send(f"YXNBEST {k}")
    out = eng._until(lambda ln: bb.MOVE_RE.match(ln) is not None)
    by_move: dict[tuple[int, int], tuple[int, int]] = {}
    side = len(moves) % 2  # 0 = black to move
    for ln in out:
        m = NBEST_RE.match(ln)
        if not m:
            continue
        rank = int(m.group(1))
        cp = int(m.group(2))
        x = ord(m.group(3).upper()) - ord("A")
        y = int(m.group(4)) - 1
        black_cp = cp if side == 0 else -cp
        by_move[(x, y)] = (rank, black_cp)
    ordered = sorted(by_move.items(), key=lambda kv: kv[1][0])
    return [(mv, cp) for mv, (_rank, cp) in ordered]


def query_nbest(
    eng: Any,
    moves: bb.Moves,
    k: int,
    nodes: int,
) -> list[tuple[tuple[int, int], int]]:
    """Engine-agnostic top-K query (Momoku UCI MultiPV or Rapfi YXNBEST)."""
    if hasattr(eng, "nbest"):
        return eng.nbest(moves, k=k, nodes=nodes)
    return rapfi_nbest(eng, moves, k=k, nodes=nodes)


def build_natural_roots(rule: str) -> list[tuple[str, bb.Moves]]:
    """Collect realistic opening roots (26 standard + translations + Gomocup + Swap1/Rapfi29)."""
    roots: list[tuple[str, bb.Moves]] = []
    seen: set[tuple] = set()

    def add_root(tag: str, mv: bb.Moves) -> None:
        if not (2 <= len(mv) <= 6) or not bb.valid(mv, rule=rule):
            return
        k = bb.canonical(mv)
        if k not in seen:
            seen.add(k)
            roots.append((tag, list(mv)))

    std26 = bb.standard_26_openings()
    for idx, op in enumerate(std26, 1):
        add_root(f"std26-{idx}", op)
        for dx, dy in (
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (-1, 1), (2, 0), (0, 2), (2, -1), (-2, 1),
        ):
            shifted = [(x + dx, y + dy) for x, y in op]
            add_root(f"std26-{idx}-s{dx:+d},{dy:+d}", shifted)

    for c in bb.gomocup_candidates(6, rule=rule):
        add_root(f"gomo-{c['source']}", c["moves"])
    for c in bb.json_candidates("rapfi-balanced-29-v1.json", "rapfi29", rule=rule):
        add_root(f"r29-{c['source']}", c["moves"])
    for c in bb.json_candidates("classic-balanced.json", "swap1", rule=rule):
        add_root(f"sw1-{c['source']}", c["moves"])

    return roots


def generate_natural_uho_candidates(
    pool: Any,
    rule: str,
    roots: list[tuple[str, bb.Moves]],
    rollouts: int,
    min_cp: int,
    max_cp: int,
    drift: int,
    seed: int,
    rollout_nodes: int = 30_000,
    branch_nodes: int = 100_000,
    branch_k: int = 8,
    rollout_top_k: int = 4,
    rollout_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Generate realistic UHO openings via temperature-sampled top-K rollouts."""
    indices = list(range(rollouts)) if rollout_indices is None else list(rollout_indices)
    if not indices or not roots:
        return []
    top_k = max(1, int(rollout_top_k))
    rollout_query_k = max(5, top_k + 1)

    pre_lo = max(15, min_cp - 25)

    def run_rollout(eng: Any, r_idx: int) -> list[dict[str, Any]]:
        rule_salt = sum((i + 1) * ord(ch) for i, ch in enumerate(rule))
        lrng = random.Random(seed * 1000003 + r_idx * 9176 + rule_salt)
        tag, base_mv = roots[lrng.randrange(len(roots))]
        moves = list(base_mv)
        # Stratified target length: 5-6 (35%), 7-8 (45%), 9-10 (20%) — balanced odd/even plies.
        u = lrng.random()
        if u < 0.35:
            target_plies = lrng.choice((5, 6))
        elif u < 0.80:
            target_plies = lrng.choice((7, 8))
        else:
            target_plies = lrng.choice((9, 10))
        target_plies = max(target_plies, len(moves) + 1)

        while len(moves) < target_plies - 1:
            cands = query_nbest(eng, moves, k=rollout_query_k, nodes=rollout_nodes)
            legal = [
                (mv, ev)
                for mv, ev in cands
                if bb.valid(moves + [mv], rule=rule) and abs(ev) < max_cp + 120
            ]
            if not legal:
                return []
            # Soft rank weights favoring natural strong moves with realistic inaccuracies
            top = legal[:top_k]
            if top_k == 4:
                weights = [0.40, 0.30, 0.20, 0.10][: len(top)]
            else:
                weights = [float(top_k - idx) for idx in range(len(top))]
            mv, _ = lrng.choices(top, weights=weights, k=1)[0]
            moves.append(mv)

        # Final branching ply: inspect top-K moves and keep moves near the UHO window.
        cands = query_nbest(eng, moves, k=branch_k, nodes=branch_nodes)
        found: list[dict[str, Any]] = []
        for rank_i, (mv, ev_pre) in enumerate(cands, 1):
            if not (pre_lo <= abs(ev_pre) <= max_cp + 30):
                continue
            seq = moves + [mv]
            if not bb.valid(seq, rule=rule):
                continue
            found.append(
                {
                    "moves": seq,
                    "category": "uho_natural",
                    "source": f"uho-nat-{rule}-{tag}#r{r_idx}-k{rank_i}",
                    "pre_eval": ev_pre,
                }
            )
        return found

    lists = pool.run(run_rollout, indices, f"uho-natural-{rule}")
    out: list[dict[str, Any]] = []
    for lst in lists:
        out.extend(lst)
    return out


def screen_uho(
    pool: Any,
    cands: list[dict[str, Any]],
    screen_nodes: int,
) -> list[int]:
    """Fast Stage-0 single-move screen to discard wildly out-of-band candidates cheaply."""
    def probe(eng: Any, cand: dict[str, Any]) -> int:
        e0, _ = eng.search(cand["moves"], screen_nodes)
        return e0

    return pool.run(probe, cands, f"screen-{screen_nodes // 1000}k")


def verify_uho(
    pool: Any,
    cands: list[dict[str, Any]],
    n1: int,
    n2: int,
    min_cp: int,
    max_cp: int,
    drift: int,
) -> list[dict[str, Any]]:
    """Two-stage verification filtering out positions outside [min_cp, max_cp] before n2."""

    def check(eng: Any, cand: dict[str, Any]) -> dict[str, Any]:
        e1, _ = eng.search(cand["moves"], n1)
        if not (min_cp <= abs(e1) <= max_cp) or abs(e1) >= bb.MATE_THRESHOLD:
            return {**cand, "eval": [e1, None], "ok": False}
        e2, _ = eng.search(cand["moves"], n2)
        ev = [e1, e2]
        return {**cand, "eval": ev, "ok": uho_eval_passes(ev, min_cp, max_cp, drift)}

    return pool.run(check, cands, "verify-uho")


def _assert_verifier_unchanged(
    rapfi: Path,
    rapfi_dir: Path,
    expected_verifier: dict[str, Any] | None,
) -> None:
    """Fail closed before publishing caches if Rapfi binary/config/weights changed mid-run."""
    if expected_verifier is not None and bb.verifier_identity(rapfi, rapfi_dir) != expected_verifier:
        raise RuntimeError("Rapfi executable, configuration or model files changed during verification")


def _assert_momoku_verifier_unchanged(
    exe: Path,
    rule: str,
    hash_mb: int,
    nnue: Path | None,
    nnue_black: Path | None,
    nnue_white: Path | None,
    expected_verifier: dict[str, Any] | None,
) -> None:
    """Fail closed before publishing caches if Momoku binary or NNUE weight(s) changed mid-run."""
    if expected_verifier is not None:
        current = momoku_verifier_identity(exe, rule, hash_mb, nnue=nnue, nnue_black=nnue_black, nnue_white=nnue_white)
        if current != expected_verifier:
            raise RuntimeError("Momoku executable or NNUE weight(s) changed during verification")


def _validate_verifier_digests(verifier: Any, label: str) -> None:
    """Verify cryptographic SHA-256 structure of a verifier fingerprint."""
    if not isinstance(verifier, dict):
        raise ValueError(f"{label}: missing verifier metadata")
    for field in ("executable_sha256", "config_sha256"):
        if not SHA256_RE.match(str(verifier.get(field, ""))):
            raise ValueError(f"{label}: invalid {field}: {verifier.get(field)!r}")
    models = verifier.get("model_sha256")
    if not isinstance(models, list) or not models:
        raise ValueError(f"{label}: missing model_sha256 list")
    for mhash in models:
        if not SHA256_RE.match(str(mhash)):
            raise ValueError(f"{label}: invalid model_sha256 entry: {mhash!r}")


def _is_complete_eval(ev: Any) -> bool:
    """True when `ev` is a complete dual-budget integer evaluation `[e1, e2]`."""
    return (
        isinstance(ev, list)
        and len(ev) == 2
        and type(ev[0]) is int
        and type(ev[1]) is int
    )


def load_and_merge_verified_caches(
    cache_paths: list[Path],
    expected_rule: str,
    expected_nodes: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and merge verified shard caches, failing closed on any verifier/rule/nodes mismatch."""
    if not cache_paths:
        raise ValueError("at least one cache path is required for --merge-caches")
    eff_rule = bb.normalize_rule(expected_rule)
    ref_meta: dict[str, Any] | None = None
    merged_by_key: dict[tuple, dict[str, Any]] = {}
    total_loaded = 0

    for p in cache_paths:
        raw = json.loads(Path(p).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("verification"), dict) or not isinstance(raw.get("results"), list):
            raise ValueError(f"{p}: malformed verified cache structure")
        meta = raw["verification"]
        meta_rule = bb.normalize_rule(str(meta.get("rule") or "freestyle"))
        if meta_rule != eff_rule:
            raise ValueError(f"{p}: cache rule {meta_rule!r} != expected {eff_rule!r}")
        if meta.get("nodes") != expected_nodes:
            raise ValueError(f"{p}: cache nodes {meta.get('nodes')!r} != expected {expected_nodes!r}")
        _validate_verifier_digests(meta.get("verifier"), str(p))
        if ref_meta is None:
            ref_meta = dict(meta)
        elif meta != ref_meta:
            raise ValueError(f"{p}: verifier metadata mismatch across shards ({meta!r} != {ref_meta!r})")

        for item in raw["results"]:
            mv = [tuple(m) for m in item["moves"]]
            if not bb.valid(mv, rule=eff_rule):
                continue
            ev = item.get("eval")
            if not (isinstance(ev, list) and len(ev) == 2):
                continue
            key = bb.canonical(mv)
            total_loaded += 1
            ev_pair = [ev[0], ev[1]]
            existing = merged_by_key.get(key)
            if existing is None or (not _is_complete_eval(existing["eval"]) and _is_complete_eval(ev_pair)):
                merged_by_key[key] = {
                    "moves": mv,
                    "category": item.get("category", "uho_natural"),
                    "source": item.get("source", "merged-shard"),
                    "eval": ev_pair,
                }

    assert ref_meta is not None
    print(
        f"[merge] loaded {total_loaded} rows across {len(cache_paths)} shard(s) -> {len(merged_by_key)} unique D4 keys",
        flush=True,
    )
    return ref_meta, list(merged_by_key.values())


def _apportion_counts(total: int, weights: dict[Any, int], caps: dict[Any, int] | None = None) -> dict[Any, int]:
    """Apportion `total` integers across keys proportionally to `weights` using Hamilton largest-remainder."""
    keys = list(weights.keys())
    alloc = {k: 0 for k in keys}
    if total <= 0 or not keys:
        return alloc
    eff_caps = {k: (total if caps is None else max(0, caps[k])) for k in keys}
    remaining = min(total, sum(eff_caps.values()))
    while remaining > 0:
        elig = [k for k in keys if eff_caps[k] > alloc[k] and weights[k] > 0]
        if not elig:
            elig = [k for k in keys if eff_caps[k] > alloc[k]]
            if not elig:
                break
            w_sum = len(elig)
            raw = {k: remaining / w_sum for k in elig}
        else:
            w_sum = sum(weights[k] for k in elig)
            raw = {k: remaining * (weights[k] / w_sum) for k in elig}
        added = 0
        rem_frac: list[tuple[float, int, Any]] = []
        for idx, k in enumerate(elig):
            room = eff_caps[k] - alloc[k]
            whole = min(room, int(raw[k]))
            alloc[k] += whole
            added += whole
            if alloc[k] < eff_caps[k]:
                rem_frac.append((raw[k] - int(raw[k]), -idx, k))
        remaining -= added
        if remaining <= 0:
            break
        if added == 0:
            rem_frac.sort(reverse=True)
            for _, _, k in rem_frac:
                if remaining <= 0:
                    break
                if alloc[k] < eff_caps[k]:
                    alloc[k] += 1
                    remaining -= 1
    return alloc


def assemble_uho(
    verified: list[dict[str, Any]],
    sizes: dict[str, int],
    seed: int,
    forbidden: set[tuple],
    preserved: dict[str, list[dict[str, Any]]] | None = None,
    locked_keys: dict[str, set[tuple]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Assemble strictly disjoint, exact 50/50 Black/White sign-balanced UHO books.

    When `preserved` / `locked_keys` are supplied, historical STC/LTC memberships are
    preserved in place and strictly prevented from migrating across splits. Fresh
    candidates are apportioned proportionally inside every `(sign, category, ply_band)`
    stratum so STC and LTC receive matching ply/category distributions without aliasing.
    """
    rng = random.Random(seed)
    active = [name for name, sz in sizes.items() if sz > 0]
    books: dict[str, list[dict[str, Any]]] = {name: [] for name in sizes}

    by_key: dict[tuple, dict[str, Any]] = {}
    for c in verified:
        key = bb.canonical(c["moves"])
        if key not in by_key:
            by_key[key] = c

    used: set[tuple] = set(forbidden)
    if locked_keys:
        for ks in locked_keys.values():
            used.update(ks)

    # 1. Seed each active split with its historically preserved verified openings (never cross-migrating).
    preserved_counts: dict[tuple[str, bool], int] = {(n, s): 0 for n in active for s in (True, False)}
    if preserved:
        for name in active:
            pos_lim = (sizes[name] + 1) // 2
            neg_lim = sizes[name] // 2
            for item in preserved.get(name, []):
                key = bb.canonical(item["moves"])
                if key in forbidden:
                    continue
                if locked_keys:
                    if any(key in ks for other, ks in locked_keys.items() if other != name):
                        continue
                cand = by_key.get(key)
                if cand is None:
                    continue
                ev2 = cand["eval"][1]
                is_pos = ev2 > 0
                lim = pos_lim if is_pos else neg_lim
                if preserved_counts[(name, is_pos)] >= lim:
                    continue
                books[name].append(cand)
                preserved_counts[(name, is_pos)] += 1
                used.add(key)

    # 2. Collect fresh un-locked candidates partitioned by sign.
    pos_pool: list[dict[str, Any]] = []
    neg_pool: list[dict[str, Any]] = []
    for c in verified:
        key = bb.canonical(c["moves"])
        if key in used:
            continue
        used.add(key)
        if c["eval"][1] > 0:
            pos_pool.append(c)
        elif c["eval"][1] < 0:
            neg_pool.append(c)

    # 3. Proportionally apportion each `(sign, category, ply_band)` stratum across active books.
    for pool_items, is_pos in ((pos_pool, True), (neg_pool, False)):
        rem_targets = {
            name: max(0, ((sizes[name] + (1 if is_pos else 0)) // 2) - preserved_counts[(name, is_pos)])
            for name in active
        }
        total_need = sum(rem_targets.values())
        if total_need <= 0 or not pool_items:
            continue

        by_s: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for c in pool_items:
            by_s.setdefault((c["category"], bb._ply_band(c["moves"])), []).append(c)
        strata_keys = sorted(by_s.keys())
        for k in strata_keys:
            rng.shuffle(by_s[k])

        strata_sizes = {k: len(by_s[k]) for k in strata_keys}
        strata_take = _apportion_counts(total_need, strata_sizes, caps=strata_sizes)

        rem_book = dict(rem_targets)
        for k in strata_keys:
            take = strata_take[k]
            if take <= 0:
                continue
            per_book = _apportion_counts(take, rem_book, caps=rem_book)
            lst = by_s[k]
            cursor = 0
            for name in active:
                n_take = per_book.get(name, 0)
                if n_take > 0:
                    books[name].extend(lst[cursor : cursor + n_take])
                    cursor += n_take
                    rem_book[name] -= n_take

    for name in active:
        rng.shuffle(books[name])
    return books


def load_all_existing_book_keys(dirs: list[Path], exclude_paths: set[Path]) -> set[tuple]:
    """Load D4-canonical keys from all existing JSON books in given directories except excluded paths."""
    keys: set[tuple] = set()
    seen_files: set[Path] = set()
    for directory in dirs:
        if not directory.is_dir():
            continue
        for p in sorted(directory.glob("*.json")):
            rp = p.resolve()
            if rp in exclude_paths or rp in seen_files:
                continue
            seen_files.add(rp)
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for item in data.get("openings", []):
                mv = [tuple(map(int, m.split(","))) for m in item["moves"]]
                keys.add(bb.canonical(mv))
    return keys


def _load_book_keys_from_file(path: Path) -> set[tuple]:
    """Load D4-canonical keys from a single opening book JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys: set[tuple] = set()
    for item in data.get("openings", []):
        mv = [tuple(map(int, m.split(","))) for m in item["moves"]]
        keys.add(bb.canonical(mv))
    return keys


def _load_preserved_uho_memberships(
    *,
    rule: str,
    out_dir: Path,
    repo_openings_dir: Path,
    stc_count: int,
    ltc_count: int,
    forbidden: set[tuple],
    verifier: dict[str, Any] | None,
    expected_nodes: list[int],
    cache: dict[tuple, list[int | None]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[tuple]]]:
    """Load historical UHO STC/LTC memberships so existing openings never cross-migrate across splits."""
    preserved: dict[str, list[dict[str, Any]]] = {"stc": [], "ltc": []}
    locked_keys: dict[str, set[tuple]] = {"stc": set(), "ltc": set()}
    for bname, fname in (("stc", f"stc_uho_{rule}.json"), ("ltc", f"ltc_uho_{rule}.json")):
        cand_paths: list[Path] = []
        for d in (out_dir, repo_openings_dir):
            p = (d / fname).resolve()
            if p.is_file() and p not in cand_paths:
                cand_paths.append(p)
        seen_split_keys: set[tuple] = set()
        for existing_path in cand_paths:
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            raw_existing_rule = existing.get("rule")
            if raw_existing_rule is not None and bb.normalize_rule(str(raw_existing_rule)) != rule:
                raise ValueError(
                    f"existing {existing_path.name} declares rule={raw_existing_rule!r}, expected {rule!r}"
                )
            reuse_eval = bb.verification_matches(existing.get("verification"), verifier, expected_nodes, rule=rule)
            for item in existing.get("openings", []):
                mv = [tuple(map(int, m.split(","))) for m in item["moves"]]
                if not bb.valid(mv, rule=rule):
                    continue
                key = bb.canonical(mv)
                if key in forbidden or key in seen_split_keys:
                    continue
                seen_split_keys.add(key)
                locked_keys[bname].add(key)
                if (bname == "stc" and stc_count > 0) or (bname == "ltc" and ltc_count > 0):
                    preserved[bname].append(
                        {
                            "moves": mv,
                            "category": item.get("category", "uho_natural"),
                            "source": item.get("source", f"preserved-{bname}"),
                        }
                    )
                    if cache is not None and reuse_eval and key not in cache:
                        ev = item.get("momoku_eval") or item.get("rapfi_eval")
                        if _is_complete_eval(ev):
                            cache[key] = list(ev)
                else:
                    forbidden.add(key)
    if locked_keys["stc"] or locked_keys["ltc"]:
        print(
            f"[uho:{rule}] locked existing memberships: stc={len(locked_keys['stc'])}, ltc={len(locked_keys['ltc'])}",
            flush=True,
        )
    return preserved, locked_keys


def _select_next_verify_chunk(
    pos_queue: list[dict[str, Any]],
    pos_i: int,
    neg_queue: list[dict[str, Any]],
    neg_i: int,
    unclass_queue: list[dict[str, Any]],
    unclass_i: int,
    *,
    need_pos: bool,
    need_neg: bool,
    chunk_sz: int,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Select the next verification chunk while keeping unclassified candidates active until both sides complete."""
    if not (need_pos or need_neg) or chunk_sz <= 0:
        return [], pos_i, neg_i, unclass_i

    rem_pos = len(pos_queue) - pos_i if need_pos else 0
    rem_neg = len(neg_queue) - neg_i if need_neg else 0
    rem_unclass = len(unclass_queue) - unclass_i

    chunk: list[dict[str, Any]] = []
    if rem_pos > 0 and rem_neg > 0:
        take_pos = min(rem_pos, chunk_sz // 2)
        take_neg = min(rem_neg, chunk_sz - take_pos)
        if take_pos + take_neg < chunk_sz:
            take_pos += min(rem_pos - take_pos, chunk_sz - take_pos - take_neg)
    elif rem_pos > 0:
        take_pos = min(rem_pos, chunk_sz)
        take_neg = 0
    elif rem_neg > 0:
        take_pos = 0
        take_neg = min(rem_neg, chunk_sz)
    else:
        take_pos = 0
        take_neg = 0

    if take_pos > 0:
        chunk.extend(pos_queue[pos_i : pos_i + take_pos])
        pos_i += take_pos
    if take_neg > 0:
        chunk.extend(neg_queue[neg_i : neg_i + take_neg])
        neg_i += take_neg

    room = chunk_sz - len(chunk)
    if room > 0 and rem_unclass > 0:
        take_unclass = min(rem_unclass, room)
        chunk.extend(unclass_queue[unclass_i : unclass_i + take_unclass])
        unclass_i += take_unclass

    return chunk, pos_i, neg_i, unclass_i


def _write_assembled_uho_books(
    ok: list[dict[str, Any]],
    *,
    rule: str,
    ver_meta: dict[str, Any],
    stc_count: int,
    ltc_count: int,
    min_cp: int,
    max_cp: int,
    drift: int,
    nodes1: int,
    nodes2: int,
    seed: int,
    stc_path: Path,
    ltc_path: Path,
    forbidden: set[tuple],
    preserved: dict[str, list[dict[str, Any]]] | None,
    locked_keys: dict[str, set[tuple]] | None,
) -> int:
    pos_ok = sum(1 for r in ok if r["eval"][1] > 0)
    neg_ok = sum(1 for r in ok if r["eval"][1] < 0)
    sizes = {"stc": stc_count, "ltc": ltc_count}
    books = assemble_uho(
        ok,
        sizes,
        seed,
        forbidden,
        preserved=preserved,
        locked_keys=locked_keys,
    )
    for name, need in sizes.items():
        if need > 0 and len(books[name]) < need:
            raise SystemExit(
                f"Only {len(books[name])} verified UHO openings assembled for '{name}' "
                f"(< {need} needed; black_adv={pos_ok}, white_adv={neg_ok}); increase --rollouts or shards."
            )

    is_momoku = (ver_meta.get("verifier") or {}).get("engine_type") == "momoku"
    eval_key = "momoku_eval" if is_momoku else "rapfi_eval"
    perspective_key = "eval_perspective" if is_momoku else "rapfi_eval_perspective"

    meta = {
        **ver_meta,
        "book_style": "uho",
        "min_cp": min_cp,
        "max_cp": max_cp,
        "drift": drift,
        perspective_key: "black",
        "builder": "scripts/openings/build_uho_books.py",
        "seed": seed,
    }
    if is_momoku:
        common = (
            f"UHO biased 15x15 {rule} openings (realistic MultiPV rollouts from 26 standard / Gomocup / Swap1 roots), "
            f"verified by Momoku (Mix9SVQ NNUE) at {nodes1:,} and {nodes2:,} nodes in "
            f"|eval| in [{min_cp}, {max_cp}] cp (same sign, drift <= {drift}), 50/50 Black/White zero-mean balanced, "
            "D4-deduplicated and disjoint from all existing balanced and cross-split books."
        )
    else:
        common = (
            f"UHO biased 15x15 {rule} openings (realistic YXNBEST rollouts from 26 standard / Gomocup / Swap1 roots "
            f"+ stratified Rapfi opengen), verified by Rapfi at {nodes1:,} and {nodes2:,} nodes in "
            f"|eval| in [{min_cp}, {max_cp}] cp (same sign, drift <= {drift}), 50/50 Black/White zero-mean balanced, "
            "D4-deduplicated and disjoint from all existing balanced and cross-split books."
        )

    if stc_count > 0:
        bb.write_book(
            stc_path,
            f"stc-uho-{rule}",
            books["stc"],
            "UHO STC SPRT + SPSA tuning book. " + common,
            meta,
            rule=rule,
            eval_key=eval_key,
        )
    if ltc_count > 0:
        bb.write_book(
            ltc_path,
            f"ltc-uho-{rule}",
            books["ltc"],
            "HELD-OUT UHO LTC validation book (never tune on it). " + common,
            meta,
            rule=rule,
            eval_key=eval_key,
        )

    for name, items in books.items():
        if not items:
            continue
        ev2 = [c["eval"][1] for c in items]
        abs_e = [abs(x) for x in ev2]
        pos_n = sum(1 for x in ev2 if x > 0)
        neg_n = sum(1 for x in ev2 if x < 0)
        ply_bands = {b: sum(bb._ply_band(c["moves"]) == b for c in items) for b in ("short", "mid", "deep")}
        print(
            f"[book] uho_{name}_{rule}: n={len(items)} pos/neg={pos_n}/{neg_n} "
            f"mean_e2={sum(ev2)/len(ev2):+.2f} mean_|e2|={sum(abs_e)/len(abs_e):.1f} ply={ply_bands}",
            flush=True,
        )
    digest = hashlib.sha256(json.dumps([[c["moves"] for c in books[n]] for n in sizes if books[n]]).encode()).hexdigest()[:12]
    print(f"[done] UHO books written (digest {digest})", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=bb.SUPPORTED_RULES, default="freestyle")
    ap.add_argument("--engine-type", choices=("rapfi", "momoku"), default="rapfi", help="Verification/rollout engine backend")
    ap.add_argument("--rapfi", type=Path, default=bb.DEFAULT_RAPFI)
    ap.add_argument("--rapfi-dir", type=Path, default=bb.DEFAULT_RAPFI_DIR)
    ap.add_argument("--momoku", type=Path, default=None, help="Path to Momoku UCI binary (for --engine-type momoku)")
    ap.add_argument("--nnue", type=Path, default=None, help="Path to Mix9SVQ NNUE weight (for --engine-type momoku)")
    ap.add_argument("--nnue-black", type=Path, default=None, help="Renju Black NNUE weight (for --engine-type momoku)")
    ap.add_argument("--nnue-white", type=Path, default=None, help="Renju White NNUE weight (for --engine-type momoku)")
    ap.add_argument("--hash-mb", type=int, default=64, help="Momoku Hash size in MiB per worker")
    ap.add_argument("--engine-commit", type=str, default="", help="Optional git commit label recorded in verification metadata")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--work", type=Path, default=Path("/tmp/momoku-uho-openings"))
    ap.add_argument("--min-cp", type=int, default=None, help="Minimum |eval| in cp (rule-specific default)")
    ap.add_argument("--max-cp", type=int, default=None, help="Maximum |eval| in cp (rule-specific default)")
    ap.add_argument("--drift", type=int, default=50, help="Max |e1 - e2| drift between nodes1 and nodes2")
    ap.add_argument("--nodes1", type=int, default=1_000_000)
    ap.add_argument("--nodes2", type=int, default=4_000_000)
    ap.add_argument("--screen-nodes", type=int, default=120_000, help="Fast Stage-0 screen nodes (0 disables)")
    ap.add_argument("--verify-per-sign", type=int, default=0, help="Cap fresh 1M/4M verifications per sign after Stage-0 (0=all)")
    ap.add_argument("--verify-multiplier", type=float, default=0.0, help="If >0, cap fresh per-sign verifications to mult * remaining_shortfall")
    ap.add_argument("--target-per-sign", type=int, default=0, help="Early-stop verification once each sign reaches this count (0=auto)")
    ap.add_argument("--target-black", type=int, default=0, help="Override early-stop target for black_adv (>0)")
    ap.add_argument("--target-white", type=int, default=0, help="Override early-stop target for white_adv (>0)")
    ap.add_argument("--rollouts", type=int, default=2200, help="Total natural top-K rollout seeds (partitioned across --shard)")
    ap.add_argument("--rollout-nodes", type=int, default=30_000)
    ap.add_argument("--branch-nodes", type=int, default=100_000)
    ap.add_argument("--branch-k", type=int, default=8, help="Final branching ply top-K width")
    ap.add_argument("--rollout-top-k", type=int, default=4, help="Intermediate rollout move sampling top-K width")
    ap.add_argument("--opengen", type=int, default=None, help="Rapfi opengen filler count (default 1600 for rapfi, 0 for momoku)")
    ap.add_argument("--gen-nodes", type=int, default=500_000)
    ap.add_argument("--shard", type=str, default=None, help="Deterministic rollout shard IDX/TOTAL (e.g. 0/3)")
    ap.add_argument("--shard-only", action="store_true", help="Stop after saving verified shard cache without assembling books")
    ap.add_argument("--merge-caches", nargs="+", type=Path, default=None, help="Offline-merge verified shard caches into final UHO books")
    ap.add_argument("--exclude-book", action="append", type=Path, default=[], help="Extra opening book JSON(s) whose D4 keys must be excluded")
    ap.add_argument("--stc", type=int, default=2048)
    ap.add_argument("--ltc", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out-dir", type=Path, default=REPO / "bench" / "openings")
    ap.add_argument(
        "--preserve-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Lock existing UHO STC/LTC book memberships so historical openings never migrate across splits",
    )
    args = ap.parse_args()

    rule = bb.normalize_rule(args.rule)
    def_lo, def_hi = DEFAULT_UHO_BANDS[rule]
    min_cp = def_lo if args.min_cp is None else args.min_cp
    max_cp = def_hi if args.max_cp is None else args.max_cp
    if not (1 <= min_cp < max_cp < bb.MATE_THRESHOLD):
        raise ValueError(f"invalid UHO cp window [{min_cp}, {max_cp}]")
    if args.drift < 0:
        raise ValueError(f"drift must be >= 0, got {args.drift}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_openings_dir = (REPO / "bench" / "openings").resolve()
    stc_path = out_dir / f"stc_uho_{rule}.json"
    ltc_path = out_dir / f"ltc_uho_{rule}.json"

    rebuild_targets: set[Path] = set()
    if args.stc > 0:
        rebuild_targets.add(stc_path.resolve())
        rebuild_targets.add((repo_openings_dir / f"stc_uho_{rule}.json").resolve())
    if args.ltc > 0:
        rebuild_targets.add(ltc_path.resolve())
        rebuild_targets.add((repo_openings_dir / f"ltc_uho_{rule}.json").resolve())
    forbidden = load_all_existing_book_keys([repo_openings_dir, out_dir], rebuild_targets)
    for extra_book in args.exclude_book:
        extra_keys = _load_book_keys_from_file(extra_book)
        forbidden.update(extra_keys)
        print(f"[uho:{rule}] excluded {len(extra_keys)} D4 keys from {extra_book}", flush=True)

    expected_nodes = [args.nodes1, args.nodes2]

    # Offline merge mode: assemble books directly from pre-verified shard caches without running any engine.
    if args.merge_caches:
        ver_meta, merged_results = load_and_merge_verified_caches(args.merge_caches, rule, expected_nodes)
        preserved_merge: dict[str, list[dict[str, Any]]] | None = None
        locked_merge: dict[str, set[tuple]] | None = None
        if args.preserve_existing:
            preserved_merge, locked_merge = _load_preserved_uho_memberships(
                rule=rule,
                out_dir=out_dir,
                repo_openings_dir=repo_openings_dir,
                stc_count=args.stc,
                ltc_count=args.ltc,
                forbidden=forbidden,
                verifier=ver_meta.get("verifier"),
                expected_nodes=expected_nodes,
                cache=None,
            )
        ok = [r for r in merged_results if uho_eval_passes(r["eval"], min_cp, max_cp, args.drift)]
        pos_ok = sum(1 for r in ok if r["eval"][1] > 0)
        neg_ok = sum(1 for r in ok if r["eval"][1] < 0)
        print(
            f"[uho:{rule}] merged ok={len(ok)}/{len(merged_results)} (black_adv={pos_ok}, white_adv={neg_ok})",
            flush=True,
        )
        return _write_assembled_uho_books(
            ok,
            rule=rule,
            ver_meta=ver_meta,
            stc_count=args.stc,
            ltc_count=args.ltc,
            min_cp=min_cp,
            max_cp=max_cp,
            drift=args.drift,
            nodes1=args.nodes1,
            nodes2=args.nodes2,
            seed=args.seed,
            stc_path=stc_path,
            ltc_path=ltc_path,
            forbidden=forbidden,
            preserved=preserved_merge,
            locked_keys=locked_merge,
        )

    shard = parse_shard_spec(args.shard)
    shard_tag = f"_s{shard[0]}of{shard[1]}" if shard is not None else ""
    opengen_count = (0 if args.engine_type == "momoku" else 1600) if args.opengen is None else args.opengen
    if args.engine_type == "momoku" and opengen_count > 0:
        raise ValueError("--opengen is only supported with --engine-type rapfi")

    args.work.mkdir(parents=True, exist_ok=True)

    if args.engine_type == "momoku":
        if args.momoku is None:
            raise ValueError("--engine-type momoku requires --momoku PATH")
        momoku_exe = Path(shutil.which(str(args.momoku)) or args.momoku).resolve()
        verifier = momoku_verifier_identity(
            momoku_exe,
            rule=rule,
            hash_mb=args.hash_mb,
            nnue=args.nnue,
            nnue_black=args.nnue_black,
            nnue_white=args.nnue_white,
        )
        ver_meta: dict[str, Any] = {
            "engine": "Momoku, 1 thread",
            "rule": rule,
            "nodes": expected_nodes,
            "verifier": verifier,
        }
        if args.engine_commit.strip():
            ver_meta["engine_commit"] = args.engine_commit.strip()

        def make_pool(hash_mb_override: int | None = None) -> Any:
            return MomokuPool(
                momoku_exe,
                size=args.workers,
                rule=rule,
                hash_mb=args.hash_mb if hash_mb_override is None else hash_mb_override,
                nnue=args.nnue,
                nnue_black=args.nnue_black,
                nnue_white=args.nnue_white,
            )

        def assert_unchanged() -> None:
            _assert_momoku_verifier_unchanged(
                momoku_exe, rule, args.hash_mb, args.nnue, args.nnue_black, args.nnue_white, verifier
            )
    else:
        args.rapfi_dir = args.rapfi_dir.resolve()
        executable = args.rapfi_dir / args.rapfi
        if args.rapfi.parent == Path(".") or not executable.is_file():
            executable = Path(shutil.which(str(args.rapfi)) or executable)
        args.rapfi = executable.resolve()
        verifier = bb.verifier_identity(args.rapfi, args.rapfi_dir)
        ver_meta = {"engine": "Rapfi, 1 thread", "rule": rule, "nodes": expected_nodes, "verifier": verifier}

        def make_pool(hash_mb_override: int | None = None) -> Any:
            _ = hash_mb_override
            return bb.RapfiPool(args.rapfi, args.rapfi_dir, args.workers, rule=rule)

        def assert_unchanged() -> None:
            _assert_verifier_unchanged(args.rapfi, args.rapfi_dir, verifier)

    ver_cache_path = args.work / f"uho_verified_{args.engine_type}_{rule}_{args.nodes1}_{args.nodes2}{shard_tag}.json"
    cache: dict[tuple, list[int | None]] = {}
    if ver_cache_path.exists():
        raw_ver = json.loads(ver_cache_path.read_text(encoding="utf-8"))
        if isinstance(raw_ver, dict) and bb.verification_matches(raw_ver.get("verification"), verifier, expected_nodes, rule=rule):
            for prev in raw_ver.get("results", []):
                mv = [tuple(m) for m in prev["moves"]]
                cache[bb.canonical(mv)] = prev["eval"]
            print(f"[uho:{rule}] loaded {len(cache)} cached verifications from {ver_cache_path.name}", flush=True)

    # Lock existing STC/LTC memberships so historical STC/LTC openings can NEVER cross-migrate.
    preserved: dict[str, list[dict[str, Any]]] = {"stc": [], "ltc": []}
    locked_keys: dict[str, set[tuple]] = {"stc": set(), "ltc": set()}
    if args.preserve_existing:
        preserved, locked_keys = _load_preserved_uho_memberships(
            rule=rule,
            out_dir=out_dir,
            repo_openings_dir=repo_openings_dir,
            stc_count=args.stc,
            ltc_count=args.ltc,
            forbidden=forbidden,
            verifier=verifier,
            expected_nodes=expected_nodes,
            cache=cache,
        )

    print(
        f"[uho:{rule}] engine={args.engine_type} window=[{min_cp}, {max_cp}] drift<={args.drift} "
        f"shard={args.shard or 'all'} excluding {len(forbidden)} existing D4 keys",
        flush=True,
    )

    rollout_indices = (
        [r for r in range(args.rollouts) if r % shard[1] == shard[0]]
        if shard is not None
        else list(range(args.rollouts))
    )
    nat_meta = {
        "engine_type": args.engine_type,
        "rule": rule,
        "verifier": verifier,
        "rollouts": args.rollouts,
        "shard": list(shard) if shard is not None else None,
        "rollout_nodes": args.rollout_nodes,
        "branch_nodes": args.branch_nodes,
        "branch_k": args.branch_k,
        "rollout_top_k": args.rollout_top_k,
        "min_cp": min_cp,
        "max_cp": max_cp,
        "drift": args.drift,
        "seed": args.seed,
    }
    nat_cache = args.work / f"uho_nat_{args.engine_type}_{rule}_r{args.rollouts}_{min_cp}_{max_cp}_s{args.seed}{shard_tag}.json"
    nat_cands: list[dict[str, Any]] | None = None
    if nat_cache.exists():
        raw_nat = json.loads(nat_cache.read_text(encoding="utf-8"))
        if isinstance(raw_nat, dict) and raw_nat.get("meta") == nat_meta and isinstance(raw_nat.get("candidates"), list):
            nat_cands = []
            for c in raw_nat["candidates"]:
                mv = [tuple(m) for m in c["moves"]]
                if bb.valid(mv, rule=rule):
                    c["moves"] = mv
                    nat_cands.append(c)
            print(f"[uho:{rule}] loaded {len(nat_cands)} cached natural rollout candidates", flush=True)
    if nat_cands is None:
        all_roots = build_natural_roots(rule)
        roots = (
            [rt for idx, rt in enumerate(all_roots) if idx % shard[1] == shard[0]]
            if shard is not None and len(all_roots) >= shard[1]
            else all_roots
        )
        print(
            f"[uho:{rule}] running {len(rollout_indices)} natural rollouts (of {args.rollouts}) "
            f"from {len(roots)}/{len(all_roots)} roots ({args.workers} {args.engine_type} workers)...",
            flush=True,
        )
        pool = make_pool(hash_mb_override=16)
        try:
            nat_cands = generate_natural_uho_candidates(
                pool,
                rule,
                roots,
                args.rollouts,
                min_cp,
                max_cp,
                args.drift,
                args.seed,
                rollout_nodes=args.rollout_nodes,
                branch_nodes=args.branch_nodes,
                branch_k=args.branch_k,
                rollout_top_k=args.rollout_top_k,
                rollout_indices=rollout_indices,
            )
        finally:
            pool.close()
        assert_unchanged()
        nat_cache.write_text(json.dumps({"meta": nat_meta, "candidates": nat_cands}), encoding="utf-8")

    og_cands: list[dict[str, Any]] = []
    if opengen_count > 0:
        og_meta = {
            "rule": rule,
            "verifier": verifier,
            "opengen": opengen_count,
            "gen_nodes": args.gen_nodes,
            "balance_window": max_cp,
        }
        og_cache = args.work / f"uho_og_{rule}_{opengen_count}_w{max_cp}{shard_tag}.json"
        loaded_og = False
        if og_cache.exists():
            raw_og_cache = json.loads(og_cache.read_text(encoding="utf-8"))
            if isinstance(raw_og_cache, dict) and raw_og_cache.get("meta") == og_meta and isinstance(raw_og_cache.get("candidates"), list):
                for c in raw_og_cache["candidates"]:
                    mv = [tuple(m) for m in c["moves"]]
                    if bb.valid(mv, rule=rule):
                        c["moves"] = mv
                        og_cands.append(c)
                loaded_og = True
                print(f"[uho:{rule}] loaded {len(og_cands)} cached opengen candidates", flush=True)
        if not loaded_og:
            print(f"[uho:{rule}] running Rapfi opengen x{opengen_count} (window={max_cp})...", flush=True)
            raw_og = bb.opengen_candidates(
                args.rapfi, args.rapfi_dir, opengen_count, args.workers, args.gen_nodes,
                balance_window=max_cp, rule=rule,
            )
            for c in raw_og:
                c["category"] = "uho_opengen"
            og_cands = raw_og
            assert_unchanged()
            og_cache.write_text(json.dumps({"meta": og_meta, "candidates": og_cands}), encoding="utf-8")

    # Deduplicate (preserved historical openings first, then natural rollouts, then opengen) and drop collisions.
    all_cands = preserved["stc"] + preserved["ltc"] + nat_cands + og_cands
    seen: set[tuple] = set(forbidden)
    unique: list[dict[str, Any]] = []
    for c in all_cands:
        key = bb.canonical(c["moves"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    if ver_cache_path.exists():
        raw_ver_prev = json.loads(ver_cache_path.read_text(encoding="utf-8"))
        if isinstance(raw_ver_prev, dict) and bb.verification_matches(
            raw_ver_prev.get("verification"), verifier, expected_nodes, rule=rule
        ):
            for prev in raw_ver_prev.get("results", []):
                mv = [tuple(m) for m in prev["moves"]]
                key = bb.canonical(mv)
                if key not in seen and bb.valid(mv, rule=rule):
                    seen.add(key)
                    unique.append(
                        {
                            "moves": mv,
                            "category": prev.get("category", "uho_natural"),
                            "source": prev.get("source", "cached"),
                        }
                    )
    print(
        f"[uho:{rule}] unique candidates: {len(unique)} "
        f"(uho_natural={sum(c['category']=='uho_natural' for c in unique)}, "
        f"uho_opengen={sum(c['category']=='uho_opengen' for c in unique)})",
        flush=True,
    )

    target_sign = args.target_per_sign if args.target_per_sign > 0 else (args.stc + args.ltc + 1) // 2
    target_pos = args.target_black if args.target_black > 0 else target_sign
    target_neg = args.target_white if args.target_white > 0 else target_sign

    # Optional Stage-0 fast screen on unverified candidates to avoid spending 1M/4M nodes on wild outliers.
    unverified = [c for c in unique if bb.canonical(c["moves"]) not in cache]
    pos_queue: list[dict[str, Any]] = []
    neg_queue: list[dict[str, Any]] = []
    unclass_queue: list[dict[str, Any]] = []
    if args.screen_nodes > 0 and unverified:
        screen_cache_path = args.work / f"uho_screen_{args.engine_type}_{rule}_{args.screen_nodes}{shard_tag}.json"
        screen_cache: dict[tuple, int] = {}
        if screen_cache_path.exists():
            raw_sc = json.loads(screen_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw_sc, dict) and raw_sc.get("verifier") == verifier and raw_sc.get("nodes") == args.screen_nodes:
                for item in raw_sc.get("items", []):
                    screen_cache[bb.canonical([tuple(m) for m in item["moves"]])] = int(item["e0"])
        to_screen = [c for c in unverified if bb.canonical(c["moves"]) not in screen_cache]
        if to_screen:
            print(f"[uho:{rule}] Stage-0 screening {len(to_screen)} candidates @ {args.screen_nodes:,} nodes...", flush=True)
            pool = make_pool(hash_mb_override=16)
            try:
                e0_vals = screen_uho(pool, to_screen, args.screen_nodes)
            finally:
                pool.close()
            for c, e0 in zip(to_screen, e0_vals):
                screen_cache[bb.canonical(c["moves"])] = e0
            assert_unchanged()
            screen_cache_path.write_text(
                json.dumps(
                    {
                        "verifier": verifier,
                        "nodes": args.screen_nodes,
                        "items": [
                            {"moves": [list(m) for m in c["moves"]], "e0": screen_cache[bb.canonical(c["moves"])]}
                            for c in unverified
                            if bb.canonical(c["moves"]) in screen_cache
                        ],
                    }
                ),
                encoding="utf-8",
            )
        s0_lo = max(15, min_cp - 10)
        s0_hi = max_cp + 10
        pos_s0 = [c for c in unverified if s0_lo <= screen_cache.get(bb.canonical(c["moves"]), 0) <= s0_hi]
        neg_s0 = [c for c in unverified if s0_lo <= -screen_cache.get(bb.canonical(c["moves"]), 0) <= s0_hi]
        srng = random.Random(args.seed + 77 + (shard[0] if shard is not None else 0))
        srng.shuffle(pos_s0)
        srng.shuffle(neg_s0)
        print(
            f"[uho:{rule}] Stage-0 passed [{s0_lo}, {s0_hi}]: black_adv={len(pos_s0)}, white_adv={len(neg_s0)}",
            flush=True,
        )
        if args.verify_multiplier > 0 or args.verify_per_sign > 0:
            cur_pos_ok = sum(
                1 for ev in cache.values() if uho_eval_passes(ev, min_cp, max_cp, args.drift) and ev[1] > 0
            )
            cur_neg_ok = sum(
                1 for ev in cache.values() if uho_eval_passes(ev, min_cp, max_cp, args.drift) and ev[1] < 0
            )
            if args.verify_multiplier > 0:
                pos_short = max(0, target_pos - cur_pos_ok)
                neg_short = max(0, target_neg - cur_neg_ok)
                pos_cap = int(pos_short * args.verify_multiplier) + (120 if pos_short > 0 else 0)
                neg_cap = int(neg_short * args.verify_multiplier) + (120 if neg_short > 0 else 0)
            else:
                pos_cap = max(0, args.verify_per_sign - cur_pos_ok)
                neg_cap = max(0, args.verify_per_sign - cur_neg_ok)
            pos_s0 = pos_s0[:pos_cap]
            neg_s0 = neg_s0[:neg_cap]
            print(
                f"[uho:{rule}] Stage-0 sign-capped for 1M/4M: +{len(pos_s0)} black_adv (have {cur_pos_ok} ok), "
                f"+{len(neg_s0)} white_adv (have {cur_neg_ok} ok)",
                flush=True,
            )
        pos_queue = pos_s0
        neg_queue = neg_s0
    else:
        for c in unverified:
            pre = c.get("pre_eval")
            if type(pre) is int and pre > 0:
                pos_queue.append(c)
            elif type(pre) is int and pre < 0:
                neg_queue.append(c)
            else:
                unclass_queue.append(c)

    # Also include any half-verified cached entries (e1 passed, e2 missing).
    for c in unique:
        key = bb.canonical(c["moves"])
        ev = cache.get(key)
        if ev is not None and ev[1] is None and ev[0] is not None and min_cp <= abs(ev[0]) <= max_cp:
            if ev[0] > 0:
                pos_queue.insert(0, c)
            else:
                neg_queue.insert(0, c)

    if pos_queue or neg_queue or unclass_queue:
        print(
            f"[uho:{rule}] verifying up to {len(pos_queue)} black_adv + {len(neg_queue)} white_adv "
            f"+ {len(unclass_queue)} unclassified @ {args.nodes1:,}/{args.nodes2:,} nodes "
            f"(target=+{target_pos}/-{target_neg})...",
            flush=True,
        )
        pool = make_pool()
        try:
            chunk_sz = 256
            pos_i = 0
            neg_i = 0
            unclass_i = 0
            verified_chunks = 0
            while True:
                p_ok = sum(
                    1
                    for c in unique
                    if (ev := cache.get(bb.canonical(c["moves"]))) is not None
                    and uho_eval_passes(ev, min_cp, max_cp, args.drift)
                    and ev[1] > 0
                )
                n_ok = sum(
                    1
                    for c in unique
                    if (ev := cache.get(bb.canonical(c["moves"]))) is not None
                    and uho_eval_passes(ev, min_cp, max_cp, args.drift)
                    and ev[1] < 0
                )
                if (target_pos > 0 or target_neg > 0) and (target_pos <= 0 or p_ok >= target_pos) and (target_neg <= 0 or n_ok >= target_neg):
                    print(
                        f"  [ckpt:{rule}] target +{target_pos}/-{target_neg} reached — stopping verification!",
                        flush=True,
                    )
                    break

                need_pos = target_pos <= 0 or p_ok < target_pos
                need_neg = target_neg <= 0 or n_ok < target_neg
                chunk, pos_i, neg_i, unclass_i = _select_next_verify_chunk(
                    pos_queue,
                    pos_i,
                    neg_queue,
                    neg_i,
                    unclass_queue,
                    unclass_i,
                    need_pos=need_pos,
                    need_neg=need_neg,
                    chunk_sz=chunk_sz,
                )
                if not chunk:
                    break

                fresh = verify_uho(pool, chunk, args.nodes1, args.nodes2, min_cp, max_cp, args.drift)
                assert_unchanged()
                for r in fresh:
                    cache[bb.canonical(r["moves"])] = r["eval"]
                verified_chunks += len(chunk)

                # Persist incremental checkpoint after every verified chunk for spot-preemption resilience.
                ckpt_results = []
                for c in unique:
                    k = bb.canonical(c["moves"])
                    if k in cache:
                        ev = cache[k]
                        ckpt_results.append({**c, "eval": ev, "ok": uho_eval_passes(ev, min_cp, max_cp, args.drift)})
                tmp_path = ver_cache_path.with_suffix(".json.tmp")
                tmp_path.write_text(json.dumps({"verification": ver_meta, "results": ckpt_results}), encoding="utf-8")
                tmp_path.replace(ver_cache_path)
                p_ok = sum(1 for r in ckpt_results if r["ok"] and r["eval"][1] > 0)
                n_ok = sum(1 for r in ckpt_results if r["ok"] and r["eval"][1] < 0)
                print(
                    f"  [ckpt:{rule}] verified={verified_chunks} "
                    f"(q_rem=+{len(pos_queue)-pos_i}/-{len(neg_queue)-neg_i}/?{len(unclass_queue)-unclass_i}) "
                    f"saved (total_ok={p_ok + n_ok}: black_adv={p_ok}, white_adv={n_ok})",
                    flush=True,
                )
        finally:
            pool.close()

    results = []
    for c in unique:
        key = bb.canonical(c["moves"])
        if key not in cache:
            continue
        ev = cache[key]
        results.append({**c, "eval": ev, "ok": uho_eval_passes(ev, min_cp, max_cp, args.drift)})
    assert_unchanged()
    tmp_path = ver_cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps({"verification": ver_meta, "results": results}), encoding="utf-8")
    tmp_path.replace(ver_cache_path)

    ok = [r for r in results if r["ok"]]
    pos_ok = sum(1 for r in ok if r["eval"][1] > 0)
    neg_ok = sum(1 for r in ok if r["eval"][1] < 0)
    print(f"[uho:{rule}] verified ok={len(ok)}/{len(results)} (black_adv={pos_ok}, white_adv={neg_ok})", flush=True)

    if args.shard_only:
        print(f"[uho:{rule}] --shard-only complete: saved {ver_cache_path}", flush=True)
        return 0

    return _write_assembled_uho_books(
        ok,
        rule=rule,
        ver_meta=ver_meta,
        stc_count=args.stc,
        ltc_count=args.ltc,
        min_cp=min_cp,
        max_cp=max_cp,
        drift=args.drift,
        nodes1=args.nodes1,
        nodes2=args.nodes2,
        seed=args.seed,
        stc_path=stc_path,
        ltc_path=ltc_path,
        forbidden=forbidden,
        preserved=preserved if args.preserve_existing else None,
        locked_keys=locked_keys if args.preserve_existing else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
