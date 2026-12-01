#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
#
# Copyright (C) 2024-2026 Momoku contributors
#
# This file is part of Momoku.
"""Momoku cross-platform verification, Stockfish-style Pentanomial SPRT, SPSA tuner, and PR helper.

Zero external dependencies (Python 3.10+ standard library only).
Supports both classical and Rapfi Mix9SVQ NNUE builds on Linux, macOS, and Windows.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import platform
import queue
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
OPENINGS_DIR = REPO_ROOT / "bench" / "openings"
DEFAULT_STC_OPENINGS = OPENINGS_DIR / "stc_tune_256.json"
DEFAULT_LTC_OPENINGS = OPENINGS_DIR / "ltc_validate_256.json"
DEFAULT_PRIVATE_OPENINGS = REPO_ROOT.parent / "data" / "momoku-private" / "blind_review_256.json"
DEFAULT_NNUE_CANDIDATES = [
    REPO_ROOT.parent / "third_party" / "rapfi" / "Networks" / "mix9svq" / "mix9svqfreestyle_bsmix.bin.lz4",
    REPO_ROOT / "weights" / "mix9svqfreestyle_bsmix.bin.lz4",
]

PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "openings": DEFAULT_STC_OPENINGS,
        "elo0": 0.0,
        "elo1": 30.0,
        "alpha": 0.05,
        "beta": 0.05,
        "nodes": 8_000,
        "movetime": 80,
        "max_pairs": 32,
        "description": "Fast inner-loop screening on STC book (up to 64 games)",
    },
    "stc": {
        "openings": DEFAULT_STC_OPENINGS,
        "elo0": 0.0,
        "elo1": 20.0,
        "alpha": 0.05,
        "beta": 0.05,
        "nodes": 20_000,
        "movetime": 150,
        "max_pairs": 256,
        "description": "Short-control Pentanomial SPRT [0, +20] on STC book (up to 512 games)",
    },
    "ltc": {
        "openings": DEFAULT_LTC_OPENINGS,
        "elo0": 0.0,
        "elo1": 15.0,
        "alpha": 0.05,
        "beta": 0.05,
        "nodes": 60_000,
        "movetime": 400,
        "max_pairs": 256,
        "description": "Long-control Pentanomial SPRT [0, +15] on HELD-OUT LTC book (up to 512 games)",
    },
    "simplify": {
        "openings": DEFAULT_LTC_OPENINGS,
        "elo0": -15.0,
        "elo1": 2.0,
        "alpha": 0.05,
        "beta": 0.05,
        "nodes": 40_000,
        "movetime": 250,
        "max_pairs": 256,
        "description": "Stockfish-style non-regression / simplification SPRT [-15, +2] on HELD-OUT LTC book",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_default_nnue() -> Path | None:
    env = os.environ.get("MOMOKU_NNUE_WEIGHT")
    if env:
        p = Path(env)
        if p.is_file():
            return p.resolve()
    for cand in DEFAULT_NNUE_CANDIDATES:
        if cand.is_file():
            return cand.resolve()
    return None


def find_private_openings() -> Path | None:
    env = os.environ.get("MOMOKU_PRIVATE_OPENINGS")
    if env:
        p = Path(env)
        if p.is_file():
            return p.resolve()
    if DEFAULT_PRIVATE_OPENINGS.is_file():
        return DEFAULT_PRIVATE_OPENINGS.resolve()
    return None


def d4_canonical_key(moves: list[tuple[int, int]], n: int = 15) -> tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    def transforms(x: int, y: int) -> tuple[tuple[int, int], ...]:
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
    assert best is not None
    return best


def find_cmake() -> str:
    for cand in (
        shutil.which("cmake"),
        str(REPO_ROOT.parent / ".h3-env" / "bin" / "cmake"),
    ):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("cmake not found in PATH")


def find_ctest(cmake_bin: str) -> str:
    sibling = Path(cmake_bin).with_name("ctest.exe" if os.name == "nt" else "ctest")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("ctest")
    if found:
        return found
    raise FileNotFoundError("ctest not found")


def git_rev_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
        return f"{out}-dirty" if dirty else out
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Gomoku rules (15x15 freestyle) & UCI process wrapper
# ---------------------------------------------------------------------------


def is_freestyle_win(moves: list[tuple[int, int]]) -> bool:
    if len(moves) < 9:
        return False
    x, y = moves[-1]
    stones = set(moves[(len(moves) - 1) % 2 :: 2])
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1
        for sign in (-1, 1):
            xx, yy = x + dx * sign, y + dy * sign
            while (xx, yy) in stones:
                count += 1
                xx += dx * sign
                yy += dy * sign
        if count >= 5:
            return True
    return False


class UciEngine:
    def __init__(self, executable: Path, timeout: float = 60.0):
        self.executable = Path(executable).resolve()
        self.timeout = timeout
        self.proc = subprocess.Popen(
            [str(self.executable)],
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

        def _read_stdout() -> None:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self._lines.put(line.strip())
            self._lines.put(None)

        def _read_stderr() -> None:
            assert self.proc.stderr is not None
            for line in self.proc.stderr:
                self._stderr_lines.append(line.rstrip())

        threading.Thread(target=_read_stdout, daemon=True).start()
        threading.Thread(target=_read_stderr, daemon=True).start()

    def send(self, command: str) -> None:
        if self.proc.poll() is not None:
            raise RuntimeError(f"engine exited unexpectedly ({self.proc.returncode}): {self._stderr_lines[-5:]}")
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def wait(self, prefix: str, allow_info_string: bool = False) -> list[str]:
        collected: list[str] = []
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"engine watchdog expired ({self.timeout}s) waiting for '{prefix}'")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f"engine watchdog expired ({self.timeout}s) waiting for '{prefix}'") from exc
            if line is None:
                raise RuntimeError(f"engine terminated with code {self.proc.poll()}: {self._stderr_lines[-5:]}")
            if line.startswith("info string ") and not allow_info_string:
                # Non-diagnostic errors are reported as info string
                if not line.startswith("info string nnue_isa "):
                    raise RuntimeError(f"engine protocol error: {line}")
            collected.append(line)
            if line.startswith(prefix):
                return collected

    def configure(self, options: dict[str, str | int]) -> None:
        self.send("uci")
        self.wait("uciok", allow_info_string=True)
        for key, value in options.items():
            self.send(f"setoption name {key} value {value}")
        self.send("isready")
        self.wait("readyok")

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.send("quit")
                self.proc.wait(timeout=3.0)
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def parse_kv_options(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid option '{item}', expected KEY=VALUE")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------------------
# Stockfish Fishtest-grade Pentanomial SPRT & Elo Statistics
# ---------------------------------------------------------------------------


def logistic_score(elo: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -elo / 400.0))


def score_to_elo(score: float) -> float:
    s = min(max(score, 1e-6), 1.0 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def _pentanomial_max_ll(counts: list[int], target_mu: float) -> float:
    """Constrained MLE log-likelihood max_{q: sum q=1, sum q*x=target_mu} sum n_i log q_i.

    Matches Fishtest's exact Pentanomial GLRT formulation.
    """
    xs = (0.0, 0.25, 0.5, 0.75, 1.0)
    # Regularize lightly (0.5 pseudocount total spread across bins) so degenerate early pairs stay finite.
    reg = [c + 0.1 for c in counts]
    total = sum(reg)
    # Find Lagrange multiplier lam in (lam_min, lam_max) such that sum reg_i*(x_i - mu) / (total + lam*(x_i - mu)) = 0
    # Valid domain requires total + lam * (x_i - mu) > 0 for all i.
    eps = 1e-12
    lam_lo = -1e18
    lam_hi = 1e18
    for x in xs:
        d = x - target_mu
        if d > 0:
            lam_lo = max(lam_lo, -total / d + eps)
        elif d < 0:
            lam_hi = min(lam_hi, -total / d - eps)

    def f(lam: float) -> float:
        return sum(n * (x - target_mu) / (total + lam * (x - target_mu)) for n, x in zip(reg, xs))

    # f(lam) is strictly decreasing in (lam_lo, lam_hi)
    lo, hi = lam_lo, lam_hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    ll = 0.0
    for n, x in zip(reg, xs):
        q = n / (total + lam * (x - target_mu))
        ll += n * math.log(max(q, 1e-300))
    return ll


@dataclasses.dataclass
class SprtStats:
    pairs: int
    games: int
    wins: int
    draws: int
    losses: int
    pentanomial: list[int]  # [LL, LD, WL+DD, WD, WW]
    score: float
    elo: float
    elo_err95: float
    nelo: float
    los: float
    llr: float
    lower_bound: float
    upper_bound: float
    status: str  # "running" | "H1_ACCEPTED" | "H0_REJECTED" | "INCONCLUSIVE"


def compute_pentanomial_sprt(
    pentanomial: list[int],
    wins: int,
    draws: int,
    losses: int,
    elo0: float,
    elo1: float,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> SprtStats:
    pairs = sum(pentanomial)
    games = wins + draws + losses
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)

    if pairs == 0:
        return SprtStats(0, 0, 0, 0, 0, list(pentanomial), 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, lower, upper, "running")

    xs = (0.0, 0.25, 0.5, 0.75, 1.0)
    mu = sum(c * x for c, x in zip(pentanomial, xs)) / pairs
    var = sum(c * (x - mu) ** 2 for c, x in zip(pentanomial, xs)) / max(pairs, 1)
    # Use a conservative floor only when sample variance is strictly zero (e.g. all pairs WL)
    # so early 95% CI is never misleadingly reported as ±0.04 Elo.
    eff_var = var if var > 1e-9 else 0.0625 / max(pairs, 1)
    se = math.sqrt(eff_var / pairs)

    elo = score_to_elo(mu)
    elo_lo = score_to_elo(mu - 1.95996398454 * se)
    elo_hi = score_to_elo(mu + 1.95996398454 * se)
    elo_err95 = 0.5 * (elo_hi - elo_lo)

    # Normalized Elo (Fishtest nElo: 800/ln(10) * (mu - 0.5) / sqrt(2 * var))
    nelo = (800.0 / math.log(10.0)) * (mu - 0.5) / math.sqrt(max(2.0 * eff_var, 1e-9))

    # Likelihood of Superiority (LOS)
    z = (mu - 0.5) / max(se, 1e-12)
    los = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    mu0 = logistic_score(elo0)
    mu1 = logistic_score(elo1)
    llr = _pentanomial_max_ll(pentanomial, mu1) - _pentanomial_max_ll(pentanomial, mu0)

    status = "running"
    if llr >= upper:
        status = "H1_ACCEPTED"
    elif llr <= lower:
        status = "H0_REJECTED"

    return SprtStats(
        pairs=pairs,
        games=games,
        wins=wins,
        draws=draws,
        losses=losses,
        pentanomial=list(pentanomial),
        score=mu,
        elo=elo,
        elo_err95=elo_err95,
        nelo=nelo,
        los=los,
        llr=llr,
        lower_bound=lower,
        upper_bound=upper,
        status=status,
    )


# ---------------------------------------------------------------------------
# Built-in bench & paired A/B speed benchmark
# ---------------------------------------------------------------------------


def run_builtin_bench_once(
    binary: Path,
    depth: int | None = None,
    nodes: int | None = None,
    nnue: Path | None = None,
    cpu: int | None = None,
) -> dict[str, Any]:
    cmd: list[str] = []
    if cpu is not None and platform.system() == "Linux" and shutil.which("taskset"):
        cmd.extend(["taskset", "-c", str(cpu)])
    cmd.extend([str(binary), "bench"])
    if nodes is not None:
        cmd.extend(["--nodes", str(nodes)])
    elif depth is not None:
        cmd.extend(["--depth", str(depth)])
    if nnue is not None:
        cmd.extend(["--nnue", str(nnue)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    text = proc.stderr + "\n" + proc.stdout

    def grab(pattern: str) -> str:
        m = re.search(pattern, text)
        if not m:
            raise RuntimeError(f"Could not parse '{pattern}' from bench output:\n{text}")
        return m.group(1).strip()

    return {
        "nnue_info": grab(r"NNUE enabled\s*:\s*(.+)"),
        "time_ms": int(grab(r"Total time \(ms\)\s*:\s*(\d+)")),
        "nodes": int(grab(r"Nodes searched\s*:\s*(\d+)")),
        "nps": int(grab(r"Nodes/second\s*:\s*(\d+)")),
        "signature": grab(r"Bench signature\s*:\s*(0x[0-9a-fA-F]+)"),
    }


def cmd_bench(args: argparse.Namespace) -> int:
    binary = Path(args.engine).resolve()
    nnue = Path(args.nnue).resolve() if args.nnue else None
    result = run_builtin_bench_once(binary, depth=args.depth, nodes=args.nodes, nnue=nnue, cpu=args.cpu)
    result["engine"] = str(binary)
    result["engine_sha256"] = sha256_file(binary)
    result["nnue"] = str(nnue) if nnue else None
    result["git_rev"] = git_rev_short()
    print(json.dumps(result, indent=2))
    return 0


def cmd_bench_ab(args: argparse.Namespace) -> int:
    base = Path(args.base).resolve()
    cand = Path(args.cand).resolve()
    nnue = Path(args.nnue).resolve() if args.nnue else None

    # Warmup
    run_builtin_bench_once(base, depth=args.depth, nodes=args.nodes, nnue=nnue, cpu=args.cpu)
    run_builtin_bench_once(cand, depth=args.depth, nodes=args.nodes, nnue=nnue, cpu=args.cpu)

    deltas: list[float] = []
    base_nps_list: list[int] = []
    cand_nps_list: list[int] = []
    base_sig = None
    cand_sig = None
    base_nodes = None
    cand_nodes = None

    for r in range(args.rounds):
        order = ("base", "cand") if r % 2 == 0 else ("cand", "base")
        res: dict[str, dict[str, Any]] = {}
        for tag in order:
            b = base if tag == "base" else cand
            res[tag] = run_builtin_bench_once(b, depth=args.depth, nodes=args.nodes, nnue=nnue, cpu=args.cpu)

        b_nps = res["base"]["nps"]
        c_nps = res["cand"]["nps"]
        delta_pct = (c_nps - b_nps) * 100.0 / max(1, b_nps)
        deltas.append(delta_pct)
        base_nps_list.append(b_nps)
        cand_nps_list.append(c_nps)
        base_sig = res["base"]["signature"]
        cand_sig = res["cand"]["signature"]
        base_nodes = res["base"]["nodes"]
        cand_nodes = res["cand"]["nodes"]
        print(
            f"round {r + 1}/{args.rounds}: base={b_nps:,} nps  cand={c_nps:,} nps  delta={delta_pct:+.2f}%",
            flush=True,
        )

    med_delta = statistics.median(deltas)
    mean_delta = statistics.mean(deltas)
    stdev_delta = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    sig_match = (base_sig == cand_sig) and (base_nodes == cand_nodes)

    report = {
        "schema": "momoku-bench-ab-v1",
        "base": str(base),
        "cand": str(cand),
        "base_sha256": sha256_file(base),
        "cand_sha256": sha256_file(cand),
        "nnue": str(nnue) if nnue else None,
        "depth": args.depth,
        "nodes": args.nodes,
        "rounds": args.rounds,
        "base_median_nps": int(statistics.median(base_nps_list)),
        "cand_median_nps": int(statistics.median(cand_nps_list)),
        "median_delta_pct": round(med_delta, 3),
        "mean_delta_pct": round(mean_delta, 3),
        "stdev_delta_pct": round(stdev_delta, 3),
        "min_delta_pct": round(min(deltas), 3),
        "max_delta_pct": round(max(deltas), 3),
        "base_nodes": base_nodes,
        "cand_nodes": cand_nodes,
        "base_signature": base_sig,
        "cand_signature": cand_sig,
        "non_functional_identical": sig_match,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Paired A/B Bench Summary ===")
    print(f"Base median NPS : {report['base_median_nps']:,} (nodes={base_nodes}, sig={base_sig})")
    print(f"Cand median NPS : {report['cand_median_nps']:,} (nodes={cand_nodes}, sig={cand_sig})")
    print(
        f"Paired delta    : median {med_delta:+.2f}% (mean {mean_delta:+.2f}%, range [{min(deltas):+.2f}%, {max(deltas):+.2f}%])"
    )
    print(f"Identical bench : {'YES (No functional change)' if sig_match else 'NO (Functional change)'}")
    return 0


# ---------------------------------------------------------------------------
# Protocol smoke test & full verification
# ---------------------------------------------------------------------------


def run_protocol_smoke(binary: Path, nnue: Path | None = None) -> None:
    eng = UciEngine(binary, timeout=30.0)
    try:
        eng.send("uci")
        uci_lines = eng.wait("uciok", allow_info_string=True)
        assert any(l.startswith("id name momoku") for l in uci_lines), "missing id name"
        assert any("option name NNUEFile" in l for l in uci_lines), "missing NNUEFile option"

        eng.send("tuneparams")
        tp_line = eng._lines.get(timeout=5.0)
        assert tp_line is not None
        params = json.loads(tp_line)
        assert isinstance(params, list) and len(params) >= 20, "unexpected tuneparams payload"

        eng.send("setoption name Threads value 1")
        eng.send("setoption name Hash value 16")
        if nnue is not None:
            eng.send(f"setoption name NNUEFile value {nnue}")
        eng.send("isready")
        eng.wait("readyok")

        # Invalid option must report info string and keep engine alive
        eng.send("setoption name DefinitelyUnknownOption value 42")
        err_line = eng._lines.get(timeout=5.0)
        assert err_line and err_line.startswith("info string "), f"expected info string error, got {err_line}"

        # Test go nodes, go depth, go movetime
        eng.send("ucinewgame")
        eng.send("position startpos moves 7,7 8,8 6,7")
        eng.send("go nodes 500")
        lines = eng.wait("bestmove ")
        assert lines[-1].startswith("bestmove ") and lines[-1] != "bestmove none"

        eng.send("position startpos moves 7,7 8,8 6,7")
        eng.send("go depth 4")
        lines = eng.wait("bestmove ")
        assert lines[-1].startswith("bestmove ") and lines[-1] != "bestmove none"

        eng.send("position startpos moves 7,7 8,8 6,7")
        eng.send("go movetime 100")
        lines = eng.wait("bestmove ")
        assert lines[-1].startswith("bestmove ") and lines[-1] != "bestmove none"
    finally:
        eng.close()


def cmd_verify(args: argparse.Namespace) -> int:
    cmake = find_cmake()
    ctest = find_ctest(cmake)
    nnue = Path(args.nnue).resolve() if args.nnue else find_default_nnue()

    preset = args.preset
    if not preset:
        if platform.system() == "Windows":
            preset = "nnue-avx2" if nnue else "release"
        else:
            preset = "linux-nnue-avx2" if nnue else "linux-release"

    summary: dict[str, Any] = {
        "schema": "momoku-verify-v1",
        "git_rev": git_rev_short(),
        "preset": preset,
        "nnue": str(nnue) if nnue else None,
        "checks": {},
    }

    # 1. Optional clang-format check
    if not args.skip_format and shutil.which("clang-format"):
        src_files = [
            str(p)
            for p in sorted(
                list((REPO_ROOT / "src").glob("*.cpp"))
                + list((REPO_ROOT / "src").glob("*.h"))
                + list((REPO_ROOT / "tests").glob("*.cpp"))
                + list((REPO_ROOT / "bench").glob("*.cpp"))
            )
        ]
        cf = subprocess.run(["clang-format", "--dry-run", "--Werror"] + src_files, capture_output=True, text=True)
        summary["checks"]["clang_format"] = "PASS" if cf.returncode == 0 else "FAIL"
        if cf.returncode != 0:
            print("clang-format check FAILED:\n" + cf.stderr, file=sys.stderr)
            if args.strict_format:
                return 1
    else:
        summary["checks"]["clang_format"] = "SKIPPED"

    # 2. Configure & build target preset
    print(f"[verify] Configuring & building preset '{preset}'...", flush=True)
    subprocess.run([cmake, "--preset", preset], cwd=REPO_ROOT, check=True)
    build_preset = f"{preset}-build"
    subprocess.run([cmake, "--build", "--preset", build_preset, "-j", str(args.jobs)], cwd=REPO_ROOT, check=True)
    summary["checks"]["build"] = "PASS"

    # 3. CTest unit & NNUE regression tests
    build_dir = REPO_ROOT / "build" / "cmake" / preset
    print(f"[verify] Running ctest in {build_dir}...", flush=True)
    ctest_cmd = [ctest, "--test-dir", str(build_dir), "--output-on-failure"]
    if platform.system() == "Windows":
        ctest_cmd.extend(["-C", "Release"])
    subprocess.run(ctest_cmd, cwd=REPO_ROOT, check=True)
    summary["checks"]["ctest"] = "PASS"

    # 4. Locate built engine executable & run protocol smoke + builtin bench
    exe_candidates = list((REPO_ROOT / "build" / "nnue").rglob("momok_*_nnue_release*")) if "nnue" in preset else list(
        (REPO_ROOT / "build" / "release").glob("momok_*_alpha_release*")
    )
    exe_candidates = [p for p in exe_candidates if p.is_file() and not p.name.endswith((".pdb", ".lib", ".exp", ".so", ".dll"))]
    if not exe_candidates:
        raise FileNotFoundError(f"Could not locate built engine binary for preset '{preset}'")
    engine_bin = sorted(exe_candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    summary["engine_binary"] = str(engine_bin)
    summary["engine_sha256"] = sha256_file(engine_bin)

    print(f"[verify] Protocol smoke test on {engine_bin.name}...", flush=True)
    run_protocol_smoke(engine_bin, nnue if "nnue" in preset else None)
    summary["checks"]["protocol_smoke"] = "PASS"

    print(f"[verify] Running Stockfish-style deterministic bench (depth={args.bench_depth})...", flush=True)
    bench_classical = run_builtin_bench_once(engine_bin, depth=args.bench_depth, nnue=None)
    summary["bench_classical"] = bench_classical
    if "nnue" in preset and nnue is not None:
        bench_nnue = run_builtin_bench_once(engine_bin, depth=args.bench_depth, nnue=nnue)
        summary["bench_nnue"] = bench_nnue

    # 5. Optional ASan + UBSan check on Linux
    if args.asan and platform.system() == "Linux":
        print("[verify] Running ASan + UBSan suite (linux-asan)...", flush=True)
        subprocess.run([cmake, "--preset", "linux-asan"], cwd=REPO_ROOT, check=True)
        subprocess.run([cmake, "--build", "--preset", "linux-asan-build", "-j", str(args.jobs)], cwd=REPO_ROOT, check=True)
        subprocess.run(
            [ctest, "--test-dir", str(REPO_ROOT / "build" / "cmake" / "linux-asan"), "--output-on-failure"],
            cwd=REPO_ROOT,
            check=True,
        )
        summary["checks"]["asan_ubsan"] = "PASS"
    else:
        summary["checks"]["asan_ubsan"] = "SKIPPED"

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Verify Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Parallel Color-Swapped Pentanomial SPRT Match Runner
# ---------------------------------------------------------------------------


def play_single_game(
    opening_moves: list[tuple[int, int]],
    black_bin: Path,
    white_bin: Path,
    black_opts: dict[str, str | int],
    white_opts: dict[str, str | int],
    mode: str,
    nodes_budget: int,
    movetime_ms: int,
    watchdog_s: float,
) -> dict[str, Any]:
    """Plays one 15x15 freestyle game with strict legality, timeout, and node-budget checks."""
    black_eng = UciEngine(black_bin, timeout=watchdog_s)
    white_eng = UciEngine(white_bin, timeout=watchdog_s)
    try:
        black_eng.configure(black_opts)
        white_eng.configure(white_opts)
        black_eng.send("ucinewgame")
        white_eng.send("ucinewgame")
        black_eng.send("isready")
        white_eng.send("isready")
        black_eng.wait("readyok")
        white_eng.wait("readyok")

        moves = list(opening_moves)
        occupied = set(moves)
        winner: str | None = None
        go_cmd = f"go nodes {nodes_budget}" if mode == "nodes" else f"go movetime {movetime_ms}"

        while len(moves) < 225:
            side = "black" if len(moves) % 2 == 0 else "white"
            eng = black_eng if side == "black" else white_eng

            mstr = " ".join(f"{x},{y}" for x, y in moves)
            eng.send(f"position startpos moves {mstr}" if moves else "position startpos")
            t0 = time.monotonic()
            eng.send(go_cmd)
            lines = eng.wait("bestmove ")
            elapsed = time.monotonic() - t0

            best_parts = lines[-1].split()
            if len(best_parts) < 2 or best_parts[1] == "none":
                raise RuntimeError(f"{side} returned '{lines[-1]}' on non-full board (ply {len(moves)})")
            x_s, y_s = best_parts[1].split(",")
            move = (int(x_s), int(y_s))
            if not (0 <= move[0] < 15 and 0 <= move[1] < 15) or move in occupied:
                raise RuntimeError(f"{side} played illegal move {move} at ply {len(moves)}")

            if mode == "nodes":
                reported_nodes = None
                for ln in lines:
                    ws = ln.split()
                    if "nodes" in ws:
                        idx = ws.index("nodes")
                        if idx + 1 < len(ws):
                            reported_nodes = int(ws[idx + 1])
                if reported_nodes is None or reported_nodes > nodes_budget:
                    raise RuntimeError(f"{side} node budget violated: {reported_nodes} > {nodes_budget}")
            else:
                # Soft guard against severe timeout overrun (> max(2s, 3x movetime))
                if elapsed > max(2.0, 3.0 * movetime_ms / 1000.0):
                    raise RuntimeError(f"{side} severely exceeded movetime ({elapsed:.2f}s vs {movetime_ms}ms)")

            moves.append(move)
            occupied.add(move)
            if is_freestyle_win(moves):
                winner = side
                break

        return {
            "winner": winner,  # "black" | "white" | None (draw)
            "plies": len(moves),
            "moves": [f"{x},{y}" for x, y in moves],
        }
    finally:
        black_eng.close()
        white_eng.close()


def play_opening_pair(
    pair_idx: int,
    opening: dict[str, Any],
    base_bin: Path,
    cand_bin: Path,
    base_opts: dict[str, str | int],
    cand_opts: dict[str, str | int],
    mode: str,
    nodes_budget: int,
    movetime_ms: int,
    watchdog_s: float,
) -> dict[str, Any]:
    coords = [tuple(map(int, m.split(","))) for m in opening["moves"]]

    # Game A: cand = black, base = white
    g1 = play_single_game(coords, cand_bin, base_bin, cand_opts, base_opts, mode, nodes_budget, movetime_ms, watchdog_s)
    # Game B: base = black, cand = white
    g2 = play_single_game(coords, base_bin, cand_bin, base_opts, cand_opts, mode, nodes_budget, movetime_ms, watchdog_s)

    def cand_points(game: dict[str, Any], cand_color: str) -> int:
        if game["winner"] is None:
            return 1  # draw -> 0.5 (x2 = 1)
        return 2 if game["winner"] == cand_color else 0

    p1 = cand_points(g1, "black")
    p2 = cand_points(g2, "white")
    pair_bin = p1 + p2  # 0=LL, 1=LD, 2=WL/DD, 3=WD, 4=WW

    wins = int(p1 == 2) + int(p2 == 2)
    draws = int(p1 == 1) + int(p2 == 1)
    losses = int(p1 == 0) + int(p2 == 0)

    return {
        "pair_idx": pair_idx,
        "opening_id": opening["id"],
        "opening_moves": opening["moves"],
        "pair_bin": pair_bin,
        "cand_wins": wins,
        "draws": draws,
        "cand_losses": losses,
        "game_cand_black": g1,
        "game_cand_white": g2,
    }


def render_pr_match_markdown(report: dict[str, Any]) -> str:
    s = report["sprt"]
    p = s["pentanomial"]
    lines = [
        f"### Verification Match ({report['preset'].upper()} · {report['mode']})",
        "",
        f"- **Status**: `{s['status']}` (`LLR = {s['llr']:+.3f}` in `[{s['lower_bound']:.2f}, {s['upper_bound']:.2f}]`, bounds `[{report['elo0']:+.1f}, {report['elo1']:+.1f}]`)",
        f"- **Elo**: `{s['elo']:+.2f} ± {s['elo_err95']:.2f}` (95% CI), `nElo = {s['nelo']:+.2f}`, `LOS = {s['los']*100:.1f}%`",
        f"- **Score**: `{s['score']*100:.2f}%` over **{s['games']} games** ({s['pairs']} pairs) — `W/D/L = {s['wins']}/{s['draws']}/{s['losses']}`",
        f"- **Pentanomial `[LL, LD, WL/DD, WD, WW]`**: `{p}`",
        f"- **Budget**: `{report['mode']}={report['nodes'] if report['mode'] == 'nodes' else str(report['movetime']) + 'ms'}`, `Hash={report['hash_mb']}MiB`, `Threads=1`",
        f"- **Openings**: `{Path(report['openings']).name}` (`sha256:{report['openings_sha256'][:12]}`)",
        f"- **NNUE**: `{Path(report['nnue']).name if report['nnue'] else 'disabled'}`"
        + (f" (`sha256:{report['nnue_sha256'][:12]}`)" if report.get("nnue_sha256") else ""),
        f"- **Base opts**: `{report['base_options']}`",
        f"- **Cand opts**: `{report['cand_options']}`",
    ]
    return "\n".join(lines) + "\n"


def cmd_match(args: argparse.Namespace) -> int:
    preset_cfg = PRESETS[args.preset]
    base_bin = Path(args.base).resolve()
    cand_bin = Path(args.cand).resolve() if args.cand else base_bin
    openings_path = Path(args.openings).resolve() if args.openings else preset_cfg["openings"]
    nnue = Path(args.nnue).resolve() if args.nnue else find_default_nnue()

    mode = args.mode
    nodes_budget = args.nodes if args.nodes is not None else preset_cfg["nodes"]
    movetime_ms = args.movetime if args.movetime is not None else preset_cfg["movetime"]
    elo0 = args.elo0 if args.elo0 is not None else preset_cfg["elo0"]
    elo1 = args.elo1 if args.elo1 is not None else preset_cfg["elo1"]
    alpha = args.alpha if args.alpha is not None else preset_cfg["alpha"]
    beta = args.beta if args.beta is not None else preset_cfg["beta"]
    max_pairs = args.max_pairs if args.max_pairs is not None else preset_cfg["max_pairs"]

    book = json.loads(openings_path.read_text(encoding="utf-8"))
    openings = list(book["openings"])
    rng = random.Random(args.seed)
    rng.shuffle(openings)
    if max_pairs > len(openings):
        if mode == "nodes":
            print(
                f"Warning: max_pairs ({max_pairs}) > unique openings ({len(openings)}); capping at {len(openings)} for fixed-node mode to avoid duplicate deterministic games.",
                file=sys.stderr,
            )
            max_pairs = len(openings)
        else:
            # Cycle openings if wall-clock mode requests more pairs
            openings = (openings * ((max_pairs // len(openings)) + 1))[:max_pairs]
    else:
        openings = openings[:max_pairs]

    common_opts: dict[str, str | int] = {"Threads": 1, "Hash": args.hash_mb}
    if nnue is not None and not args.no_nnue:
        common_opts["NNUEFile"] = str(nnue)
    base_opts = {**common_opts, **parse_kv_options(args.base_opt or [])}
    cand_opts = {**common_opts, **parse_kv_options(args.cand_opt or [])}

    out_dir = Path(args.output).resolve() if args.output else None
    games_log = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        games_log = (out_dir / "games.jsonl").open("w", encoding="utf-8")

    pentanomial = [0, 0, 0, 0, 0]
    wins = draws = losses = 0
    stats = compute_pentanomial_sprt(pentanomial, wins, draws, losses, elo0, elo1, alpha, beta)
    t_start = time.monotonic()

    print(
        f"[match:{args.preset}] mode={mode} budget={nodes_budget if mode == 'nodes' else f'{movetime_ms}ms'} "
        f"SPRT=[{elo0:+.1f}, {elo1:+.1f}] pairs<= {len(openings)} workers={args.workers} "
        f"book={openings_path.name} nnue={nnue.name if (nnue and not args.no_nnue) else 'off'}",
        flush=True,
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            next_idx = 0
            in_flight: dict[concurrent.futures.Future[dict[str, Any]], int] = {}

            def submit_more() -> None:
                nonlocal next_idx
                while len(in_flight) < args.workers and next_idx < len(openings):
                    fut = pool.submit(
                        play_opening_pair,
                        next_idx,
                        openings[next_idx],
                        base_bin,
                        cand_bin,
                        base_opts,
                        cand_opts,
                        mode,
                        nodes_budget,
                        movetime_ms,
                        args.watchdog,
                    )
                    in_flight[fut] = next_idx
                    next_idx += 1

            submit_more()
            while in_flight:
                done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done:
                    in_flight.pop(fut)
                    pair_res = fut.result()
                    pentanomial[pair_res["pair_bin"]] += 1
                    wins += pair_res["cand_wins"]
                    draws += pair_res["draws"]
                    losses += pair_res["cand_losses"]
                    if games_log is not None:
                        games_log.write(json.dumps(pair_res) + "\n")
                        games_log.flush()

                    stats = compute_pentanomial_sprt(pentanomial, wins, draws, losses, elo0, elo1, alpha, beta)
                    elapsed = time.monotonic() - t_start
                    print(
                        f"  pairs={stats.pairs:3d}/{len(openings)} games={stats.games:3d} "
                        f"W/D/L={wins}/{draws}/{losses} ptnml={pentanomial} "
                        f"Elo={stats.elo:+6.2f}±{stats.elo_err95:5.2f} "
                        f"LLR={stats.llr:+6.3f} [{stats.lower_bound:.2f},{stats.upper_bound:.2f}] "
                        f"({elapsed:.1f}s)",
                        flush=True,
                    )

                if stats.status != "running" and stats.pairs >= args.min_pairs:
                    # Stop launching new pairs; let already-running pairs finish cleanly
                    for fut in list(in_flight.keys()):
                        fut.cancel()
                    break
                submit_more()
    finally:
        if games_log is not None:
            games_log.close()

    if stats.status == "running":
        stats = dataclasses.replace(stats, status="INCONCLUSIVE")

    report = {
        "schema": "momoku-sprt-match-v1",
        "git_rev": git_rev_short(),
        "preset": args.preset,
        "mode": mode,
        "nodes": nodes_budget,
        "movetime": movetime_ms,
        "hash_mb": args.hash_mb,
        "elo0": elo0,
        "elo1": elo1,
        "alpha": alpha,
        "beta": beta,
        "seed": args.seed,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "base": str(base_bin),
        "base_sha256": sha256_file(base_bin),
        "cand": str(cand_bin),
        "cand_sha256": sha256_file(cand_bin),
        "nnue": str(nnue) if (nnue and not args.no_nnue) else None,
        "nnue_sha256": sha256_file(nnue) if (nnue and not args.no_nnue) else None,
        "openings": str(openings_path),
        "openings_sha256": sha256_file(openings_path),
        "base_options": base_opts,
        "cand_options": cand_opts,
        "sprt": dataclasses.asdict(stats),
    }

    md = render_pr_match_markdown(report)
    if out_dir is not None:
        (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "pr_report.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    return 0


# ---------------------------------------------------------------------------
# Built-in SPSA Parameter Tuner (Stockfish-style)
# ---------------------------------------------------------------------------


def query_tuneparams(binary: Path) -> list[dict[str, Any]]:
    eng = UciEngine(binary, timeout=15.0)
    try:
        eng.send("tuneparams")
        line = eng._lines.get(timeout=5.0)
        assert line is not None
        return json.loads(line)
    finally:
        eng.close()


def cmd_spsa(args: argparse.Namespace) -> int:
    engine_bin = Path(args.engine).resolve()
    nnue = Path(args.nnue).resolve() if args.nnue else find_default_nnue()
    openings_path = Path(args.openings).resolve() if args.openings else DEFAULT_STC_OPENINGS
    book = json.loads(openings_path.read_text(encoding="utf-8"))
    openings = list(book["openings"])

    all_params = query_tuneparams(engine_bin)
    by_name = {p["name"]: p for p in all_params}

    if args.params:
        selected_names = [x.strip() for x in args.params.split(",") if x.strip()]
        for name in selected_names:
            if name not in by_name:
                raise ValueError(f"Unknown tunable parameter '{name}'. Available: {sorted(by_name)}")
        tuned_defs = [by_name[n] for n in selected_names]
    elif args.category:
        cats = {c.strip() for c in args.category.split(",") if c.strip()}
        tuned_defs = [p for p in all_params if p["category"] in cats]
        if not tuned_defs:
            raise ValueError(f"No tunable params matched categories {cats}")
    else:
        tuned_defs = [p for p in all_params if p["category"] in ("pruning", "ordering")]

    fixed_opts = parse_kv_options(args.fixed_opt or [])
    common_opts: dict[str, str | int] = {"Threads": 1, "Hash": args.hash_mb}
    if nnue is not None and not args.no_nnue:
        common_opts["NNUEFile"] = str(nnue)
    common_opts.update(fixed_opts)

    theta = {p["name"]: float(fixed_opts.get(p["name"], p["default"])) for p in tuned_defs}
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "spsa_history.jsonl"

    rng = random.Random(args.seed)
    A = max(10.0, 0.1 * args.iterations)
    alpha_exp = 0.602
    gamma_exp = 0.101

    print(
        f"[spsa] tuning {len(tuned_defs)} params over {args.iterations} iters "
        f"({args.pairs_per_iter} pairs/iter, mode={args.mode}, budget={args.nodes if args.mode == 'nodes' else f'{args.movetime}ms'})",
        flush=True,
    )
    print("  params:", ", ".join(f"{p['name']}={int(theta[p['name']])}[{p['min']}..{p['max']}]" for p in tuned_defs), flush=True)

    with hist_path.open("w", encoding="utf-8") as hist_f:
        for k in range(1, args.iterations + 1):
            ak_scale = ((A + 1.0) / (A + k)) ** alpha_exp
            ck_scale = 1.0 / (k ** gamma_exp)

            delta = {p["name"]: rng.choice((-1.0, 1.0)) for p in tuned_defs}
            plus_opts = dict(common_opts)
            minus_opts = dict(common_opts)

            for p in tuned_defs:
                name = p["name"]
                c_i = max(1.0, p["step"] * ck_scale)
                v_plus = int(round(min(max(theta[name] + c_i * delta[name], p["min"]), p["max"])))
                v_minus = int(round(min(max(theta[name] - c_i * delta[name], p["min"]), p["max"])))
                if v_plus == v_minus:
                    step_dir = 1 if delta[name] > 0 else -1
                    v_plus = int(min(max(round(theta[name]) + step_dir, p["min"]), p["max"]))
                    v_minus = int(min(max(round(theta[name]) - step_dir, p["min"]), p["max"]))
                plus_opts[name] = v_plus
                minus_opts[name] = v_minus

            batch_openings = rng.sample(openings, k=min(args.pairs_per_iter, len(openings)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        play_opening_pair,
                        idx,
                        op,
                        engine_bin,
                        engine_bin,
                        minus_opts,  # base = theta-
                        plus_opts,   # cand = theta+
                        args.mode,
                        args.nodes,
                        args.movetime,
                        args.watchdog,
                    )
                    for idx, op in enumerate(batch_openings)
                ]
                results = [f.result() for f in futs]

            wins = sum(r["cand_wins"] for r in results)
            losses = sum(r["cand_losses"] for r in results)
            draws = sum(r["draws"] for r in results)
            total_games = wins + draws + losses
            # Normalized score diff in [-1, +1]
            diff = (wins - losses) / max(1, total_games)

            for p in tuned_defs:
                name = p["name"]
                # Step proportional to parameter's natural step scale
                step_size = args.lr * p["step"] * ak_scale * diff / delta[name]
                theta[name] = min(max(theta[name] + step_size, float(p["min"])), float(p["max"]))

            rounded = {p["name"]: int(round(theta[p["name"]])) for p in tuned_defs}
            row = {
                "iter": k,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "diff": round(diff, 4),
                "theta": rounded,
            }
            hist_f.write(json.dumps(row) + "\n")
            hist_f.flush()
            print(
                f"  iter {k:3d}/{args.iterations}: plus vs minus W/D/L={wins}/{draws}/{losses} diff={diff:+.3f} "
                + " ".join(f"{n}={v}" for n, v in list(rounded.items())[:6]),
                flush=True,
            )

    best_params = {p["name"]: int(round(theta[p["name"]])) for p in tuned_defs}
    opt_flags = " ".join(f"--cand-opt {k}={v}" for k, v in best_params.items())
    validate_cmd = (
        f"python3 scripts/momoku_tune.py match --preset ltc --mode {args.mode} "
        f"--base {engine_bin} --cand {engine_bin} {opt_flags}"
    )
    if nnue and not args.no_nnue:
        validate_cmd += f" --nnue {nnue}"

    summary = {
        "schema": "momoku-spsa-v1",
        "git_rev": git_rev_short(),
        "engine": str(engine_bin),
        "nnue": str(nnue) if (nnue and not args.no_nnue) else None,
        "iterations": args.iterations,
        "pairs_per_iter": args.pairs_per_iter,
        "best_params": best_params,
        "validate_ltc_command": validate_cmd,
    }
    (out_dir / "best_params.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SPSA Complete ===")
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Maintainer Tools: Private Blind Book Generator & Authoritative PR Reviewer
# ---------------------------------------------------------------------------


def cmd_make_private_book(args: argparse.Namespace) -> int:
    engine_bin = Path(args.engine).resolve()
    nnue = Path(args.nnue).resolve() if args.nnue else find_default_nnue()
    out_path = Path(args.output).resolve()
    if REPO_ROOT in out_path.parents:
        raise ValueError(f"Private blind book must live OUTSIDE the git repo (got {out_path})")

    seen: set[Any] = set()
    for pub in (DEFAULT_STC_OPENINGS, DEFAULT_LTC_OPENINGS):
        if pub.is_file():
            data = json.loads(pub.read_text(encoding="utf-8"))
            for item in data["openings"]:
                coords = [tuple(map(int, m.split(","))) for m in item["moves"]]
                seen.add(d4_canonical_key(coords))

    rng = random.Random(args.seed)
    outer_ring = [(x, y) for x in range(1, 14) for y in range(1, 14) if max(abs(x - 7), abs(y - 7)) >= 3]
    candidates: list[list[tuple[int, int]]] = []
    cand_keys = set(seen)
    while len(candidates) < args.pool_size:
        ply = rng.choice([2, 3, 4, 5, 6])
        moves: list[tuple[int, int]] = []
        used: set[tuple[int, int]] = set()
        first = rng.choice(outer_ring) if rng.random() < 0.72 else (rng.randint(4, 10), rng.randint(4, 10))
        moves.append(first)
        used.add(first)
        for k in range(1, ply):
            if k % 2 == 1 and rng.random() < 0.5:
                nx, ny = rng.randint(4, 10), rng.randint(4, 10)
                if (nx, ny) not in used:
                    moves.append((nx, ny))
                    used.add((nx, ny))
                    continue
            ax, ay = rng.choice(moves)
            for _ in range(30):
                nx, ny = ax + rng.randint(-4, 4), ay + rng.randint(-4, 4)
                if 0 <= nx <= 14 and 0 <= ny <= 14 and (nx, ny) not in used:
                    moves.append((nx, ny))
                    used.add((nx, ny))
                    break
        if len(moves) != ply:
            continue
        key = d4_canonical_key(moves)
        if key in cand_keys:
            continue
        cand_keys.add(key)
        candidates.append(moves)

    def eval_batch(batch: list[list[tuple[int, int]]]) -> list[tuple[list[tuple[int, int]], int]]:
        eng = UciEngine(engine_bin, timeout=60.0)
        try:
            opts: dict[str, str | int] = {"Threads": 1, "Hash": 16}
            if nnue is not None:
                opts["NNUEFile"] = str(nnue)
            eng.configure(opts)
            kept: list[tuple[list[tuple[int, int]], int]] = []
            for mlist in batch:
                eng.send("ucinewgame")
                mstr = " ".join(f"{x},{y}" for x, y in mlist)
                eng.send(f"position startpos moves {mstr}")
                eng.send(f"go nodes {args.screen_nodes}")
                lines = eng.wait("bestmove ")
                score = None
                for ln in lines:
                    ws = ln.split()
                    if "cp" in ws:
                        score = int(ws[ws.index("cp") + 1])
                if score is not None and abs(score) <= args.max_abs_cp:
                    kept.append((mlist, score))
            return kept
        finally:
            eng.close()

    chunk_size = max(1, (len(candidates) + args.workers - 1) // args.workers)
    chunks = [candidates[i : i + chunk_size] for i in range(0, len(candidates), chunk_size)]
    balanced: list[tuple[list[tuple[int, int]], int]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(eval_batch, chunks):
            balanced.extend(res)

    if len(balanced) < args.count:
        raise RuntimeError(f"Only found {len(balanced)} balanced openings (< {args.count}); increase --pool-size")

    balanced.sort(key=lambda item: (abs(item[1]), item[0]))
    picked = balanced[: args.count]
    random.Random(args.seed + 1).shuffle(picked)

    items = [
        {
            "id": f"private-blind-{idx:03d}-{len(moves)}ply",
            "moves": [f"{x},{y}" for x, y in moves],
            "screen_score_cp": score,
            "source": "maintainer-private-blind-screen",
        }
        for idx, (moves, score) in enumerate(picked, 1)
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "momoku-opening-book-v1",
        "board_size": 15,
        "rule": "freestyle",
        "coordinate_system": "gomocup-zero-based",
        "description": "Maintainer-only private blind-test opening book (D4-disjoint from public STC and LTC books).",
        "count": len(items),
        "openings": items,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Generated private blind-test book: {out_path} ({len(items)} openings, sha256:{sha256_file(out_path)[:12]})")
    return 0


def _build_worktree(worktree: Path, preset: str, jobs: int, run_tests: bool, nnue: Path | None = None) -> Path:
    cmake = find_cmake()
    ctest = find_ctest(cmake)
    cfg_cmd = [cmake, "--preset", preset]
    if "nnue" in preset:
        rapfi_root = (REPO_ROOT.parent / "third_party" / "rapfi" / "Rapfi").resolve()
        if rapfi_root.is_dir():
            cfg_cmd.append(f"-DRAPFI_ROOT={rapfi_root}")
        if nnue is not None:
            cfg_cmd.append(f"-DMOMOKU_NNUE_TEST_WEIGHT={nnue}")
    subprocess.run(cfg_cmd, cwd=worktree, check=True)
    subprocess.run([cmake, "--build", "--preset", f"{preset}-build", "-j", str(jobs)], cwd=worktree, check=True)
    if run_tests:
        build_dir = worktree / "build" / "cmake" / preset
        ctest_cmd = [ctest, "--test-dir", str(build_dir), "--output-on-failure"]
        if platform.system() == "Windows":
            ctest_cmd.extend(["-C", "Release"])
        subprocess.run(ctest_cmd, cwd=worktree, check=True)
    search_root = (worktree / "build" / "nnue") if "nnue" in preset else (worktree / "build" / "release")
    pattern = "momok_*_nnue_release*" if "nnue" in preset else "momok_*_alpha_release*"
    cands = [
        p
        for p in search_root.rglob(pattern)
        if p.is_file() and not p.name.endswith((".pdb", ".lib", ".exp", ".so", ".dll"))
    ]
    if not cands:
        raise FileNotFoundError(f"Could not find built binary under {search_root}")
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def evaluate_review_verdict(
    guardrail_errors: list[str],
    bench_ab: dict[str, Any] | None,
    match_report: dict[str, Any] | None,
    min_perf_gain_pct: float = 1.5,
) -> tuple[str, str]:
    if guardrail_errors:
        return "BLOCKED_GUARDRAIL", "Guardrail violation(s) detected; do not merge."
    if match_report:
        status = match_report["sprt"]["status"]
        elo = match_report["sprt"]["elo"]
        llr = match_report["sprt"]["llr"]
        if status == "H1_ACCEPTED":
            return "APPROVE_SPRT_PASS", f"Authoritative Pentanomial SPRT PASSED (Elo {elo:+.2f}, LLR {llr:+.3f})."
        if status == "H0_REJECTED":
            return "REJECT_SPRT_FAIL", f"Authoritative Pentanomial SPRT FAILED (Elo {elo:+.2f}, LLR {llr:+.3f})."
        return "NEEDS_MANUAL_REVIEW", f"Authoritative SPRT INCONCLUSIVE (Elo {elo:+.2f}, LLR {llr:+.3f})."
    if bench_ab and bench_ab.get("non_functional_identical"):
        delta = float(bench_ab["median_delta_pct"])
        if delta >= min_perf_gain_pct:
            return "APPROVE_NFC_PERF", f"Identical bench signature (NFC) with {delta:+.2f}% median NPS gain."
        if delta <= -min_perf_gain_pct:
            return "REJECT_NFC_SLOWDOWN", f"Identical bench signature (NFC) but regressed speed by {delta:+.2f}%."
        return "NEEDS_MANUAL_REVIEW", f"Identical bench signature (NFC), speed delta {delta:+.2f}% (refactor/cleanup)."
    return "NEEDS_MANUAL_REVIEW", "No SPRT match was executed."


def cmd_review_pr(args: argparse.Namespace) -> int:
    import tempfile

    if not args.pr and not args.cand_ref and not (args.base_bin and args.cand_bin):
        raise ValueError("Provide --pr <NUM>, --cand-ref <REF>, or both --base-bin and --cand-bin")

    nnue = Path(args.nnue).resolve() if args.nnue else find_default_nnue()
    private_book = Path(args.openings).resolve() if args.openings else find_private_openings()
    book_used = private_book if private_book else DEFAULT_LTC_OPENINGS
    book_kind = "PRIVATE_BLIND" if private_book else "PUBLIC_LTC_FALLBACK"

    out_dir = Path(args.output).resolve() if args.output else Path(tempfile.mkdtemp(prefix="momoku-review-"))
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ref = args.base_ref
    cand_ref = args.cand_ref
    pr_meta: dict[str, Any] = {}

    if args.pr:
        pr_info = subprocess.check_output(
            ["gh", "pr", "view", str(args.pr), "--json", "number,title,author,baseRefName,headRefOid,url"],
            cwd=REPO_ROOT,
            text=True,
        )
        pr_meta = json.loads(pr_info)
        base_ref = args.base_ref or f"origin/{pr_meta['baseRefName']}"
        subprocess.run(["git", "fetch", "origin", pr_meta["baseRefName"], f"pull/{args.pr}/head"], cwd=REPO_ROOT, check=True)
        cand_ref = "FETCH_HEAD"
    else:
        base_ref = base_ref or "origin/master"

    # Guardrail diff audit
    changed_files: list[str] = []
    guardrail_errors: list[str] = []
    warnings: list[str] = []
    if cand_ref:
        base_sha = subprocess.check_output(["git", "rev-parse", base_ref], cwd=REPO_ROOT, text=True).strip()
        cand_sha = subprocess.check_output(["git", "rev-parse", cand_ref], cwd=REPO_ROOT, text=True).strip()
        changed_files = [
            f.strip()
            for f in subprocess.check_output(["git", "diff", "--name-only", f"{base_sha}..{cand_sha}"], cwd=REPO_ROOT, text=True).splitlines()
            if f.strip()
        ]
        if "VERSION" in changed_files:
            guardrail_errors.append("PR modifies VERSION.")
        for f in changed_files:
            if f.startswith("bench/openings/"):
                guardrail_errors.append(f"PR modifies frozen opening book: {f}")
            if f.startswith("tests/"):
                warnings.append(f"PR modifies test file (verify no assertions were weakened): {f}")
    else:
        base_sha = cand_sha = "prebuilt"

    wt_root = Path(tempfile.mkdtemp(prefix="momoku-wt-"))
    base_wt = wt_root / "base"
    cand_wt = wt_root / "cand"
    created_worktrees: list[Path] = []
    try:
        if args.base_bin and args.cand_bin:
            base_bin = Path(args.base_bin).resolve()
            cand_bin = Path(args.cand_bin).resolve()
            ctest_status = "SKIPPED (prebuilt binaries)"
        else:
            preset = args.preset or ("nnue-avx2" if platform.system() == "Windows" else "linux-nnue-avx2")
            print(f"[review-pr] Creating isolated worktrees: base={base_sha[:10]} cand={cand_sha[:10]}", flush=True)
            subprocess.run(["git", "worktree", "add", "--detach", str(base_wt), base_sha], cwd=REPO_ROOT, check=True)
            created_worktrees.append(base_wt)
            subprocess.run(["git", "worktree", "add", "--detach", str(cand_wt), cand_sha], cwd=REPO_ROOT, check=True)
            created_worktrees.append(cand_wt)

            print(f"[review-pr] Building baseline ({preset})...", flush=True)
            base_bin = _build_worktree(base_wt, preset, args.jobs, run_tests=False, nnue=nnue)
            print(f"[review-pr] Building & testing candidate ({preset})...", flush=True)
            cand_bin = _build_worktree(cand_wt, preset, args.jobs, run_tests=True, nnue=nnue)
            run_protocol_smoke(cand_bin, nnue if "nnue" in preset else None)
            ctest_status = "PASS (ctest + protocol_smoke)"

        # Paired A/B bench
        ab_json = out_dir / "bench_ab.json"
        ab_args = argparse.Namespace(
            base=str(base_bin),
            cand=str(cand_bin),
            rounds=args.bench_rounds,
            depth=args.bench_depth,
            nodes=None,
            nnue=str(nnue) if (nnue and not args.no_nnue) else None,
            cpu=args.cpu,
            output=str(ab_json),
        )
        cmd_bench_ab(ab_args)
        bench_ab = json.loads(ab_json.read_text(encoding="utf-8"))

        # Run authoritative Pentanomial SPRT unless pure NFC and --skip-nfc-match
        match_report = None
        if not (bench_ab["non_functional_identical"] and not args.force_match):
            match_dir = out_dir / "match"
            match_args = argparse.Namespace(
                base=str(base_bin),
                cand=str(cand_bin),
                preset=args.preset_match,
                mode=args.mode,
                nodes=args.nodes,
                movetime=args.movetime,
                elo0=args.elo0,
                elo1=args.elo1,
                alpha=0.05,
                beta=0.05,
                max_pairs=args.max_pairs,
                min_pairs=args.min_pairs,
                openings=str(book_used),
                nnue=str(nnue) if (nnue and not args.no_nnue) else None,
                no_nnue=args.no_nnue,
                hash_mb=args.hash_mb,
                workers=args.workers,
                watchdog=120.0,
                seed=args.seed,
                base_opt=args.base_opt,
                cand_opt=args.cand_opt,
                output=str(match_dir),
            )
            cmd_match(match_args)
            match_report = json.loads((match_dir / "report.json").read_text(encoding="utf-8"))
        elif bench_ab["non_functional_identical"]:
            print("[review-pr] Identical deterministic bench signature (NFC); skipping Elo match.", flush=True)

        verdict, reason = evaluate_review_verdict(guardrail_errors, bench_ab, match_report)

        lines = [
            f"## Maintainer Authoritative Review — `{verdict}`",
            "",
            f"- **Decision**: **{verdict}** — {reason}",
        ]
        if pr_meta:
            lines.append(f"- **PR**: #{pr_meta['number']} ({pr_meta['title']}) by `@{pr_meta['author']['login']}`")
        lines.extend(
            [
                f"- **Base / Cand SHA**: `{base_sha[:12]}` vs `{cand_sha[:12]}`",
                f"- **Verification Host**: `{platform.node()}` ({platform.system()}, {os.cpu_count()} logical CPUs)",
                f"- **Candidate Tests**: `{ctest_status}`",
                f"- **Opening Book**: `{book_used.name}` (`{book_kind}`, `sha256:{sha256_file(book_used)[:12]}`)",
                f"- **Paired Bench-AB ({bench_ab['rounds']} rounds, depth={bench_ab['depth']})**: "
                f"median `{bench_ab['median_delta_pct']:+.2f}%` "
                f"(base `{bench_ab['base_median_nps']:,}` vs cand `{bench_ab['cand_median_nps']:,}` NPS, "
                f"NFC identical: `{'YES' if bench_ab['non_functional_identical'] else 'NO'}`)",
            ]
        )
        if guardrail_errors:
            lines.append("- **Guardrail Errors**:")
            for e in guardrail_errors:
                lines.append(f"  - ❌ {e}")
        if warnings:
            lines.append("- **Review Warnings**:")
            for w in warnings:
                lines.append(f"  - ⚠️ {w}")
        if match_report:
            lines.append("")
            lines.append(render_pr_match_markdown(match_report).rstrip())

        review_md = "\n".join(lines) + "\n"
        (out_dir / "review.md").write_text(review_md, encoding="utf-8")
        (out_dir / "review.json").write_text(
            json.dumps(
                {
                    "schema": "momoku-maintainer-review-v1",
                    "verdict": verdict,
                    "reason": reason,
                    "pr": pr_meta,
                    "base_sha": base_sha,
                    "cand_sha": cand_sha,
                    "changed_files": changed_files,
                    "guardrail_errors": guardrail_errors,
                    "warnings": warnings,
                    "book_kind": book_kind,
                    "bench_ab": bench_ab,
                    "match": match_report,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\n" + review_md)
        print(f"Saved review artifacts to {out_dir}")

        if args.comment and args.pr:
            subprocess.run(
                ["gh", "pr", "comment", str(args.pr), "--body-file", str(out_dir / "review.md")],
                cwd=REPO_ROOT,
                check=True,
            )
            print(f"Posted review comment to PR #{args.pr}")

        return 0 if verdict.startswith("APPROVE") or verdict == "NEEDS_MANUAL_REVIEW" else 1
    finally:
        for wt in created_worktrees:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=REPO_ROOT, check=False)
        shutil.rmtree(wt_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# PR Guardrail Check & Stockfish-style PR Body Generator
# ---------------------------------------------------------------------------


def cmd_pr_check(args: argparse.Namespace) -> int:
    base_ref = args.base_ref
    diff_files = subprocess.check_output(
        ["git", "diff", "--name-only", base_ref], cwd=REPO_ROOT, text=True
    ).splitlines()
    diff_files = [f.strip() for f in diff_files if f.strip()]

    violations: list[str] = []
    if "VERSION" in diff_files and not args.allow_version:
        violations.append("VERSION was modified (normal tuning/feature PRs must not bump VERSION).")
    for f in diff_files:
        if f.startswith("bench/openings/") and not args.allow_openings:
            violations.append(f"Frozen opening book modified: {f} (PRs must not alter verification openings).")

    sections: list[str] = [
        "## Summary",
        args.summary or "_Describe the single, attributable change and hypothesis here._",
        "",
        f"- **Branch / Commit**: `{git_rev_short()}` (against `{base_ref}`)",
        f"- **Changed files**: `{', '.join(diff_files) if diff_files else '(none)'}`",
        "",
    ]

    if args.verify_report:
        vr = json.loads(Path(args.verify_report).read_text(encoding="utf-8"))
        sections.append("## Correctness & Bench")
        sections.append(f"- **Checks**: `{vr.get('checks')}`")
        if "bench_nnue" in vr:
            bn = vr["bench_nnue"]
            sections.append(f"- **NNUE Bench**: `nodes={bn['nodes']}`, `nps={bn['nps']:,}`, `sig={bn['signature']}` (`{bn['nnue_info']}`)")
        if "bench_classical" in vr:
            bc = vr["bench_classical"]
            sections.append(f"- **Classical Bench**: `nodes={bc['nodes']}`, `nps={bc['nps']:,}`, `sig={bc['signature']}`")
        sections.append("")

    if args.bench_ab_report:
        ab = json.loads(Path(args.bench_ab_report).read_text(encoding="utf-8"))
        sections.append("## Paired A/B Speedup Benchmark")
        sections.append(
            f"- **Median NPS delta**: `{ab['median_delta_pct']:+.2f}%` "
            f"(base `{ab['base_median_nps']:,}` vs cand `{ab['cand_median_nps']:,}`, "
            f"range `[{ab['min_delta_pct']:+.2f}%, {ab['max_delta_pct']:+.2f}%]` over {ab['rounds']} alternating rounds)"
        )
        sections.append(
            f"- **Non-functional identical bench**: `{'YES' if ab['non_functional_identical'] else 'NO'}` "
            f"(base `{ab['base_signature']}` vs cand `{ab['cand_signature']}`)"
        )
        sections.append("")

    for label, path in (("STC", args.stc_report), ("LTC", args.ltc_report)):
        if path:
            mr = json.loads(Path(path).read_text(encoding="utf-8"))
            sections.append(render_pr_match_markdown(mr).rstrip())
            sections.append("")

    body = "\n".join(sections) + "\n"
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(body, encoding="utf-8")
        print(f"Wrote PR body to {out_path}")
    else:
        print(body)

    if violations:
        print("PR GUARDRAIL VIOLATIONS:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("verify", help="Build, run unit/NNUE tests, protocol smoke, bench, and optional ASan")
    pv.add_argument("--preset", help="CMake configure preset (auto-detected if omitted)")
    pv.add_argument("--nnue", help="Path to Rapfi Mix9SVQ weight file")
    pv.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    pv.add_argument("--bench-depth", type=int, default=12)
    pv.add_argument("--asan", action="store_true", help="Also build & test linux-asan (ASan+UBSan)")
    pv.add_argument("--skip-format", action="store_true")
    pv.add_argument("--strict-format", action="store_true")
    pv.add_argument("--output", help="Write JSON verify report to path")
    pv.set_defaults(func=cmd_verify)

    pb = sub.add_parser("bench", help="Run Stockfish-style deterministic builtin bench")
    pb.add_argument("--engine", required=True)
    pb.add_argument("--depth", type=int, default=12)
    pb.add_argument("--nodes", type=int, default=None)
    pb.add_argument("--nnue", default=None)
    pb.add_argument("--cpu", type=int, default=None)
    pb.set_defaults(func=cmd_bench)

    pab = sub.add_parser("bench-ab", help="Alternating paired A/B NPS benchmark")
    pab.add_argument("--base", required=True)
    pab.add_argument("--cand", required=True)
    pab.add_argument("--rounds", type=int, default=9)
    pab.add_argument("--depth", type=int, default=14)
    pab.add_argument("--nodes", type=int, default=None)
    pab.add_argument("--nnue", default=None)
    pab.add_argument("--cpu", type=int, default=None)
    pab.add_argument("--output", default=None)
    pab.set_defaults(func=cmd_bench_ab)

    pm = sub.add_parser("match", help="Run parallel color-swapped Pentanomial SPRT match")
    pm.add_argument("--base", required=True, help="Baseline engine binary")
    pm.add_argument("--cand", default=None, help="Candidate engine binary (defaults to --base for option-only tests)")
    pm.add_argument("--preset", choices=sorted(PRESETS.keys()), default="stc")
    pm.add_argument("--mode", choices=("nodes", "movetime"), default="nodes")
    pm.add_argument("--nodes", type=int, default=None)
    pm.add_argument("--movetime", type=int, default=None)
    pm.add_argument("--elo0", type=float, default=None)
    pm.add_argument("--elo1", type=float, default=None)
    pm.add_argument("--alpha", type=float, default=None)
    pm.add_argument("--beta", type=float, default=None)
    pm.add_argument("--max-pairs", type=int, default=None)
    pm.add_argument("--min-pairs", type=int, default=12, help="Minimum pairs before SPRT early stopping")
    pm.add_argument("--openings", default=None)
    pm.add_argument("--nnue", default=None)
    pm.add_argument("--no-nnue", action="store_true", help="Disable NNUE even if default weight exists")
    pm.add_argument("--hash-mb", type=int, default=32)
    pm.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2)))
    pm.add_argument("--watchdog", type=float, default=120.0)
    pm.add_argument("--seed", type=int, default=20261130)
    pm.add_argument("--base-opt", action="append", help="Extra UCI option for base (KEY=VALUE)")
    pm.add_argument("--cand-opt", action="append", help="Extra UCI option for candidate (KEY=VALUE)")
    pm.add_argument("--output", default=None, help="Directory to save report.json, games.jsonl, pr_report.md")
    pm.set_defaults(func=cmd_match)

    ps = sub.add_parser("spsa", help="Run SPSA parameter tuning on STC opening book")
    ps.add_argument("--engine", required=True)
    ps.add_argument("--nnue", default=None)
    ps.add_argument("--no-nnue", action="store_true")
    ps.add_argument("--openings", default=None)
    ps.add_argument("--params", default=None, help="Comma-separated parameter names to tune")
    ps.add_argument("--category", default=None, help="Comma-separated categories: nnue,pruning,ordering,aspiration")
    ps.add_argument("--fixed-opt", action="append", help="Fixed UCI options (KEY=VALUE)")
    ps.add_argument("--mode", choices=("nodes", "movetime"), default="nodes")
    ps.add_argument("--nodes", type=int, default=8_000)
    ps.add_argument("--movetime", type=int, default=80)
    ps.add_argument("--iterations", type=int, default=40)
    ps.add_argument("--pairs-per-iter", type=int, default=8)
    ps.add_argument("--lr", type=float, default=1.0, help="SPSA learning rate multiplier")
    ps.add_argument("--hash-mb", type=int, default=16)
    ps.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2)))
    ps.add_argument("--watchdog", type=float, default=120.0)
    ps.add_argument("--seed", type=int, default=20261130)
    ps.add_argument("--output", required=True)
    ps.set_defaults(func=cmd_spsa)

    pp = sub.add_parser("pr-check", help="Check PR guardrails and generate Stockfish-style PR body")
    pp.add_argument("--base-ref", default="origin/master")
    pp.add_argument("--summary", default=None)
    pp.add_argument("--verify-report", default=None)
    pp.add_argument("--bench-ab-report", default=None)
    pp.add_argument("--stc-report", default=None)
    pp.add_argument("--ltc-report", default=None)
    pp.add_argument("--output", default=None)
    pp.add_argument("--allow-version", action="store_true")
    pp.add_argument("--allow-openings", action="store_true")
    pp.set_defaults(func=cmd_pr_check)

    pmb = sub.add_parser("make-private-book", help="Generate maintainer-only private blind-test opening book outside repo")
    pmb.add_argument("--engine", required=True)
    pmb.add_argument("--nnue", default=None)
    pmb.add_argument("--output", default=str(DEFAULT_PRIVATE_OPENINGS))
    pmb.add_argument("--count", type=int, default=256)
    pmb.add_argument("--pool-size", type=int, default=12000)
    pmb.add_argument("--screen-nodes", type=int, default=4000)
    pmb.add_argument("--max-abs-cp", type=int, default=60)
    pmb.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 8)))
    pmb.add_argument("--seed", type=int, default=20261201)
    pmb.set_defaults(func=cmd_make_private_book)

    pr = sub.add_parser("review-pr", help="Maintainer authoritative PR review using isolated worktrees and private blind book")
    pr.add_argument("--pr", type=int, default=None, help="GitHub PR number (fetched via gh + git)")
    pr.add_argument("--base-ref", default=None, help="Base git ref (defaults to PR base or origin/master)")
    pr.add_argument("--cand-ref", default=None, help="Candidate git ref (alternative to --pr)")
    pr.add_argument("--base-bin", default=None, help="Prebuilt baseline binary (skips worktree build)")
    pr.add_argument("--cand-bin", default=None, help="Prebuilt candidate binary (skips worktree build)")
    pr.add_argument("--preset", default=None, help="CMake build preset (default: linux-nnue-avx2 / nnue-avx2)")
    pr.add_argument("--preset-match", choices=sorted(PRESETS.keys()), default="ltc")
    pr.add_argument("--mode", choices=("nodes", "movetime"), default="movetime")
    pr.add_argument("--nodes", type=int, default=None)
    pr.add_argument("--movetime", type=int, default=None)
    pr.add_argument("--elo0", type=float, default=None)
    pr.add_argument("--elo1", type=float, default=None)
    pr.add_argument("--max-pairs", type=int, default=None)
    pr.add_argument("--min-pairs", type=int, default=16)
    pr.add_argument("--openings", default=None, help="Private blind book path (auto-detects MOMOKU_PRIVATE_OPENINGS)")
    pr.add_argument("--nnue", default=None)
    pr.add_argument("--no-nnue", action="store_true")
    pr.add_argument("--hash-mb", type=int, default=32)
    pr.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    pr.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2)))
    pr.add_argument("--bench-rounds", type=int, default=7)
    pr.add_argument("--bench-depth", type=int, default=12)
    pr.add_argument("--cpu", type=int, default=None)
    pr.add_argument("--seed", type=int, default=20261201)
    pr.add_argument("--base-opt", action="append")
    pr.add_argument("--cand-opt", action="append")
    pr.add_argument("--force-match", action="store_true", help="Run SPRT match even if bench signature is identical")
    pr.add_argument("--comment", action="store_true", help="Post review.md directly to GitHub PR via gh pr comment")
    pr.add_argument("--output", default=None)
    pr.set_defaults(func=cmd_review_pr)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
