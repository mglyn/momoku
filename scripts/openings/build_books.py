#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
#
# Copyright (C) 2024-2026 Momoku contributors
#
# This file is part of Momoku.
"""Build Momoku's frozen 15x15 freestyle opening books from public balanced positions.

Candidate sources (all recorded per opening in the output books):
  gomocup      Official Gomocup tournament openings (freestyle15 / freestyle20 that fit on 15x15 /
               standard / renju sets, 2016-2025), curated by the organisers to be playable.
  swap1        Swap1 ("一手交换") single-stone balance points: the three published points from the
               2021 Peking Union Medical College Hospital rules plus a full scan of every first move.
  dadian       The 26 standard 3-stone openings (13 direct + 13 indirect) followed by White's best
               4th moves and Black's balanced 5th-move "打点" offers found by Rapfi YXBALANCEONE.
  rapfi29      Rapfi Mix9SVQ deep-search balanced set from momolab (4M / 16M nodes).
  opengen      Rapfi `opengen` balanced random openings (Gomocup swap-style generator), used only to
               fill the books after the curated sources are exhausted.

Every candidate is re-verified with Rapfi Mix9SVQ at two node budgets and must stay inside the
balance window at both, with limited drift. Openings are D4-deduplicated (colour-aware, move-order
independent) and split into STC (tuning), LTC (held-out) and a private maintainer book with the
same source mix in each. Scores are reused only for matching verifier inputs and node budgets.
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

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import momoku_tune as _mt  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "bench" / "openings" / "sources"
DEFAULT_RAPFI = REPO.parent / "third_party" / "rapfi" / "build" / "nps-avx2" / "pbrain-rapfi"
DEFAULT_RAPFI_DIR = REPO.parent / ".local" / "rapfi-run"  # holds config.toml + the Mix9SVQ weight
N = 15
CENTER = 7
MOVE_RE = re.compile(r"^(\d+),(\d+)$")
EVAL_RE = re.compile(r"Eval (-?\d+)")
MATE_THRESHOLD = 20000
SUPPORTED_RULES = ("freestyle", "standard", "renju")
RULE_TO_RAPFI_ID = {"freestyle": 0, "standard": 1, "renju": 4}

Moves = list[tuple[int, int]]


def normalize_rule(rule: str | None) -> str:
    val = "freestyle" if rule is None else str(rule).strip().lower()
    if val not in SUPPORTED_RULES:
        raise ValueError(f"unsupported rule {rule!r}; expected one of: {', '.join(SUPPORTED_RULES)}")
    return val


def canonical(moves: Moves) -> tuple:
    """D4 equivalence of coloured occupancy, independent of same-colour move order."""
    variants = []
    for mirror in range(2):
        for turns in range(4):
            stones = []
            for i, (x, y) in enumerate(moves):
                if mirror:
                    x = N - 1 - x
                for _ in range(turns):
                    x, y = N - 1 - y, x
                stones.append((i % 2, x, y))
            variants.append(tuple(sorted(stones)))
    return (len(moves), min(variants))


def has_win(moves: Moves, rule: str = "freestyle") -> bool:
    eff_rule = normalize_rule(rule)
    owner: dict[tuple[int, int], int] = {}
    for i, (x, y) in enumerate(moves):
        color = i % 2
        owner[(x, y)] = color
        if _mt._forms_win(owner, x, y, color, eff_rule):
            return True
    return False


def has_five(moves: Moves) -> bool:
    return has_win(moves, "freestyle")


def valid(moves: Moves, rule: str = "freestyle") -> bool:
    eff_rule = normalize_rule(rule)
    if not (0 < len(moves) < N * N and len(set(moves)) == len(moves) and all(0 <= x < N and 0 <= y < N for x, y in moves)):
        return False
    owner: dict[tuple[int, int], int] = {}
    for i, (x, y) in enumerate(moves):
        color = i % 2
        if eff_rule == "renju" and color == 0 and _mt.is_renju_forbidden(owner, x, y):
            return False
        owner[(x, y)] = color
        if _mt._forms_win(owner, x, y, color, eff_rule):
            return False
    if eff_rule == "renju" and len(moves) % 2 == 0 and not _mt.has_renju_black_legal_move(owner):
        return False
    return True


# ---------------------------------------------------------------------------
# Rapfi driver (Gomocup protocol + Yixin extensions)
# ---------------------------------------------------------------------------


class Rapfi:
    def __init__(self, exe: Path, workdir: Path, rule: str = "freestyle"):
        self.rule = normalize_rule(rule)
        self.p = subprocess.Popen(
            [str(exe), "--config", str(workdir / "config.toml")],
            cwd=workdir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.send("START 15")
        self._until(lambda ln: ln == "OK")
        rapfi_rule = RULE_TO_RAPFI_ID[self.rule]
        for cmd in (
            f"INFO rule {rapfi_rule}",
            "INFO THREAD_NUM 1",
            "INFO timeout_turn 0",
            "INFO timeout_match 0",
            "INFO max_memory 268435456",
        ):
            self.send(cmd)

    def _read(self) -> None:
        assert self.p.stdout is not None
        for line in self.p.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def send(self, cmd: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def _until(self, pred, timeout: float = 900.0) -> list[str]:
        out, deadline = [], time.monotonic() + timeout
        while True:
            ln = self.lines.get(timeout=max(1.0, deadline - time.monotonic()))
            if ln is None:
                raise RuntimeError("rapfi exited")
            upper = ln.upper()
            if upper.startswith("ERROR") or upper.startswith("UNKNOWN"):
                raise RuntimeError(f"rapfi protocol error ({self.rule}): {ln}")
            out.append(ln)
            if pred(ln):
                return out
            if time.monotonic() > deadline:
                raise TimeoutError("rapfi timed out")

    def _board(self, head: str, moves: Moves) -> None:
        side = len(moves) % 2  # 0 = black to move
        self.send(head)
        for i, (x, y) in enumerate(moves):
            self.send(f"{x},{y},{1 if i % 2 == side else 2}")
        self.send("DONE")

    def _prepare(self, nodes: int, block: Moves) -> None:
        self.send("YXHASHCLEAR")
        self.send(f"INFO max_node {nodes}")
        self.send("YXBLOCKRESET")
        if block:
            self.send("YXBLOCK")
            for x, y in block:
                self.send(f"{x},{y}")
            self.send("DONE")

    def search(self, moves: Moves, nodes: int, block: Moves | None = None) -> tuple[int, tuple[int, int]]:
        """Returns (eval from Black's point of view, best move)."""
        self._prepare(nodes, block or [])
        self._board("BOARD", moves)
        out = self._until(lambda ln: MOVE_RE.match(ln) is not None)
        evals = [int(m.group(1)) for ln in out if ln.startswith("MESSAGE") and (m := EVAL_RE.search(ln))]
        best = tuple(map(int, out[-1].split(",")))
        if not evals:  # immediate tactical answer (e.g. forced five) - treat as decisive
            value = 30000
        else:
            value = evals[-1]
        return (value if len(moves) % 2 == 0 else -value), best

    def balance_one(self, moves: Moves, nodes: int, block: Moves | None = None) -> tuple[int, int]:
        self._prepare(nodes, block or [])
        self._board("YXBOARD", moves)
        self.send("YXBALANCEONE 0")
        out = self._until(lambda ln: MOVE_RE.match(ln) is not None)
        return tuple(map(int, out[-1].split(",")))

    def close(self) -> None:
        try:
            self.send("END")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


class RapfiPool:
    def __init__(self, exe: Path, workdir: Path, size: int, rule: str = "freestyle"):
        self.engines: queue.Queue[Rapfi] = queue.Queue()
        for _ in range(size):
            self.engines.put(Rapfi(exe, workdir, rule=rule))
        self.size = size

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


# ---------------------------------------------------------------------------
# Candidate sources
# ---------------------------------------------------------------------------


def gomocup_candidates(max_stones: int, rule: str = "freestyle") -> list[dict[str, Any]]:
    eff_rule = normalize_rule(rule)
    out = []
    for path in sorted((SRC / "gomocup").glob("*.txt")):
        year, kind = path.stem.split("_openings_")
        src_board = 20 if kind == "freestyle20" or (kind == "freestyle" and int(year) <= 2021) else 15
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            nums = [int(t) for t in re.findall(r"-?\d+", line)]
            if len(nums) < 2 or len(nums) % 2:
                continue
            moves = [(CENTER + nums[i], CENTER + nums[i + 1]) for i in range(0, len(nums), 2)]
            if len(moves) > max_stones or not valid(moves, eff_rule):
                continue
            out.append(
                {
                    "moves": moves,
                    "category": "gomocup",
                    "source": f"gomocup-{year}-{kind}#{idx}",
                    "note": f"Gomocup {year} {kind} opening #{idx}" + (" (20x20 set, fits 15x15)" if src_board == 20 else ""),
                }
            )
    return out


def json_candidates(name: str, category: str, rule: str = "freestyle") -> list[dict[str, Any]]:
    eff_rule = normalize_rule(rule)
    data = json.loads((SRC / name).read_text(encoding="utf-8"))
    out = []
    for item in data["openings"]:
        moves = [tuple(map(int, m.split(","))) for m in item["moves"]]
        if valid(moves, eff_rule):
            out.append({"moves": moves, "category": category, "source": f"{data['id']}:{item['id']}", "note": item.get("name", "")})
    return out


def swap1_scan_candidates() -> list[dict[str, Any]]:
    """Every first move (D4-unique) as a Swap1 single-stone offer."""
    seen, out = set(), []
    for x in range(N):
        for y in range(N):
            key = canonical([(x, y)])
            if key in seen:
                continue
            seen.add(key)
            out.append({"moves": [(x, y)], "category": "swap1", "source": f"swap1-scan:{x},{y}", "note": "Swap1 single-stone offer"})
    return out


def standard_26_openings() -> list[Moves]:
    """The 26 renju standard openings: black centre, white direct/indirect, 3rd stone in the 5x5."""
    seen, out = set(), []
    for white in ((CENTER, CENTER - 1), (CENTER + 1, CENTER - 1)):
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                third = (CENTER + dx, CENTER + dy)
                if third in ((CENTER, CENTER), white):
                    continue
                moves = [(CENTER, CENTER), white, third]
                key = canonical(moves)
                if key not in seen:
                    seen.add(key)
                    out.append(moves)
    assert len(out) == 26, len(out)
    return out


def dadian_candidates(pool: RapfiPool, nodes: int, fourth_k: int, dots: int) -> list[dict[str, Any]]:
    openings = standard_26_openings()

    def expand(eng: Rapfi, three: Moves) -> list[dict[str, Any]]:
        res, fourths = [], []
        for _ in range(fourth_k):
            _, mv = eng.search(three, nodes, block=fourths)
            fourths.append(mv)
        for j, w4 in enumerate(fourths, 1):
            four = three + [w4]
            offered: Moves = []
            for _ in range(dots):
                b5 = eng.balance_one(four, nodes, block=offered)
                if b5 in four or b5 in offered:
                    break
                offered.append(b5)
                res.append(
                    {
                        "moves": four + [b5],
                        "category": "dadian",
                        "source": f"std26:{'-'.join(f'{x},{y}' for x, y in three)}|w4#{j}|dot#{len(offered)}",
                        "note": "26-opening + White best 4th + Black balanced 5th-move dot",
                    }
                )
        return res

    return [c for group in pool.run(expand, openings, "dadian") for c in group]


def opengen_candidates(
    exe: Path,
    workdir: Path,
    count: int,
    workers: int,
    nodes: int,
    balance_window: int = 50,
    rule: str = "freestyle",
) -> list[dict[str, Any]]:
    eff_rule = normalize_rule(rule)
    if count <= 0:
        return []
    # Stratified ply bands so books cover early layout, midgame entry, and deep sharp positions.
    bands = [
        (3, 5, int(round(count * 0.35))),
        (6, 8, int(round(count * 0.50))),
    ]
    bands.append((9, 10, max(0, count - sum(n for _, _, n in bands))))

    # Split each band into independent 1-thread tasks so multi-core hosts scale linearly.
    tasks: list[tuple[int, int, int, int]] = []
    batch_id = 0
    for min_m, max_m, band_count in bands:
        if band_count <= 0:
            continue
        n_shards = max(1, min(workers, (band_count + 24) // 25))
        base, rem = divmod(band_count, n_shards)
        for s in range(n_shards):
            n = base + (1 if s < rem else 0)
            if n > 0:
                batch_id += 1
                tasks.append((batch_id, min_m, max_m, n))

    def run_shard(task: tuple[int, int, int, int]) -> list[dict[str, Any]]:
        bid, min_m, max_m, n = task
        out_file = workdir / f"opengen_{eff_rule}_b{bid}_{min_m}_{max_m}.txt"
        out_file.unlink(missing_ok=True)
        cmd = [
            str(exe), "--mode", "opengen", "--config", str(workdir / "config.toml"),
            "-n", str(n), "-o", str(out_file), "--rule", eff_rule, "--boardsize", "15",
            "--thread", "1", "--hashsize", "64", "--min-move", str(min_m), "--max-move", str(max_m),
            "--balance1-node", str(nodes), "--balance2-node", str(nodes * 2),
            "--balance-window", str(balance_window), "-q",
        ]
        subprocess.run(cmd, cwd=workdir, check=True, capture_output=True, text=True)
        items = []
        for idx, line in enumerate(out_file.read_text(encoding="utf-8").splitlines(), 1):
            coords = re.findall(r"([a-o])(\d{1,2})", line.strip())
            moves = [(ord(c) - ord("a"), int(r) - 1) for c, r in coords]
            if valid(moves, eff_rule):
                items.append(
                    {
                        "moves": moves,
                        "category": "opengen",
                        "source": f"rapfi-opengen-{eff_rule}-{min_m}to{max_m}#b{bid}-{idx}",
                        "note": f"Rapfi balanced random {eff_rule} opening ({min_m}-{max_m} ply)",
                    }
                )
        out_file.unlink(missing_ok=True)
        return items

    t0 = time.monotonic()
    out: list[dict[str, Any]] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(run_shard, tasks):
            out.extend(res)
            done += 1
            if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                print(f"  [opengen] {done}/{len(tasks)} shards -> {len(out)} openings ({time.monotonic() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Verification & book assembly
# ---------------------------------------------------------------------------


def verify(pool: RapfiPool, cands: list[dict[str, Any]], n1: int, n2: int, window: int, drift: int) -> list[dict[str, Any]]:
    def check(eng: Rapfi, cand):
        e1, _ = eng.search(cand["moves"], n1)
        if abs(e1) > window + drift:
            return {**cand, "eval": [e1, None], "ok": False}
        e2, _ = eng.search(cand["moves"], n2)
        ok = abs(e1) <= window and abs(e2) <= window and abs(e1 - e2) <= drift and max(abs(e1), abs(e2)) < MATE_THRESHOLD
        return {**cand, "eval": [e1, e2], "ok": ok}

    return pool.run(check, cands, "verify")


def _ply_band(moves: Moves) -> str:
    n = len(moves)
    if n <= 5:
        return "short"
    if n <= 8:
        return "mid"
    return "deep"


def assemble(
    verified: list[dict[str, Any]],
    sizes: dict[str, int],
    seed: int,
    locked: dict[str, list[dict[str, Any]]] | None = None,
    forbidden: dict[str, set[tuple]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    active = [name for name, sz in sizes.items() if sz > 0]
    books: dict[str, list[dict[str, Any]]] = {name: [] for name in sizes}
    used_keys: set[tuple] = set()
    forbidden = forbidden or {}

    other_rule_forbidden = forbidden.get("other_rule", set())
    if locked:
        for name in active:
            for item in locked.get(name, []):
                if len(books[name]) >= sizes[name]:
                    break
                key = canonical(item["moves"])
                if key in other_rule_forbidden:
                    raise ValueError(
                        f"locked {name} opening {item.get('moves')} overlaps another rule's opening book under D4 symmetry"
                    )
                if key not in used_keys:
                    used_keys.add(key)
                    books[name].append(item)

    pool_by_stratum: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for c in verified:
        key = canonical(c["moves"])
        if key in used_keys:
            continue
        # Exclude any key that was previously assigned to a specific book (prevents LTC->STC leakage).
        if any(key in s for s in forbidden.values()):
            continue
        stratum = (c["category"], _ply_band(c["moves"]), 1 if c["eval"][1] >= 0 else -1)
        pool_by_stratum.setdefault(stratum, []).append(c)

    for lst in pool_by_stratum.values():
        lst.sort(key=lambda c: (abs(c["eval"][1]), c["source"]))
        rng.shuffle(lst)

    def deal_stratum(items: list[dict[str, Any]], count_fn) -> None:
        # Equalize the final per-stratum share across books (accounting for locked items)
        # while interleaving +e2 / -e2 so each book stays zero-centered.
        stratum_counts = {n: sum(1 for x in books[n] if count_fn(x)) for n in active}
        for c in items:
            eligible = [n for n in active if len(books[n]) < sizes[n]]
            if not eligible:
                break
            chosen = min(
                eligible,
                key=lambda n: (stratum_counts[n] / sizes[n], len(books[n]) / sizes[n], active.index(n)),
            )
            books[chosen].append(c)
            stratum_counts[chosen] += 1

    # Curated categories first: equalize final category share across STC/LTC.
    for cat in ("gomocup", "swap1", "rapfi29", "dadian"):
        strata = sorted(k for k in pool_by_stratum if k[0] == cat)
        queues = [pool_by_stratum[k] for k in strata]
        interleaved: list[dict[str, Any]] = []
        while any(queues):
            for q in queues:
                if q:
                    interleaved.append(q.pop())
        deal_stratum(interleaved, lambda x, cat=cat: x["category"] == cat)

    # Opengen filler: equalize each ply band's final share across STC/LTC (deep -> mid -> short
    # so rarer deep/mid openings are balanced first, then short fills any remainder).
    for band in ("deep", "mid", "short"):
        strata = sorted(k for k in pool_by_stratum if k[0] == "opengen" and k[1] == band)
        queues = [pool_by_stratum[k] for k in strata]
        interleaved = []
        while any(queues):
            for q in queues:
                if q:
                    interleaved.append(q.pop())
        deal_stratum(interleaved, lambda x, band=band: _ply_band(x["moves"]) == band)

    for name in active:
        rng.shuffle(books[name])
    return books


def write_book(
    path: Path,
    name: str,
    items: list[dict[str, Any]],
    description: str,
    meta: dict[str, Any],
    rule: str = "freestyle",
    eval_key: str = "rapfi_eval",
) -> None:
    eff_rule = normalize_rule(rule)
    width = 4 if len(items) >= 1000 else 3
    openings = []
    for i, c in enumerate(items, 1):
        mv = [tuple(m) for m in c["moves"]]
        if not valid(mv, rule=eff_rule):
            raise ValueError(
                f"refusing to write invalid/terminal {eff_rule} opening #{i} ({c.get('source', '')}): {mv}"
            )
        openings.append(
            {
                "id": f"{name}-{i:0{width}d}-{c['category']}-{len(mv)}ply",
                "moves": [f"{x},{y}" for x, y in mv],
                "category": c["category"],
                "source": c["source"],
                eval_key: c["eval"],
            }
        )
    counts: dict[str, int] = {}
    for c in items:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    book = {
        "schema": "momoku-opening-book-v2",
        "board_size": 15,
        "rule": eff_rule,
        "coordinate_system": "gomocup-zero-based",
        "description": description,
        "count": len(openings),
        "composition": counts,
        "verification": meta,
        "openings": openings,
    }
    path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verifier_identity(exe: Path, workdir: Path) -> dict[str, Any] | None:
    """Identify the executable, external config and model files actually available to Rapfi."""
    if tomllib is None:
        return None
    config = (workdir / "config.toml").read_bytes()
    try:
        model = tomllib.loads(config.decode("utf-8-sig")).get("model", {})
    except ValueError:
        return None  # Rapfi can still run, but its external dependencies cannot be identified.

    names = [model.get("binary_file")]
    for entry in model.get("evaluator", {}).get("weights", []):
        names.extend(entry.get(key) for key in ("weight_file", "weight_file_black", "weight_file_white"))

    # Rapfi checks its working/config directory before the executable directory.
    # A missing optional weight may become available on a later run.
    model_hashes = []
    for name in sorted({name for name in names if name}):
        path = workdir / name
        if not path.exists():
            path = exe.parent / name
        model_hashes.append(file_sha256(path) if path.is_file() else None)
    return {
        "executable_sha256": file_sha256(exe),
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "model_sha256": model_hashes,
    }


def verification_matches(
    book_meta: dict[str, Any] | None,
    verifier: dict[str, Any] | None,
    nodes: list[int],
    rule: str = "freestyle",
) -> bool:
    eff_rule = normalize_rule(rule)
    return (
        verifier is not None
        and isinstance(book_meta, dict)
        and book_meta.get("verifier") == verifier
        and book_meta.get("nodes") == nodes
        and str(book_meta.get("rule") or "freestyle").strip().lower() == eff_rule
    )


def eval_passes(ev: list[int | None] | None, window: int, drift: int) -> bool:
    return (
        bool(ev)
        and len(ev) == 2
        and ev[0] is not None
        and ev[1] is not None
        and abs(ev[0]) <= window
        and abs(ev[1]) <= window
        and abs(ev[0] - ev[1]) <= drift
        and max(abs(ev[0]), abs(ev[1])) < MATE_THRESHOLD
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=SUPPORTED_RULES, default="freestyle", help="Game rule (freestyle, standard, or renju)")
    ap.add_argument("--rapfi", type=Path, default=DEFAULT_RAPFI)
    ap.add_argument("--rapfi-dir", type=Path, default=DEFAULT_RAPFI_DIR)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--work", type=Path, default=Path("/tmp/momoku-openings"), help="Cache directory for candidates/verification")
    ap.add_argument("--max-stones", type=int, default=10)
    ap.add_argument("--gen-nodes", type=int, default=1_000_000)
    ap.add_argument("--nodes1", type=int, default=1_000_000)
    ap.add_argument("--nodes2", type=int, default=4_000_000)
    ap.add_argument("--window", type=int, default=60, help="Rapfi eval window (~47-53%% winrate in Mix9SVQ)")
    ap.add_argument("--drift", type=int, default=45)
    ap.add_argument("--dadian-fourth", type=int, default=8, help="Best 4th moves per standard 26 opening")
    ap.add_argument("--dadian-dots", type=int, default=10, help="Balanced 5th-move dots per 4-ply position")
    ap.add_argument("--opengen", type=int, default=6000)
    ap.add_argument("--stc", type=int, default=2048)
    ap.add_argument("--ltc", type=int, default=1024)
    ap.add_argument("--private", type=int, default=0)
    ap.add_argument("--preserve-existing", action="store_true", default=True, help="Keep passing existing STC/LTC openings in their original book to prevent leakage")
    ap.add_argument("--no-preserve-existing", dest="preserve_existing", action="store_false")
    ap.add_argument("--private-out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    rule = normalize_rule(args.rule)
    if args.private_out is None:
        args.private_out = (
            REPO.parent
            / "data"
            / "momoku-private"
            / ("blind_review_256.json" if rule == "freestyle" else f"blind_review_{rule}_256.json")
        )
    args.rapfi_dir = args.rapfi_dir.resolve()
    executable = args.rapfi_dir / args.rapfi
    if args.rapfi.parent == Path(".") or not executable.is_file():
        executable = Path(shutil.which(str(args.rapfi)) or executable)
    args.rapfi = executable.resolve()
    args.work.mkdir(parents=True, exist_ok=True)

    cache_tag = "" if rule == "freestyle" else f"{rule}_"
    cand_path = args.work / f"candidates{'' if rule == 'freestyle' else f'_{rule}'}.json"
    ver_path = args.work / f"verified_{cache_tag}{args.nodes1}_{args.nodes2}.json"
    expected_nodes = [args.nodes1, args.nodes2]
    verifier = verifier_identity(args.rapfi, args.rapfi_dir)
    if verifier is None:
        print("[verify] Cannot fingerprint the TOML model configuration; scores will be recomputed.", flush=True)
    ver_meta = {"engine": "Rapfi, 1 thread", "rule": rule, "nodes": expected_nodes, "verifier": verifier}

    # Load any previously verified results for the exact same node budgets so reruns are incremental.
    cache: dict[tuple, list[int | None]] = {}
    if ver_path.exists():
        raw_ver = json.loads(ver_path.read_text(encoding="utf-8"))
        if isinstance(raw_ver, dict) and verification_matches(raw_ver.get("verification"), verifier, expected_nodes, rule=rule):
            for prev in raw_ver["results"]:
                mv = [tuple(m) for m in prev["moves"]]
                cache[canonical(mv)] = prev["eval"]

    # Lock existing STC/LTC book memberships so historical LTC openings can never leak into STC.
    # Reuse stored rapfi_eval scores ONLY when the existing book's engine/weight and node budgets match;
    # otherwise keep membership locked but re-evaluate under the newly requested budgets.
    out_dir = REPO / "bench" / "openings"
    stc_book_path = out_dir / ("stc_tune_256.json" if rule == "freestyle" else f"stc_{rule}_256.json")
    ltc_book_path = out_dir / ("ltc_validate_256.json" if rule == "freestyle" else f"ltc_{rule}_256.json")
    preserved: dict[str, list[dict[str, Any]]] = {"stc": [], "ltc": [], "private": []}
    forbidden: dict[str, set[tuple]] = {"stc": set(), "ltc": set(), "private": set(), "other_rule": set()}

    # Exclude all existing openings from OTHER rules so cross-rule STC/LTC books stay D4-disjoint
    # and match momoku_tune.py cmd_spsa's strict held-out isolation check.
    other_rule_books = [
        out_dir / ("stc_tune_256.json" if r == "freestyle" else f"stc_{r}_256.json")
        for r in SUPPORTED_RULES
        if r != rule
    ] + [
        out_dir / ("ltc_validate_256.json" if r == "freestyle" else f"ltc_{r}_256.json")
        for r in SUPPORTED_RULES
        if r != rule
    ]
    for other_path in other_rule_books:
        if not other_path.is_file():
            continue
        other_data = json.loads(other_path.read_text(encoding="utf-8"))
        for item in other_data.get("openings", []):
            mv = [tuple(map(int, m.split(","))) for m in item["moves"]]
            forbidden["other_rule"].add(canonical(mv))
    if forbidden["other_rule"]:
        print(
            f"[cross-rule] excluding {len(forbidden['other_rule'])} D4-canonical openings from other-rule books",
            flush=True,
        )

    if args.preserve_existing:
        for bname, fname in (("stc", stc_book_path), ("ltc", ltc_book_path)):
            if not fname.exists():
                continue
            existing = json.loads(fname.read_text(encoding="utf-8"))
            raw_existing_rule = existing.get("rule")
            if raw_existing_rule is None:
                if rule != "freestyle":
                    raise ValueError(f"existing {fname.name} is missing top-level rule={rule!r}")
            else:
                existing_rule = normalize_rule(str(raw_existing_rule))
                if existing_rule != rule:
                    raise ValueError(
                        f"existing {fname.name} declares rule={existing_rule!r}, expected {rule!r}"
                    )
            reuse_eval = verification_matches(existing.get("verification"), verifier, expected_nodes, rule=rule)
            for item in existing.get("openings", []):
                mv = [tuple(map(int, m.split(","))) for m in item["moves"]]
                if not valid(mv, rule=rule):
                    raise ValueError(
                        f"existing {fname.name} contains invalid/terminal {rule} opening {item.get('id', '?')}: {item['moves']}"
                    )
                key = canonical(mv)
                if key in forbidden["other_rule"]:
                    raise ValueError(
                        f"existing {fname.name} opening {item.get('id', '?')} overlaps another rule's opening book under D4 symmetry"
                    )
                forbidden[bname].add(key)
                preserved[bname].append(
                    {
                        "moves": mv,
                        "category": item["category"],
                        "source": item["source"],
                    }
                )
                ev = item.get("rapfi_eval")
                if reuse_eval and ev and len(ev) == 2 and ev[0] is not None and ev[1] is not None:
                    cache.setdefault(key, ev)
            print(
                f"[preserve] {bname}: locked {len(preserved[bname])} existing memberships "
                f"({'reusing matching evals' if reuse_eval else 're-verifying with current settings'})",
                flush=True,
            )

    cands = gomocup_candidates(args.max_stones, rule=rule)
    cands += json_candidates("classic-balanced.json", "swap1", rule=rule)
    cands += swap1_scan_candidates()
    cands += json_candidates("rapfi-balanced-29-v1.json", "rapfi29", rule=rule)

    dadian_cache = args.work / f"dadian_{cache_tag}f{args.dadian_fourth}_d{args.dadian_dots}.json"
    if dadian_cache.exists():
        dad = []
        for c in json.loads(dadian_cache.read_text(encoding="utf-8")):
            mv = [tuple(m) for m in c["moves"]]
            if valid(mv, rule=rule):
                c["moves"] = mv
                dad.append(c)
    else:
        print(f"[sources] generating 26-opening dadian ({rule}, fourth={args.dadian_fourth}, dots={args.dadian_dots})...", flush=True)
        pool = RapfiPool(args.rapfi, args.rapfi_dir, args.workers, rule=rule)
        try:
            dad = dadian_candidates(pool, args.gen_nodes, fourth_k=args.dadian_fourth, dots=args.dadian_dots)
        finally:
            pool.close()
        dadian_cache.write_text(json.dumps(dad), encoding="utf-8")
    cands += dad

    opengen_cache = args.work / f"opengen_{cache_tag}{args.opengen}.json"
    if opengen_cache.exists():
        og = []
        for c in json.loads(opengen_cache.read_text(encoding="utf-8")):
            mv = [tuple(m) for m in c["moves"]]
            if valid(mv, rule=rule):
                c["moves"] = mv
                og.append(c)
    else:
        print(f"[sources] running stratified Rapfi opengen ({rule}) x{args.opengen} across {args.workers} workers...", flush=True)
        og = opengen_candidates(
            args.rapfi,
            args.rapfi_dir,
            args.opengen,
            args.workers,
            args.gen_nodes,
            balance_window=min(50, args.window),
            rule=rule,
        )
        opengen_cache.write_text(json.dumps(og), encoding="utf-8")
    cands += og
    cand_path.write_text(json.dumps(cands), encoding="utf-8")

    # De-duplicate (D4, colour-aware); earlier = more authoritative source wins.
    priority = {"gomocup": 0, "swap1": 1, "rapfi29": 2, "dadian": 3, "opengen": 4}
    cands.sort(key=lambda c: priority[c["category"]])
    seen, unique = set(), []
    for c in cands:
        key = canonical(c["moves"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    print(f"[dedup] {len(cands)} -> {len(unique)} unique candidates: "
          + ", ".join(f"{k}={sum(c['category'] == k for c in unique)}" for k in priority), flush=True)

    # Include preserved openings even when they are absent from the current candidate pool.
    need_verify = []
    need_verify_keys: set[tuple] = set()
    for c in [item for items in preserved.values() for item in items] + unique:
        key = canonical(c["moves"])
        if key in need_verify_keys:
            continue
        ev = cache.get(key)
        if ev is None or (ev[1] is None and abs(ev[0]) <= args.window + args.drift):
            need_verify_keys.add(key)
            need_verify.append(c)
    if need_verify:
        print(f"[verify] Verifying {len(need_verify)} {rule} positions...", flush=True)
        pool = RapfiPool(args.rapfi, args.rapfi_dir, args.workers, rule=rule)
        try:
            fresh = verify(pool, need_verify, args.nodes1, args.nodes2, args.window, args.drift)
        finally:
            pool.close()
        for r in fresh:
            cache[canonical(r["moves"])] = r["eval"]

    locked: dict[str, list[dict[str, Any]]] = {"stc": [], "ltc": [], "private": []}
    for bname, items in preserved.items():
        for item in items:
            ev = cache.get(canonical(item["moves"]))
            if eval_passes(ev, args.window, args.drift):
                locked[bname].append({**item, "eval": ev, "ok": True})
    if args.preserve_existing:
        print(
            f"[preserve] locked passing existing openings: stc={len(locked['stc'])}/{len(forbidden['stc'])}, "
            f"ltc={len(locked['ltc'])}/{len(forbidden['ltc'])} (strictly non-leaking)",
            flush=True,
        )

    results = []
    for c in unique:
        ev = cache[canonical(c["moves"])]
        results.append({**c, "eval": ev, "ok": eval_passes(ev, args.window, args.drift)})
    if verifier is not None and verifier_identity(args.rapfi, args.rapfi_dir) != verifier:
        raise RuntimeError("Rapfi executable, configuration or model files changed during verification; rerun the build.")
    ver_path.write_text(json.dumps({"verification": ver_meta, "results": results}), encoding="utf-8")
    ok = [r for r in results if r["ok"]]
    print("[verify] accepted " + ", ".join(
        f"{k}={sum(r['category'] == k for r in ok)}/{sum(r['category'] == k for r in results)}" for k in priority), flush=True)

    sizes = {"stc": args.stc, "ltc": args.ltc, "private": args.private}
    total_needed = sum(sizes.values())
    books = assemble(ok, sizes, args.seed, locked=locked, forbidden=forbidden)
    for name, need in sizes.items():
        if need > 0 and len(books[name]) < need:
            raise SystemExit(
                f"Only {len(books[name])} verified openings assembled for '{name}' (< {need} needed; total ok={len(ok)}); "
                "increase --opengen or --dadian-dots."
            )
    meta = {
        **ver_meta,
        "window": args.window,
        "drift": args.drift,
        "rapfi_eval_perspective": "black",
        "builder": "scripts/openings/build_books.py",
        "seed": args.seed,
        "preserve_existing": args.preserve_existing,
    }
    common = (
        f"Balanced 15x15 {rule} openings from public sources (Gomocup tournament openings, Swap1 balance points, "
        "26 standard openings + balanced 5th-move dots, Rapfi deep-search set, stratified Rapfi opengen filler), each verified "
        f"by Rapfi at {args.nodes1:,} and {args.nodes2:,} nodes within +/-{args.window} (drift <= {args.drift}). "
        "D4-deduplicated and disjoint across books."
    )
    stc_id = "stc" if rule == "freestyle" else f"stc-{rule}"
    ltc_id = "ltc" if rule == "freestyle" else f"ltc-{rule}"
    priv_id = "private-blind" if rule == "freestyle" else f"private-blind-{rule}"
    if args.stc > 0:
        write_book(stc_book_path, stc_id, books["stc"], "STC SPRT + SPSA tuning book. " + common, meta, rule=rule)
    if args.ltc > 0:
        write_book(ltc_book_path, ltc_id, books["ltc"], "HELD-OUT LTC / simplify validation book (never tune on it). " + common, meta, rule=rule)
    if args.private > 0:
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        write_book(args.private_out, priv_id, books["private"], "Maintainer-only blind review book (keep outside git). " + common, meta, rule=rule)
    for name, items in books.items():
        if not items:
            continue
        ev2 = [c["eval"][1] for c in items]
        mean_ev = sum(ev2) / len(ev2)
        ply_bands = {b: sum(_ply_band(c["moves"]) == b for c in items) for b in ("short", "mid", "deep")}
        print(
            f"[book] {name}: {len(items)} openings mean_e2={mean_ev:+.2f} ply={ply_bands} "
            + json.dumps({k: sum(c['category'] == k for c in items) for k in priority})
        )
    digest = hashlib.sha256(json.dumps([[c["moves"] for c in books[n]] for n in sizes if books[n]]).encode()).hexdigest()[:12]
    print(f"[done] books written (content digest {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
