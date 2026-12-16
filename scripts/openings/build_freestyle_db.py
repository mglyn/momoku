#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
#
# Copyright (C) 2024-2026 Momoku contributors
#
# This file is part of Momoku.
"""Build Momoku's compact, high-depth 15x15 Freestyle YXDB opening database (`data/freestyle15.db`).

Coverage (all D4-canonicalized and independently evaluated by Rapfi Mix9SVQ):
  1. Complete Swap1 map: empty board (derived from (7,7)) + all 36 D4-unique 1st moves,
     top White replies for every 1st move, and deeper 3-6 ply continuations for center and
     Swap1 balance points.
  2. All 26 standard Renju/Gomoku 3-stone openings (13 direct + 13 indirect),
     expanded through top White 4th moves, Black 5th moves, White 6th moves, and
     (in flagship profile) 7-8 ply main lines.
  3. Public Gomocup tournament openings (2016-2025) and the Rapfi 29 balanced opening set
     plus multi-ply replies.

The verified tree is written through Momoku's `dbput`/`dbsave` commands into an LZ4-compressed
Yixin/Rapfi-compatible `.db` file (`data/freestyle15.db`), so both Momoku and Rapfi/Yixin can
load it natively.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_books as bb  # noqa: E402

N = 15
DEPTH_EVAL_RE = re.compile(r"Depth\s+(\d+)-\d+\s*\|\s*Eval\s+([+-]?M\d+|[+-]?\d+)(?=\s|$)")
MOVE_RE = re.compile(r"^(\d+),(\d+)$")
Moves = list[tuple[int, int]]
VALID_DB_LABELS = frozenset({"none", "w", "l", "d", "!", "x", "null"})
VALID_DB_BOUNDS = frozenset({"exact", "lower", "upper", "none"})
CACHE_SCHEMA_VERSION = 2
MODEL_FILE_SUFFIXES = (".bin", ".bin.lz4", ".lz4", ".nnue", ".onnx", ".weights", ".dat")


def parse_rapfi_eval(token: str) -> tuple[str, int]:
    """Parse Rapfi Eval token into (yxdb_label, db_value_stm).

    Remember YXDB convention:
      - `value` is side-to-move perspective ([-30000, +30000]).
      - `label` describes the move that LED to this position (opponent of side-to-move):
        +M<k> (side-to-move wins) -> label='l', value=+(30000 - k)
        -M<k> (side-to-move loses) -> label='w', value=-(30000 - k)
    """
    tok = token.strip()
    if tok.startswith("+M") or tok.startswith("M"):
        num = tok[2:] if tok.startswith("+M") else tok[1:]
        if not num.isdigit():
            raise ValueError(f"invalid Rapfi mate eval token: {token!r}")
        step = min(499, max(1, int(num)))
        return "l", 30000 - step
    if tok.startswith("-M"):
        num = tok[2:]
        if not num.isdigit():
            raise ValueError(f"invalid Rapfi mate eval token: {token!r}")
        step = min(499, max(1, int(num)))
        return "w", -(30000 - step)
    try:
        val = int(tok)
    except ValueError as exc:
        raise ValueError(f"invalid Rapfi eval token: {token!r}") from exc
    if val >= 29500:
        return "l", min(30000, val)
    if val <= -29500:
        return "w", max(-30000, val)
    return "none", max(-29000, min(29000, val))


EVAL_DB_LABELS = frozenset({"none", "w", "l", "d"})


def invert_label(label: str) -> str:
    if label == "w":
        return "l"
    if label == "l":
        return "w"
    if label == "d":
        return "d"
    return "none"


def lift_child_eval(child_rec: dict[str, Any]) -> tuple[str, int, int, str]:
    """Lift a child position's evaluated (label, value, depth, bound) up one ply to its parent."""
    raw_label = str(child_rec["label"]).strip()
    if raw_label not in EVAL_DB_LABELS:
        raise ValueError(f"cannot lift non-evaluation DB label: {raw_label!r}")
    label = invert_label(raw_label)
    depth = min(8191, max(1, int(child_rec["depth"]) + 1))
    if label == "d":
        return "d", 0, depth, "exact"
    value = -int(child_rec["value"])
    if label == "l" and value > 29500:
        value = max(29501, value - 1)
    elif label == "w" and value < -29500:
        value = min(-29501, value + 1)
    raw_bound = str(child_rec.get("bound", "exact"))
    bound = "upper" if raw_bound == "lower" else ("lower" if raw_bound == "upper" else raw_bound)
    return label, value, depth, bound


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _file_identity(path: Path) -> str:
    try:
        if path.is_file():
            return f"sha256:{sha256_file(path)}"
    except OSError:
        pass
    return f"missing:{path}"


def _collect_config_model_names(cfg: dict[str, Any]) -> list[str]:
    """Extract all explicit Rapfi model/weight path fields (without extension restrictions)."""
    names: list[str] = []
    model = cfg.get("model")
    if isinstance(model, dict):
        bf = model.get("binary_file")
        if isinstance(bf, str) and bf.strip():
            names.append(bf.strip())
        evaluator = model.get("evaluator")
        if isinstance(evaluator, dict):
            weights = evaluator.get("weights")
            if isinstance(weights, list):
                for entry in weights:
                    if not isinstance(entry, dict):
                        continue
                    for key in ("weight_file", "weight_file_black", "weight_file_white", "binary_file", "model_file"):
                        val = entry.get(key)
                        if isinstance(val, str) and val.strip():
                            names.append(val.strip())

    # Also capture any nested model/weight path keys (e.g. model_file, weight_file*) anywhere in config.toml.
    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and v.strip():
                    kl = str(k).lower()
                    if kl in ("model_file", "binary_file", "weight_file", "weight_file_black", "weight_file_white"):
                        names.append(v.strip())
                    elif any(v.strip().lower().endswith(suf) for suf in MODEL_FILE_SUFFIXES):
                        names.append(v.strip())
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(cfg)
    return sorted(set(names))


def _resolve_rapfi_asset(name: str, rapfi_dir: Path, exe_dir: Path) -> Path:
    """Resolve a Rapfi config asset path in Rapfi's exact lookup order: absolute -> workdir -> exe.parent."""
    p = Path(name)
    if p.is_absolute():
        return p
    cand = rapfi_dir / p
    if cand.exists():
        return cand
    return exe_dir / p


def _scan_dir_models(root: Path, prefix: str, out: dict[str, str], seen_resolved: set[Path]) -> None:
    try:
        if not root.is_dir():
            return
        for entry in sorted(root.iterdir()):
            if entry.is_file() and any(entry.name.lower().endswith(suf) for suf in MODEL_FILE_SUFFIXES):
                resolved = entry.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    out[f"{prefix}{entry.name}"] = _file_identity(resolved)
            elif entry.is_dir():
                for sub in sorted(entry.iterdir()):
                    if sub.is_file() and any(sub.name.lower().endswith(suf) for suf in MODEL_FILE_SUFFIXES):
                        resolved = sub.resolve()
                        if resolved not in seen_resolved:
                            seen_resolved.add(resolved)
                            out[f"{prefix}{entry.name}/{sub.name}"] = _file_identity(resolved)
    except OSError:
        pass


def _resolve_executable(path: Path) -> Path:
    """Resolve an executable path, honoring PATH lookup for bare command names."""
    p = Path(path)
    if not p.is_absolute() and len(p.parts) == 1:
        found = shutil.which(str(p))
        if found:
            return Path(found).resolve()
    return p.resolve()


def _immediate_five_squares(moves: Moves, side: int) -> list[tuple[int, int]]:
    """Return all empty squares where `side` (0=Black, 1=White) forms >=5 in a row immediately."""
    board = [[0] * N for _ in range(N)]
    for i, (x, y) in enumerate(moves):
        board[x][y] = 1 if (i % 2 == 0) else 2
    target = 1 if side == 0 else 2
    wins: list[tuple[int, int]] = []
    for x in range(N):
        for y in range(N):
            if board[x][y] != 0:
                continue
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cnt = 1
                nx, ny = x + dx, y + dy
                while 0 <= nx < N and 0 <= ny < N and board[nx][ny] == target:
                    cnt += 1
                    nx += dx
                    ny += dy
                nx, ny = x - dx, y - dy
                while 0 <= nx < N and 0 <= ny < N and board[nx][ny] == target:
                    cnt += 1
                    nx -= dx
                    ny -= dy
                if cnt >= 5:
                    wins.append((x, y))
                    break
    return wins


def is_provably_forced_move(moves: Moves, best: tuple[int, int]) -> bool:
    """Return True iff `best` is independently provably forced in Freestyle:
      - unique remaining empty square on the board (225th move), OR
      - side-to-move has NO immediate 5-in-a-row win AND opponent has EXACTLY ONE
        immediate 5-in-a-row square, which equals `best`.
    """
    if not (0 <= best[0] < N and 0 <= best[1] < N) or best in moves:
        return False
    if len(moves) == N * N - 1:
        return True
    us = len(moves) % 2
    op = 1 - us
    if _immediate_five_squares(moves, us):
        return False
    op_fives = _immediate_five_squares(moves, op)
    return len(op_fives) == 1 and op_fives[0] == best


def build_cache_manifest(rapfi: Path, rapfi_dir: Path) -> dict[str, Any] | None:
    """Bind build caches to Rapfi binary, config.toml, all configured/discovered models, and schema.

    Matches `build_books.verifier_identity()` lookup semantics (checking `rapfi_dir` before
    `rapfi.parent`, supporting extensionless weight names). Returns `None` if an existing
    `config.toml` cannot be parsed reliably, disabling stale cache reuse.
    """
    rapfi = _resolve_executable(Path(rapfi))
    rapfi_dir = Path(rapfi_dir).resolve()
    config_path = rapfi_dir / "config.toml"
    exe_dir = rapfi.parent
    models: dict[str, str] = {}
    seen_resolved: set[Path] = set()
    verifier: dict[str, Any] | None = None

    if config_path.is_file():
        if tomllib is None:
            return None
        try:
            raw_cfg_bytes = config_path.read_bytes()
            parsed_cfg = tomllib.loads(raw_cfg_bytes.decode("utf-8-sig"))
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        if not isinstance(parsed_cfg, dict):
            return None
        if rapfi.is_file():
            try:
                verifier = bb.verifier_identity(rapfi, rapfi_dir)
            except Exception:
                return None
            if verifier is None:
                return None
        for name in _collect_config_model_names(parsed_cfg):
            if "\n" in name or "\r" in name:
                continue
            asset = _resolve_rapfi_asset(name, rapfi_dir, exe_dir)
            ident = _file_identity(asset)
            models[f"config:{name}"] = ident
            try:
                if asset.is_file():
                    seen_resolved.add(asset.resolve())
            except OSError:
                pass

    _scan_dir_models(rapfi_dir, "workdir:", models, seen_resolved)
    try:
        same_dir = exe_dir.is_dir() and rapfi_dir.is_dir() and exe_dir.resolve() == rapfi_dir.resolve()
    except OSError:
        same_dir = exe_dir == rapfi_dir
    if not same_dir:
        _scan_dir_models(exe_dir, "exedir:", models, seen_resolved)

    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "rapfi": _file_identity(rapfi),
        "config_toml": _file_identity(config_path),
        "verifier": verifier,
        "models": dict(sorted(models.items())),
    }


class RapfiAnalyst:
    def __init__(self, exe: Path, workdir: Path):
        exe_resolved = _resolve_executable(Path(exe))
        workdir_resolved = Path(workdir).resolve()
        self._read_error: BaseException | None = None
        self._reader_closed = False
        self._eof_seen = False
        self.p = subprocess.Popen(
            [str(exe_resolved), "--config", str(workdir_resolved / "config.toml")],
            cwd=workdir_resolved,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            self.lines: queue.Queue[str | None] = queue.Queue()
            threading.Thread(target=self._read, daemon=True).start()
            self.send("START 15")
            self._until(lambda ln: ln == "OK")
            for cmd in (
                "INFO rule 0",
                "INFO THREAD_NUM 1",
                "INFO timeout_turn 0",
                "INFO timeout_match 0",
                "INFO max_memory 268435456",
            ):
                self.send(cmd)
        except BaseException as exc:
            try:
                self.close()
            except Exception as close_err:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"RapfiAnalyst cleanup failed: {close_err}")
            raise

    def _read(self) -> None:
        assert self.p.stdout is not None
        try:
            for line in self.p.stdout:
                self.lines.put(line.strip())
        except BaseException as exc:
            self._read_error = exc
        finally:
            self._reader_closed = True
            self.lines.put(None)

    def _raise_reader_closed(self) -> None:
        read_err = getattr(self, "_read_error", None)
        if read_err is not None:
            raise RuntimeError(f"rapfi output reader failed: {read_err}") from read_err
        raise RuntimeError("rapfi exited unexpectedly")

    def send(self, cmd: str) -> None:
        if cmd != "END" and (getattr(self, "_read_error", None) is not None or getattr(self, "_eof_seen", False)):
            self._raise_reader_closed()
        assert self.p.stdin is not None
        try:
            self.p.stdin.write(cmd + "\n")
            self.p.stdin.flush()
        except OSError:
            if cmd != "END" and getattr(self, "_reader_closed", False):
                self._raise_reader_closed()
            raise

    def _until(self, pred, timeout: float = 900.0) -> list[str]:
        out, deadline = [], time.monotonic() + timeout
        while True:
            if getattr(self, "_reader_closed", False) and self.lines.empty():
                self._raise_reader_closed()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"rapfi timed out after {timeout:.1f}s")
            try:
                ln = self.lines.get(timeout=remaining)
            except queue.Empty:
                if getattr(self, "_reader_closed", False):
                    self._raise_reader_closed()
                raise TimeoutError(f"rapfi timed out after {timeout:.1f}s") from None
            if ln is None:
                # Persist EOF/failure state and re-post sentinel so any subsequent consumer
                # reusing this instance fails immediately instead of waiting for timeout.
                self._reader_closed = True
                self._eof_seen = True
                self.lines.put(None)
                self._raise_reader_closed()
            upper = ln.upper()
            if upper.startswith("ERROR") or upper.startswith("UNKNOWN"):
                raise RuntimeError(f"rapfi protocol error: {ln}")
            out.append(ln)
            if pred(ln):
                return out
            if time.monotonic() > deadline:
                raise TimeoutError(f"rapfi timed out after {timeout:.1f}s")

    def _board(self, moves: Moves) -> None:
        side = len(moves) % 2
        self.send("BOARD")
        for i, (x, y) in enumerate(moves):
            self.send(f"{x},{y},{1 if i % 2 == side else 2}")
        self.send("DONE")

    def analyze(self, moves: Moves, nodes: int, block: Moves | None = None, _recurse: int = 0) -> dict[str, Any] | None:
        if getattr(self, "_reader_closed", False):
            self._raise_reader_closed()
        self.send("YXHASHCLEAR")
        self.send(f"INFO max_node {nodes}")
        self.send("YXBLOCKRESET")
        if block:
            self.send("YXBLOCK")
            for x, y in block:
                self.send(f"{x},{y}")
            self.send("DONE")
        self._board(moves)
        out = self._until(lambda ln: MOVE_RE.match(ln) is not None)
        for ln in out:
            upper = ln.upper()
            if upper.startswith("ERROR") or upper.startswith("UNKNOWN"):
                raise RuntimeError(f"rapfi protocol error: {ln}")
        best = tuple(map(int, out[-1].split(",")))
        if not (0 <= best[0] < N and 0 <= best[1] < N) or best in moves:
            return None
        depth = 0
        eval_tok = "0"
        found = False
        for ln in out:
            if ln.startswith("MESSAGE"):
                m = DEPTH_EVAL_RE.search(ln)
                if m:
                    depth = int(m.group(1))
                    eval_tok = m.group(2)
                    found = True
        if not found:
            # Verify whether `best` is an actual immediate 5-in-a-row win or full-board draw.
            if moves and bb.has_five(moves + [best]):
                label, value, depth = "l", 29999, 1
            elif len(moves) == N * N - 1:
                label, value, depth = "d", 0, 1
            elif (
                not block
                and _recurse < 2
                and is_provably_forced_move(moves, best)
                and valid_position(moves + [best])
            ):
                # Independently verified unique forced defensive reply returned without MESSAGE:
                # evaluate the resulting child position and negate back.
                child_res = self.analyze(moves + [best], nodes, block=None, _recurse=_recurse + 1)
                if child_res is None:
                    return None
                label, value, depth, _bound = lift_child_eval(child_res)
            else:
                return None
        else:
            label, value = parse_rapfi_eval(eval_tok)
        return {
            "moves": moves,
            "best": list(best),
            "label": label,
            "value": value,
            "depth": min(8191, max(1, depth)),
            "bound": "exact",
            "nodes": nodes,
        }

    def top_replies(
        self, moves: Moves, k: int, nodes: int, seed_replies: list[tuple[int, int]] | None = None
    ) -> list[tuple[int, int]]:
        replies: list[tuple[int, int]] = []
        occupied = set(moves)
        if seed_replies:
            for mv in seed_replies:
                if mv not in occupied and mv not in replies:
                    replies.append(mv)
                if len(replies) >= k:
                    return replies[:k]
        while len(replies) < k:
            res = self.analyze(moves, nodes, block=replies)
            if res is None:
                break
            mv = (res["best"][0], res["best"][1])
            if mv in occupied or mv in replies:
                break
            replies.append(mv)
        return replies

    def close(self) -> None:
        try:
            self.send("END")
            self.p.wait(timeout=5)
        except Exception:
            try:
                self.p.kill()
            except OSError:
                pass
            finally:
                try:
                    self.p.wait(timeout=5)
                except Exception:
                    pass


class AnalystPool:
    def __init__(self, exe: Path, workdir: Path, size: int):
        self.engines: queue.Queue[RapfiAnalyst] = queue.Queue()
        self.size = size
        try:
            for _ in range(size):
                self.engines.put(RapfiAnalyst(exe, workdir))
        except BaseException as exc:
            try:
                self.close()
            except Exception as close_err:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"AnalystPool cleanup failed: {close_err}")
            raise

    def run(self, fn, items: list, label: str, on_result=None) -> list:
        if not items:
            return []
        results: list = [None] * len(items)
        done = 0
        t0 = time.monotonic()
        step = max(1, min(64, len(items) // 10 or 1))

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
                if on_result is not None:
                    on_result(items[i], res, done, len(items))
                if done % step == 0 or done == len(items):
                    elapsed = time.monotonic() - t0
                    rate = done / max(elapsed, 1e-3)
                    eta = (len(items) - done) / max(rate, 1e-6)
                    print(
                        f"  [{label}] {done}/{len(items)} ({elapsed:.0f}s, eta {eta:.0f}s)",
                        flush=True,
                    )
        return results

    def close(self) -> None:
        errors: list[str] = []
        while not self.engines.empty():
            eng = self.engines.get()
            try:
                eng.close()
            except Exception as err:
                errors.append(str(err))
        if errors:
            print(f"[warn] AnalystPool cleanup encountered {len(errors)} error(s): {errors[0]}", flush=True)


def d4_point(x: int, y: int, mirror: int, turns: int) -> tuple[int, int]:
    if mirror:
        x = N - 1 - x
    for _ in range(turns):
        x, y = N - 1 - y, x
    return (x, y)


def d4_inv_point(x: int, y: int, mirror: int, turns: int) -> tuple[int, int]:
    for _ in range(turns):
        x, y = y, N - 1 - x
    if mirror:
        x = N - 1 - x
    return (x, y)


def canonical_with_transform(moves: Moves) -> tuple[tuple, int, int]:
    """Return (canonical_key, mirror, turns) matching bb.canonical(moves)."""
    if not moves:
        return (0, ()), 0, 0
    best_tuple: tuple | None = None
    best_mirror = 0
    best_turns = 0
    for mirror in range(2):
        for turns in range(4):
            stones = tuple(sorted((i % 2, *d4_point(x, y, mirror, turns)) for i, (x, y) in enumerate(moves)))
            if best_tuple is None or stones < best_tuple:
                best_tuple = stones
                best_mirror = mirror
                best_turns = turns
    assert best_tuple is not None
    return (len(moves), best_tuple), best_mirror, best_turns


def _parse_coord_pair(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    x, y = raw[0], raw[1]
    if type(x) is not int or type(y) is not int:
        return None
    if not (0 <= x < N and 0 <= y < N):
        return None
    return (x, y)


def mapped_best_for(moves: Moves, rec: dict[str, Any]) -> tuple[int, int] | None:
    """Map rec['best'] from rec['moves']'s orientation into `moves`'s D4 frame."""
    parsed_best = _parse_coord_pair(rec.get("best"))
    if parsed_best is None:
        return None
    bx, by = parsed_best
    raw_rec_moves = rec.get("moves")
    if not isinstance(raw_rec_moves, list):
        return None
    rec_moves: Moves = []
    for m in raw_rec_moves:
        pt = _parse_coord_pair(m)
        if pt is None:
            return None
        rec_moves.append(pt)
    if (bx, by) in rec_moves:
        return None
    k_rec, m_rec, t_rec = canonical_with_transform(rec_moves)
    k_mv, m_mv, t_mv = canonical_with_transform(moves)
    if k_rec != k_mv:
        return None
    cx, cy = d4_point(bx, by, m_rec, t_rec)
    mx, my = d4_inv_point(cx, cy, m_mv, t_mv)
    if not (0 <= mx < N and 0 <= my < N) or (mx, my) in moves:
        return None
    return (mx, my)


def validate_db_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(rec, dict):
        return None
    raw_moves = rec.get("moves")
    if not isinstance(raw_moves, list):
        return None
    mv: Moves = []
    for m in raw_moves:
        pt = _parse_coord_pair(m)
        if pt is None:
            return None
        mv.append(pt)
    if not valid_position(mv):
        return None
    raw_label = rec.get("label")
    raw_bound = rec.get("bound")
    if not isinstance(raw_label, str) or not isinstance(raw_bound, str):
        return None
    label = raw_label.strip()
    bound = raw_bound.strip()
    if label not in VALID_DB_LABELS or bound not in VALID_DB_BOUNDS:
        return None
    value = rec.get("value")
    depth = rec.get("depth")
    nodes = rec.get("nodes", 0)
    if type(value) is not int or type(depth) is not int or type(nodes) is not int:
        return None
    if not (-30000 <= value <= 30000) or not (0 <= depth <= 8191) or nodes < 0:
        return None
    best = None
    if rec.get("best") is not None:
        parsed_best = _parse_coord_pair(rec["best"])
        if parsed_best is None or parsed_best in mv:
            return None
        best = [parsed_best[0], parsed_best[1]]
    return {
        "moves": mv,
        "best": best,
        "label": label,
        "value": value,
        "depth": depth,
        "bound": bound,
        "nodes": nodes,
    }


def validate_analysis_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Validate a cached Rapfi analysis record (rejecting manual/control labels x/!/null and empty budgets)."""
    vr = validate_db_record(rec)
    if vr is None:
        return None
    if vr["label"] not in EVAL_DB_LABELS or vr["depth"] < 1 or vr["nodes"] < 1:
        return None
    return vr


def merge_cached_replies(
    mv: Moves, entry: Any, rnodes: int, seed: list[tuple[int, int]]
) -> tuple[list[tuple[int, int]], bool]:
    """Merge validated cached replies from replies_cache.json into `seed`."""
    merged = list(seed)
    if not isinstance(entry, dict):
        return merged, False
    raw_nodes = entry.get("nodes", 0)
    raw_replies = entry.get("replies")
    if type(raw_nodes) is not int or raw_nodes < rnodes or not isinstance(raw_replies, list):
        return merged, False
    for r in raw_replies:
        rt = _parse_coord_pair(r)
        if rt is None or rt in mv or rt in merged:
            continue
        merged.append(rt)
    return merged, True


def verify_momoku_db_build_receipt(stdout: str, tmp_out: Path, expected_count: int, compress: bool) -> None:
    """Strictly verify Momoku stdout receipts from dbput / dbsave / dbinfo in exact order."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    expected = [f"info string db put ok records {i}" for i in range(1, expected_count + 1)]
    expected.append(f"info string db saved {tmp_out} records {expected_count}")
    expected.append(
        f"info string db loaded {tmp_out} records {expected_count} "
        f"dirty 0 readonly 1 compress {1 if compress else 0}"
    )
    if lines != expected:
        raise RuntimeError(
            f"momoku DB build receipt mismatch: got {len(lines)} lines, expected {len(expected)} ordered lines"
        )


def pos_key(moves: Moves) -> tuple:
    if not moves:
        return (0, ())
    return bb.canonical(moves)


def valid_position(moves: Moves) -> bool:
    return not moves or bb.valid(moves)


def derive_empty_board(eval_map: dict[str, dict[str, Any]]) -> None:
    center_key = str(pos_key([(7, 7)]))
    center = eval_map.get(center_key)
    if center is None or str(center.get("label", "")).strip() not in EVAL_DB_LABELS:
        return
    label, value, depth, bound = lift_child_eval(center)
    eval_map[str(pos_key([]))] = {
        "moves": [],
        "best": [7, 7],
        "label": label,
        "value": value,
        "depth": depth,
        "bound": bound,
        "nodes": int(center["nodes"]),
    }


def write_yxdb_via_momoku(momoku_bin: Path, eval_map: dict[str, dict[str, Any]], out_path: Path, compress: bool) -> dict[str, Any]:
    derive_empty_board(eval_map)
    all_records = dict(eval_map)
    for rec in list(eval_map.values()):
        mv = rec["moves"]
        for p in range(len(mv)):
            prefix = mv[:p]
            pk = str(pos_key(prefix))
            if pk not in all_records:
                all_records[pk] = {
                    "moves": prefix,
                    "label": "null",
                    "value": 0,
                    "depth": 0,
                    "bound": "none",
                    "nodes": 0,
                }

    ordered = sorted(all_records.values(), key=lambda r: (len(r["moves"]), r["moves"]))
    validated_ordered: list[dict[str, Any]] = []
    for raw_r in ordered:
        vr = validate_db_record(raw_r)
        if vr is None:
            raise ValueError(f"invalid record before YXDB serialization: {raw_r!r}")
        validated_ordered.append(vr)
    ordered = validated_ordered
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=f".{out_path.name}.") as tmp_dir:
        tmp_out = Path(tmp_dir) / out_path.name
        proc = subprocess.Popen(
            [str(momoku_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        lines = [
            "setoption name Hash value 16",
            f"setoption name DatabaseCompress value {'true' if compress else 'false'}",
            "setoption name DatabaseBackups value 0",
            f"setoption name DatabaseFile value {tmp_out}",
        ]
        for r in ordered:
            mv_str = " ".join(f"{x},{y}" for x, y in r["moves"])
            if mv_str:
                lines.append(f"position startpos moves {mv_str}")
            else:
                lines.append("position startpos")
            lines.append(f"dbput label {r['label']} value {r['value']} depth {r['depth']} bound {r['bound']}")
        lines.append("dbsave")
        lines.append("dbinfo")
        lines.append("quit")
        payload = "\n".join(lines) + "\n"
        try:
            stdout, stderr = proc.communicate(payload, timeout=300)
        except BaseException as exc:
            cleanup_errors: list[str] = []
            try:
                proc.kill()
            except OSError as kill_err:
                cleanup_errors.append(f"kill() failed: {kill_err}")
            finally:
                try:
                    proc.communicate(timeout=5)
                except Exception as comm_err:
                    cleanup_errors.append(f"post-kill communicate() failed: {comm_err}")
                    try:
                        proc.wait(timeout=5)
                    except Exception as wait_err:
                        cleanup_errors.append(f"post-kill wait() failed: {wait_err}")
            if cleanup_errors and hasattr(exc, "add_note"):
                exc.add_note("; ".join(cleanup_errors))
            raise
        if proc.returncode != 0:
            raise RuntimeError(f"momoku exited {proc.returncode}: {stderr}\n{stdout[-500:]}")
        verify_momoku_db_build_receipt(stdout, tmp_out, len(ordered), compress)
        if not tmp_out.is_file():
            raise RuntimeError(f"momoku reported save success but temp DB file is missing: {tmp_out}")
        os.replace(tmp_out, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    evaluated_cnt = sum(1 for r in ordered if r["label"] != "null")
    label_counts: dict[str, int] = {}
    ply_counts: dict[int, int] = {}
    for r in ordered:
        label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1
        if r["label"] != "null":
            ply_counts[len(r["moves"])] = ply_counts.get(len(r["moves"]), 0) + 1
    info = {
        "size_kb": round(size_kb, 1),
        "total": len(ordered),
        "evaluated": evaluated_cnt,
        "labels": label_counts,
        "ply_counts": dict(sorted(ply_counts.items())),
    }
    print(
        f"[checkpoint-db] {out_path} ({size_kb:.1f} KiB, total={len(ordered)}, "
        f"evaluated={evaluated_cnt}, labels={label_counts}, plies={info['ply_counts']})",
        flush=True,
    )
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rapfi", type=Path, required=True)
    ap.add_argument("--rapfi-dir", type=Path, required=True)
    ap.add_argument("--momoku", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/opt/momoku/freestyle_db_work"))
    ap.add_argument("--output", type=Path, default=REPO / "data" / "freestyle15.db")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--profile", choices=["small", "flagship"], default="flagship")
    ap.add_argument("--deep-nodes", type=int, default=8_000_000, help="Small profile deep budget")
    ap.add_argument("--std-nodes", type=int, default=4_000_000, help="Small profile std budget")
    ap.add_argument("--reply-nodes", type=int, default=1_500_000, help="Reply-selection budget for branching")
    ap.add_argument("--max-hours", type=float, default=3.2, help="Soft wall-clock budget in hours (flagship)")
    ap.add_argument("--no-compress", action="store_true")
    args = ap.parse_args()
    args.rapfi = _resolve_executable(args.rapfi)
    args.rapfi_dir = args.rapfi_dir.resolve()
    args.momoku = _resolve_executable(args.momoku)
    args.work.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    deadline = t_start + args.max_hours * 3600.0

    def time_left_s() -> float:
        return deadline - time.monotonic()

    expected_manifest = build_cache_manifest(args.rapfi, args.rapfi_dir)
    if expected_manifest is None:
        raise RuntimeError(
            "Cannot build verifiable Rapfi/config/model manifest (missing tomllib or unparseable config.toml); "
            "refusing to run or publish unverified caches/database"
        )
    cache_path = args.work / "evaluated.json"
    replies_cache_path = args.work / "replies_cache.json"

    eval_map: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            raw_eval_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            raw_eval_payload = None
        if (
            expected_manifest is not None
            and isinstance(raw_eval_payload, dict)
            and raw_eval_payload.get("manifest") == expected_manifest
            and isinstance(raw_eval_payload.get("records"), list)
        ):
            dropped = 0
            for raw_rec in raw_eval_payload["records"]:
                rec = validate_analysis_record(raw_rec)
                if rec is None:
                    dropped += 1
                    continue
                mv = rec["moves"]
                # Always re-derive empty board from (7,7), and drop any bogus non-mate depth-1 mate fallback.
                if not mv:
                    dropped += 1
                    continue
                best = tuple(rec["best"]) if rec.get("best") else None
                if (
                    rec.get("label") == "l"
                    and rec.get("value") == 29999
                    and rec.get("depth") == 1
                    and (best is None or not bb.has_five(mv + [best]))
                ):
                    dropped += 1
                    continue
                eval_map[str(pos_key(mv))] = rec
            print(f"[resume] loaded {len(eval_map)} cached evaluations (dropped {dropped} invalid)", flush=True)
        else:
            print(
                "[resume] evaluated.json manifest missing or mismatched with current Rapfi/config/model identity; "
                "ignoring stale evaluation cache",
                flush=True,
            )

    replies_cache: dict[str, dict[str, Any]] = {}
    if replies_cache_path.exists():
        try:
            raw_replies_payload = json.loads(replies_cache_path.read_text(encoding="utf-8"))
        except Exception:
            raw_replies_payload = None
        if (
            expected_manifest is not None
            and isinstance(raw_replies_payload, dict)
            and raw_replies_payload.get("manifest") == expected_manifest
            and isinstance(raw_replies_payload.get("replies"), dict)
        ):
            replies_cache = raw_replies_payload["replies"]
            print(f"[resume] loaded {len(replies_cache)} cached reply lists", flush=True)
        else:
            print(
                "[resume] replies_cache.json manifest missing or mismatched with current Rapfi/config/model identity; "
                "ignoring stale reply cache",
                flush=True,
            )

    pool = AnalystPool(args.rapfi, args.rapfi_dir, args.workers)
    try:
        def verify_manifest_unchanged(stage: str) -> None:
            current = build_cache_manifest(args.rapfi, args.rapfi_dir)
            if expected_manifest is None or current is None or current != expected_manifest:
                raise RuntimeError(
                    f"Rapfi/config/model manifest unavailable or changed during {stage}; "
                    "refusing to write mixed-model cache or database"
                )

        verify_manifest_unchanged("pool-init")

        def save_eval_cache() -> None:
            verify_manifest_unchanged("save-eval-cache")
            atomic_write_json(cache_path, {"manifest": expected_manifest, "records": list(eval_map.values())})

        def save_replies_cache() -> None:
            verify_manifest_unchanged("save-replies-cache")
            atomic_write_json(replies_cache_path, {"manifest": expected_manifest, "replies": replies_cache})

        def checkpoint_db(tag: str) -> None:
            save_eval_cache()
            save_replies_cache()
            verify_manifest_unchanged(f"checkpoint:{tag}")
            print(f"[stage-done] {tag} elapsed={(time.monotonic() - t_start)/60:.1f}m", flush=True)
            write_yxdb_via_momoku(args.momoku, eval_map, args.output, compress=not args.no_compress)

        def ensure_evaluated(
            positions: list[Moves], nodes: int, label: str, allow_truncate: bool = False, required: bool = False
        ) -> None:
            unique_positions: list[Moves] = []
            seen: set[str] = set()
            for mv in positions:
                if not mv or not valid_position(mv):
                    continue
                k = str(pos_key(mv))
                if k in seen:
                    continue
                seen.add(k)
                unique_positions.append(mv)

            def pending_positions() -> list[Moves]:
                out: list[Moves] = []
                for mv in unique_positions:
                    prev = eval_map.get(str(pos_key(mv)))
                    if prev is None or prev["nodes"] < nodes:
                        out.append(mv)
                return out

            max_attempts = 3 if required else 1
            for attempt in range(max_attempts):
                todo = pending_positions()
                if not todo:
                    if attempt == 0:
                        print(f"  [{label}] 0/{len(unique_positions)} todo (all cached >= {nodes:,})", flush=True)
                    break
                retry_tag = f" (retry {attempt}/{max_attempts - 1})" if attempt > 0 else ""
                print(f"  [{label}]{retry_tag} evaluating {len(todo)} positions @ {nodes:,} nodes...", flush=True)
                chunk_size = 192
                for start in range(0, len(todo), chunk_size):
                    if allow_truncate and time_left_s() <= 120:
                        print(
                            f"  [{label}] soft time budget reached ({args.max_hours:.2f}h); stopping cleanly.",
                            flush=True,
                        )
                        break
                    chunk = todo[start : start + chunk_size]
                    chunk_label = f"{label} ({start + 1}-{start + len(chunk)}/{len(todo)})"
                    fresh = pool.run(lambda eng, mv: eng.analyze(mv, nodes), chunk, chunk_label)
                    for rec in fresh:
                        if rec is not None:
                            eval_map[str(pos_key(rec["moves"]))] = rec
                    save_eval_cache()

            if required:
                missing = pending_positions()
                if missing:
                    raise RuntimeError(
                        f"[{label}] failed to evaluate {len(missing)} required position(s) "
                        f"after {max_attempts} attempt(s): {missing[:5]}"
                    )

        def expand_top_replies(
            parents: list[Moves], k: int, label: str, reply_nodes: int | None = None, skip_decided: bool = True
        ) -> list[Moves]:
            rnodes = reply_nodes or args.reply_nodes
            unique_parents: list[Moves] = []
            seen: set[str] = set()
            for mv in parents:
                if not mv or not valid_position(mv):
                    continue
                key = str(pos_key(mv))
                if key in seen:
                    continue
                seen.add(key)
                rec = eval_map.get(key)
                if skip_decided and rec is not None and rec["label"] in ("w", "l"):
                    # Already forced mate: only follow its best line if valid, don't waste branching.
                    continue
                unique_parents.append(mv)

            todo_items: list[tuple[Moves, list[tuple[int, int]]]] = []
            cached_out: dict[str, list[tuple[int, int]]] = {}
            for mv in unique_parents:
                mkey = str(mv)
                entry = replies_cache.get(mkey)
                seed: list[tuple[int, int]] = []
                # Seed with deep-evaluated best move mapped into `mv`'s D4 orientation.
                rec = eval_map.get(str(pos_key(mv)))
                if rec is not None:
                    bm = mapped_best_for(mv, rec)
                    if bm is not None:
                        seed.append(bm)
                seed, cache_ok = merge_cached_replies(mv, entry, rnodes, seed)
                if cache_ok and len(seed) >= k:
                    cached_out[mkey] = seed[:k]
                else:
                    todo_items.append((mv, seed))

            if todo_items:
                print(
                    f"  [{label}] generating top-{k} replies for {len(todo_items)} parents "
                    f"({len(cached_out)} cached) @ {rnodes:,} nodes...",
                    flush=True,
                )
                chunk_size = 192
                for start in range(0, len(todo_items), chunk_size):
                    chunk = todo_items[start : start + chunk_size]
                    chunk_label = f"{label} ({start + 1}-{start + len(chunk)}/{len(todo_items)})"
                    reply_groups = pool.run(
                        lambda eng, item: eng.top_replies(item[0], k, rnodes, seed_replies=item[1]),
                        chunk,
                        chunk_label,
                    )
                    for (mv, _seed), replies in zip(chunk, reply_groups):
                        mkey = str(mv)
                        replies_cache[mkey] = {"replies": [list(r) for r in replies], "nodes": rnodes}
                        cached_out[mkey] = replies
                    save_replies_cache()
            else:
                print(f"  [{label}] all {len(cached_out)} reply lists cached", flush=True)

            children: list[Moves] = []
            for parent in unique_parents:
                for r in cached_out.get(str(parent), [])[:k]:
                    child = parent + [r]
                    if valid_position(child):
                        children.append(child)
            return children

        def best_children_of(parents: list[Moves], skip_decided: bool = True) -> list[Moves]:
            out: list[Moves] = []
            for mv in parents:
                rec = eval_map.get(str(pos_key(mv)))
                if rec is None:
                    continue
                if skip_decided and rec["label"] in ("w", "l"):
                    continue
                bm = mapped_best_for(mv, rec)
                if bm is None:
                    continue
                child = mv + [bm]
                if valid_position(child):
                    out.append(child)
            return out

        def top_k_per_parent(children: list[Moves], parent_ply: int, k: int) -> list[Moves]:
            # Side to move at `children` is the OPPONENT of whoever played the move from parent -> child.
            # So lower child `value` (STM perspective) means a stronger move by the parent's mover!
            by_parent: dict[str, list[Moves]] = {}
            for mv in children:
                if str(pos_key(mv)) not in eval_map:
                    continue
                by_parent.setdefault(str(pos_key(mv[:parent_ply])), []).append(mv)
            selected: list[Moves] = []
            for lst in by_parent.values():
                lst.sort(key=lambda m: eval_map[str(pos_key(m))]["value"])
                selected.extend(lst[:k])
            return selected

        swap1_firsts = [c["moves"] for c in bb.swap1_scan_candidates()]
        assert len(swap1_firsts) == 36, len(swap1_firsts)
        std2 = [[(7, 7), (7, 6)], [(7, 7), (8, 6)]]
        std26 = bb.standard_26_openings()
        tourney = [c["moves"] for c in bb.gomocup_candidates(10)] + [
            c["moves"] for c in bb.json_candidates("rapfi-balanced-29-v1.json", "rapfi29")
        ]

        if args.profile == "small":
            # Original compact profile (for fast smoke / testing)
            ensure_evaluated(swap1_firsts, args.deep_nodes, "small-swap1-1ply", required=True)
            swap1_2ply = expand_top_replies(swap1_firsts, 4, "small-swap1-2ply-gen", reply_nodes=500_000)
            ensure_evaluated(swap1_2ply, args.std_nodes, "small-swap1-2ply-eval")
            ranked_firsts = sorted(swap1_firsts, key=lambda mv: abs(eval_map[str(pos_key(mv))]["value"]))
            focus_firsts = ranked_firsts[:14] + ([[(7, 7)]] if [(7, 7)] not in ranked_firsts[:14] else [])
            selected_focus_2ply = top_k_per_parent([m for m in swap1_2ply if m[:1] in focus_firsts], 1, 2)
            swap1_3ply = expand_top_replies(selected_focus_2ply, 3, "small-swap1-3ply-gen", reply_nodes=500_000)
            ensure_evaluated(swap1_3ply, args.std_nodes, "small-swap1-3ply-eval")
            ensure_evaluated(best_children_of(swap1_3ply), args.std_nodes, "small-swap1-4ply-eval")

            ensure_evaluated(std2 + std26, args.deep_nodes, "small-std26-3ply", required=True)
            std26_4ply = expand_top_replies(std26, 5, "small-std26-4ply-gen", reply_nodes=500_000)
            ensure_evaluated(std26_4ply, args.std_nodes, "small-std26-4ply-eval")
            std26_5ply = expand_top_replies(top_k_per_parent(std26_4ply, 3, 3), 3, "small-std26-5ply-gen", reply_nodes=500_000)
            ensure_evaluated(std26_5ply, args.std_nodes, "small-std26-5ply-eval")
            ensure_evaluated(best_children_of(top_k_per_parent(std26_5ply, 4, 2)), args.std_nodes, "small-std26-6ply-eval")

            ensure_evaluated(tourney, args.std_nodes, "small-tourney-eval")
            ensure_evaluated(best_children_of(tourney), args.std_nodes, "small-tourney-reply-eval")
            checkpoint_db("small-complete")
            return 0

        # =====================================================================
        # FLAGSHIP PROFILE (~130B-150B nodes, ~2.5-3.2 hours on 48 workers)
        # =====================================================================
        print(
            f"[flagship] starting 5-stage build (workers={args.workers}, "
            f"reply_nodes={args.reply_nodes:,}, max_hours={args.max_hours:.2f})",
            flush=True,
        )

        # --- Stage 1: Core 64 anchors @ 50M nodes ---
        print("\n=== Stage 1/5: Core 64 Anchors (36 Swap1 + 2-ply + 26 Standard) @ 50M nodes ===", flush=True)
        ensure_evaluated(swap1_firsts + std2 + std26, 50_000_000, "s1-core-50M", required=True)
        checkpoint_db("stage1-core-50M")

        # --- Stage 2: Swap1 Deep Tree (1 -> 6 ply) ---
        print("\n=== Stage 2/5: Swap1 Deep Tree (all 36 first moves + balanced Swap1 lines to 6-ply) ===", flush=True)
        swap1_2ply = expand_top_replies(swap1_firsts, 6, "s2-swap1-2ply-gen", skip_decided=False)
        ensure_evaluated(swap1_2ply, 20_000_000, "s2-swap1-2ply-20M")

        ranked_firsts = sorted(swap1_firsts, key=lambda mv: abs(eval_map[str(pos_key(mv))]["value"]))
        focus18 = list(ranked_firsts[:17])
        if [(7, 7)] not in focus18:
            focus18.append([(7, 7)])
        else:
            focus18 = list(ranked_firsts[:18])
        focus18_2ply = top_k_per_parent([m for m in swap1_2ply if m[:1] in focus18], 1, 4)
        swap1_3ply = expand_top_replies(focus18_2ply, 4, "s2-swap1-3ply-gen")
        ensure_evaluated(swap1_3ply, 16_000_000, "s2-swap1-3ply-16M")

        focus12 = list(ranked_firsts[:12])
        if [(7, 7)] not in focus12:
            focus12.append([(7, 7)])
        focus12_2ply = top_k_per_parent([m for m in swap1_2ply if m[:1] in focus12], 1, 3)
        focus12_2ply_keys = {str(pos_key(m)) for m in focus12_2ply}
        focus12_3ply = top_k_per_parent([m for m in swap1_3ply if str(pos_key(m[:2])) in focus12_2ply_keys], 2, 3)
        swap1_4ply = expand_top_replies(focus12_3ply, 3, "s2-swap1-4ply-gen")
        ensure_evaluated(swap1_4ply, 12_000_000, "s2-swap1-4ply-12M")

        swap1_5ply = expand_top_replies(top_k_per_parent(swap1_4ply, 3, 2), 3, "s2-swap1-5ply-gen")
        ensure_evaluated(swap1_5ply, 12_000_000, "s2-swap1-5ply-12M")

        swap1_6ply = expand_top_replies(top_k_per_parent(swap1_5ply, 4, 2), 2, "s2-swap1-6ply-gen")
        ensure_evaluated(swap1_6ply, 10_000_000, "s2-swap1-6ply-10M")
        checkpoint_db("stage2-swap1-deep")

        # --- Stage 3: All 26 Standard Openings Deep Tree (3 -> 8 ply) ---
        print("\n=== Stage 3/5: All 26 Standard Openings Deep Tree (4-ply to 8-ply) ===", flush=True)
        std26_4ply = expand_top_replies(std26, 8, "s3-std26-4ply-gen", skip_decided=False)
        ensure_evaluated(std26_4ply, 20_000_000, "s3-std26-4ply-20M")

        std26_5ply = expand_top_replies(top_k_per_parent(std26_4ply, 3, 5), 5, "s3-std26-5ply-gen")
        ensure_evaluated(std26_5ply, 16_000_000, "s3-std26-5ply-16M")

        std26_6ply = expand_top_replies(top_k_per_parent(std26_5ply, 4, 3), 3, "s3-std26-6ply-gen")
        ensure_evaluated(std26_6ply, 12_000_000, "s3-std26-6ply-12M")

        std26_7ply = expand_top_replies(top_k_per_parent(std26_6ply, 5, 2), 2, "s3-std26-7ply-gen")
        ensure_evaluated(std26_7ply, 10_000_000, "s3-std26-7ply-10M")

        std26_8ply = best_children_of(std26_7ply)
        ensure_evaluated(std26_8ply, 8_000_000, "s3-std26-8ply-8M")
        checkpoint_db("stage3-std26-deep")

        # --- Stage 4: Public Gomocup + Rapfi29 Openings (+1 to +3 ply) ---
        print(f"\n=== Stage 4/5: Gomocup + Rapfi29 Tournament Openings ({len(tourney)} roots, +3 ply) ===", flush=True)
        ensure_evaluated(tourney, 20_000_000, "s4-tourney-root-20M")

        t_p1 = expand_top_replies(tourney, 3, "s4-tourney-p1-gen")
        ensure_evaluated(t_p1, 16_000_000, "s4-tourney-p1-16M", allow_truncate=True)

        # Group by parent length (variable ply roots)
        t_p1_by_parent: dict[str, list[Moves]] = {}
        for mv in t_p1:
            if str(pos_key(mv)) in eval_map:
                t_p1_by_parent.setdefault(str(pos_key(mv[:-1])), []).append(mv)
        top_t_p1: list[Moves] = []
        for lst in t_p1_by_parent.values():
            lst.sort(key=lambda m: eval_map[str(pos_key(m))]["value"])
            top_t_p1.extend(lst[:2])
        if time_left_s() > 300:
            t_p2 = expand_top_replies(top_t_p1, 2, "s4-tourney-p2-gen")
            ensure_evaluated(t_p2, 12_000_000, "s4-tourney-p2-12M", allow_truncate=True)
            t_p2_by_parent: dict[str, list[Moves]] = {}
            for mv in t_p2:
                if str(pos_key(mv)) in eval_map:
                    t_p2_by_parent.setdefault(str(pos_key(mv[:-1])), []).append(mv)
            top_t_p2: list[Moves] = []
            for lst in t_p2_by_parent.values():
                lst.sort(key=lambda m: eval_map[str(pos_key(m))]["value"])
                top_t_p2.extend(lst[:1])
            if time_left_s() > 240:
                ensure_evaluated(best_children_of(top_t_p2), 10_000_000, "s4-tourney-p3-10M", allow_truncate=True)
        checkpoint_db("stage4-tourney-deep")

        # --- Stage 5: Deepen Balanced Core (ply <= 5, |eval| <= 200) to 32M nodes ---
        if time_left_s() > 300:
            print(
                f"\n=== Stage 5/5: Deepen Balanced Core (ply<=5, |eval|<=200) -> 32M nodes "
                f"(remaining {time_left_s()/60:.1f}m) ===",
                flush=True,
            )
            deepen_candidates = [
                rec["moves"]
                for rec in eval_map.values()
                if 1 <= len(rec["moves"]) <= 5
                and rec["label"] == "none"
                and abs(int(rec["value"])) <= 200
                and int(rec["nodes"]) < 32_000_000
            ]
            deepen_candidates.sort(
                key=lambda mv: (len(mv), abs(int(eval_map[str(pos_key(mv))]["value"])))
            )
            ensure_evaluated(deepen_candidates, 32_000_000, "s5-deepen-32M", allow_truncate=True)
            checkpoint_db("stage5-deepen-32M")
        else:
            print(f"[stage5] skipped (remaining {time_left_s()/60:.1f}m)", flush=True)
    finally:
        pool.close()

    print(f"[done] flagship build finished in {(time.monotonic() - t_start)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
