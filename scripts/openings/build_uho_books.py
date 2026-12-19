#!/usr/bin/env python3
"""Build Rapfi-verified UHO (Unbalanced Human-like Openings) books for Momoku.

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
import hashlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_books as bb  # noqa: E402

NBEST_RE = re.compile(r"^MESSAGE\s+\((\d+)\)\s+([+-]?\d+)\s*\|\s*\d+-\d+\s*\|\s*([A-Oa-o])(\d{1,2})\b")

# Default calibrated UHO windows (Rapfi Mix9SVQ centipawn scale, 200*ln(p/(1-p))).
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
    pool: bb.RapfiPool,
    rule: str,
    roots: list[tuple[str, bb.Moves]],
    rollouts: int,
    min_cp: int,
    max_cp: int,
    drift: int,
    seed: int,
    rollout_nodes: int = 30_000,
    branch_nodes: int = 100_000,
) -> list[dict[str, Any]]:
    """Generate realistic UHO openings via temperature-sampled YXNBEST rollouts."""
    if rollouts <= 0 or not roots:
        return []

    pre_lo = max(15, min_cp - 25)
    pre_hi = max_cp + drift

    def run_rollout(eng: bb.Rapfi, r_idx: int) -> list[dict[str, Any]]:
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
            cands = rapfi_nbest(eng, moves, k=5, nodes=rollout_nodes)
            legal = [
                (mv, ev)
                for mv, ev in cands
                if bb.valid(moves + [mv], rule=rule) and abs(ev) < max_cp + 120
            ]
            if not legal:
                return []
            # Soft rank weights favoring natural strong moves with realistic inaccuracies
            top = legal[:4]
            weights = [0.40, 0.30, 0.20, 0.10][: len(top)]
            mv, _ = lrng.choices(top, weights=weights, k=1)[0]
            moves.append(mv)

        # Final branching ply: inspect top-8 moves and keep moves near the UHO window.
        cands = rapfi_nbest(eng, moves, k=8, nodes=branch_nodes)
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

    lists = pool.run(run_rollout, list(range(rollouts)), f"uho-natural-{rule}")
    out: list[dict[str, Any]] = []
    for lst in lists:
        out.extend(lst)
    return out


def screen_uho(
    pool: bb.RapfiPool,
    cands: list[dict[str, Any]],
    screen_nodes: int,
) -> list[int]:
    """Fast Stage-0 single-move Rapfi screen to discard wildly out-of-band candidates cheaply."""
    def probe(eng: bb.Rapfi, cand: dict[str, Any]) -> int:
        e0, _ = eng.search(cand["moves"], screen_nodes)
        return e0

    return pool.run(probe, cands, f"screen-{screen_nodes // 1000}k")


def verify_uho(
    pool: bb.RapfiPool,
    cands: list[dict[str, Any]],
    n1: int,
    n2: int,
    min_cp: int,
    max_cp: int,
    drift: int,
) -> list[dict[str, Any]]:
    """Two-stage Rapfi verification filtering out positions outside [min_cp, max_cp] before n2."""

    def check(eng: bb.Rapfi, cand: dict[str, Any]) -> dict[str, Any]:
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
                    # Reject any item locked to a different split.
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

        # First decide how many items to take from each stratum proportionally to stratum size.
        strata_sizes = {k: len(by_s[k]) for k in strata_keys}
        strata_take = _apportion_counts(total_need, strata_sizes, caps=strata_sizes)

        # Split each stratum across active books proportionally to remaining book targets.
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=bb.SUPPORTED_RULES, default="freestyle")
    ap.add_argument("--rapfi", type=Path, default=bb.DEFAULT_RAPFI)
    ap.add_argument("--rapfi-dir", type=Path, default=bb.DEFAULT_RAPFI_DIR)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--work", type=Path, default=Path("/tmp/momoku-uho-openings"))
    ap.add_argument("--min-cp", type=int, default=None, help="Minimum |Rapfi eval| in cp (rule-specific default)")
    ap.add_argument("--max-cp", type=int, default=None, help="Maximum |Rapfi eval| in cp (rule-specific default)")
    ap.add_argument("--drift", type=int, default=50, help="Max |e1 - e2| drift between nodes1 and nodes2")
    ap.add_argument("--nodes1", type=int, default=1_000_000)
    ap.add_argument("--nodes2", type=int, default=4_000_000)
    ap.add_argument("--screen-nodes", type=int, default=120_000, help="Fast Stage-0 screen nodes (0 disables)")
    ap.add_argument("--verify-per-sign", type=int, default=0, help="Cap fresh 1M/4M verifications per sign after Stage-0 (0=all)")
    ap.add_argument("--verify-multiplier", type=float, default=0.0, help="If >0, cap fresh per-sign verifications to mult * remaining_shortfall")
    ap.add_argument("--rollouts", type=int, default=2200, help="Number of natural YXNBEST rollout seeds")
    ap.add_argument("--rollout-nodes", type=int, default=30_000)
    ap.add_argument("--branch-nodes", type=int, default=100_000)
    ap.add_argument("--opengen", type=int, default=1600, help="Broad geometric Rapfi opengen filler count")
    ap.add_argument("--gen-nodes", type=int, default=500_000)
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

    args.rapfi_dir = args.rapfi_dir.resolve()
    executable = args.rapfi_dir / args.rapfi
    if args.rapfi.parent == Path(".") or not executable.is_file():
        executable = Path(shutil.which(str(args.rapfi)) or executable)
    args.rapfi = executable.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_openings_dir = (REPO / "bench" / "openings").resolve()
    stc_path = out_dir / f"stc_uho_{rule}.json"
    ltc_path = out_dir / f"ltc_uho_{rule}.json"
    # Only exclude a target split from the generic forbidden scan when it is being rebuilt.
    # Unrebuilt splits (size == 0) remain fully excluded, and all official repo books are always scanned.
    rebuild_targets: set[Path] = set()
    if args.stc > 0:
        rebuild_targets.add(stc_path.resolve())
        rebuild_targets.add((repo_openings_dir / f"stc_uho_{rule}.json").resolve())
    if args.ltc > 0:
        rebuild_targets.add(ltc_path.resolve())
        rebuild_targets.add((repo_openings_dir / f"ltc_uho_{rule}.json").resolve())
    forbidden = load_all_existing_book_keys([repo_openings_dir, out_dir], rebuild_targets)

    verifier = bb.verifier_identity(args.rapfi, args.rapfi_dir)
    expected_nodes = [args.nodes1, args.nodes2]
    ver_meta = {"engine": "Rapfi, 1 thread", "rule": rule, "nodes": expected_nodes, "verifier": verifier}

    ver_cache_path = args.work / f"uho_verified_{rule}_{args.nodes1}_{args.nodes2}.json"
    cache: dict[tuple, list[int | None]] = {}
    if ver_cache_path.exists():
        raw_ver = json.loads(ver_cache_path.read_text(encoding="utf-8"))
        if isinstance(raw_ver, dict) and bb.verification_matches(raw_ver.get("verification"), verifier, expected_nodes, rule=rule):
            for prev in raw_ver.get("results", []):
                mv = [tuple(m) for m in prev["moves"]]
                cache[bb.canonical(mv)] = prev["eval"]
            print(f"[uho:{rule}] loaded {len(cache)} cached verifications", flush=True)

    # Lock existing STC/LTC memberships so historical STC/LTC openings can NEVER cross-migrate.
    preserved: dict[str, list[dict[str, Any]]] = {"stc": [], "ltc": []}
    locked_keys: dict[str, set[tuple]] = {"stc": set(), "ltc": set()}
    if args.preserve_existing:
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
                    if (bname == "stc" and args.stc > 0) or (bname == "ltc" and args.ltc > 0):
                        preserved[bname].append(
                            {
                                "moves": mv,
                                "category": item.get("category", "uho_natural"),
                                "source": item.get("source", f"preserved-{bname}"),
                            }
                        )
                        if reuse_eval and key not in cache:
                            ev = item.get("rapfi_eval")
                            if isinstance(ev, list) and len(ev) == 2 and all(type(x) is int for x in ev):
                                cache[key] = list(ev)
                    else:
                        forbidden.add(key)
        if locked_keys["stc"] or locked_keys["ltc"]:
            print(
                f"[uho:{rule}] locked existing memberships: stc={len(locked_keys['stc'])}, ltc={len(locked_keys['ltc'])}",
                flush=True,
            )

    print(f"[uho:{rule}] window=[{min_cp}, {max_cp}] drift<={args.drift} excluding {len(forbidden)} existing D4 keys", flush=True)

    nat_meta = {
        "rule": rule,
        "verifier": verifier,
        "rollouts": args.rollouts,
        "rollout_nodes": args.rollout_nodes,
        "branch_nodes": args.branch_nodes,
        "min_cp": min_cp,
        "max_cp": max_cp,
        "drift": args.drift,
        "seed": args.seed,
    }
    nat_cache = args.work / f"uho_nat_{rule}_r{args.rollouts}_{min_cp}_{max_cp}_s{args.seed}.json"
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
        roots = build_natural_roots(rule)
        print(f"[uho:{rule}] running {args.rollouts} natural YXNBEST rollouts from {len(roots)} roots ({args.workers} workers)...", flush=True)
        pool = bb.RapfiPool(args.rapfi, args.rapfi_dir, args.workers, rule=rule)
        try:
            nat_cands = generate_natural_uho_candidates(
                pool, rule, roots, args.rollouts, min_cp, max_cp, args.drift, args.seed,
                rollout_nodes=args.rollout_nodes, branch_nodes=args.branch_nodes,
            )
        finally:
            pool.close()
        _assert_verifier_unchanged(args.rapfi, args.rapfi_dir, verifier)
        nat_cache.write_text(json.dumps({"meta": nat_meta, "candidates": nat_cands}), encoding="utf-8")

    og_cands: list[dict[str, Any]] = []
    if args.opengen > 0:
        og_meta = {
            "rule": rule,
            "verifier": verifier,
            "opengen": args.opengen,
            "gen_nodes": args.gen_nodes,
            "balance_window": max_cp,
        }
        og_cache = args.work / f"uho_og_{rule}_{args.opengen}_w{max_cp}.json"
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
            print(f"[uho:{rule}] running Rapfi opengen x{args.opengen} (window={max_cp})...", flush=True)
            raw_og = bb.opengen_candidates(
                args.rapfi, args.rapfi_dir, args.opengen, args.workers, args.gen_nodes,
                balance_window=max_cp, rule=rule,
            )
            for c in raw_og:
                c["category"] = "uho_opengen"
            og_cands = raw_og
            _assert_verifier_unchanged(args.rapfi, args.rapfi_dir, verifier)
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

    # Optional Stage-0 fast screen on unverified candidates to avoid spending 1M/4M nodes on wild outliers.
    unverified = [c for c in unique if bb.canonical(c["moves"]) not in cache]
    screen_passed_keys: set[tuple] | None = None
    if args.screen_nodes > 0 and unverified:
        screen_cache_path = args.work / f"uho_screen_{rule}_{args.screen_nodes}.json"
        screen_cache: dict[tuple, int] = {}
        if screen_cache_path.exists():
            raw_sc = json.loads(screen_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw_sc, dict) and raw_sc.get("verifier") == verifier and raw_sc.get("nodes") == args.screen_nodes:
                for item in raw_sc.get("items", []):
                    screen_cache[bb.canonical([tuple(m) for m in item["moves"]])] = int(item["e0"])
        to_screen = [c for c in unverified if bb.canonical(c["moves"]) not in screen_cache]
        if to_screen:
            print(f"[uho:{rule}] Stage-0 screening {len(to_screen)} candidates @ {args.screen_nodes:,} nodes...", flush=True)
            pool = bb.RapfiPool(args.rapfi, args.rapfi_dir, args.workers, rule=rule)
            try:
                e0_vals = screen_uho(pool, to_screen, args.screen_nodes)
            finally:
                pool.close()
            for c, e0 in zip(to_screen, e0_vals):
                screen_cache[bb.canonical(c["moves"])] = e0
            _assert_verifier_unchanged(args.rapfi, args.rapfi_dir, verifier)
            screen_cache_path.write_text(
                json.dumps(
                    {
                        "verifier": verifier,
                        "nodes": args.screen_nodes,
                        "items": [{"moves": [list(m) for m in c["moves"]], "e0": screen_cache[bb.canonical(c["moves"])]} for c in unverified if bb.canonical(c["moves"]) in screen_cache],
                    }
                ),
                encoding="utf-8",
            )
        s0_lo = max(15, min_cp - 10)
        s0_hi = max_cp + 10
        pos_s0 = [c for c in unverified if s0_lo <= screen_cache.get(bb.canonical(c["moves"]), 0) <= s0_hi]
        neg_s0 = [c for c in unverified if s0_lo <= -screen_cache.get(bb.canonical(c["moves"]), 0) <= s0_hi]
        srng = random.Random(args.seed + 77)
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
                target_sign = (args.stc + args.ltc + 1) // 2
                pos_short = max(0, target_sign - cur_pos_ok)
                neg_short = max(0, target_sign - cur_neg_ok)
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
        screen_passed_keys = {bb.canonical(c["moves"]) for c in pos_s0 + neg_s0}

    need_verify = []
    for c in unique:
        key = bb.canonical(c["moves"])
        ev = cache.get(key)
        if ev is None:
            if screen_passed_keys is None or key in screen_passed_keys:
                need_verify.append(c)
        elif ev[1] is None and ev[0] is not None and min_cp <= abs(ev[0]) <= max_cp:
            need_verify.append(c)

    if need_verify:
        print(f"[uho:{rule}] verifying {len(need_verify)} candidates @ {args.nodes1:,}/{args.nodes2:,} nodes...", flush=True)
        pool = bb.RapfiPool(args.rapfi, args.rapfi_dir, args.workers, rule=rule)
        try:
            chunk_sz = 500
            for start in range(0, len(need_verify), chunk_sz):
                chunk = need_verify[start : start + chunk_sz]
                fresh = verify_uho(pool, chunk, args.nodes1, args.nodes2, min_cp, max_cp, args.drift)
                _assert_verifier_unchanged(args.rapfi, args.rapfi_dir, verifier)
                for r in fresh:
                    cache[bb.canonical(r["moves"])] = r["eval"]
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
                    f"  [ckpt:{rule}] {min(start + chunk_sz, len(need_verify))}/{len(need_verify)} "
                    f"saved (total_ok={p_ok + n_ok}: black_adv={p_ok}, white_adv={n_ok})",
                    flush=True,
                )
                target_sign = (args.stc + args.ltc + 1) // 2
                if target_sign > 0 and p_ok >= target_sign and n_ok >= target_sign:
                    print(
                        f"  [ckpt:{rule}] target {target_sign}/{target_sign} reached early — stopping verification!",
                        flush=True,
                    )
                    break
        finally:
            pool.close()

    results = []
    for c in unique:
        key = bb.canonical(c["moves"])
        if key not in cache:
            continue
        ev = cache[key]
        results.append({**c, "eval": ev, "ok": uho_eval_passes(ev, min_cp, max_cp, args.drift)})
    _assert_verifier_unchanged(args.rapfi, args.rapfi_dir, verifier)
    ver_cache_path.write_text(json.dumps({"verification": ver_meta, "results": results}), encoding="utf-8")

    ok = [r for r in results if r["ok"]]
    pos_ok = sum(1 for r in ok if r["eval"][1] > 0)
    neg_ok = sum(1 for r in ok if r["eval"][1] < 0)
    print(f"[uho:{rule}] verified ok={len(ok)}/{len(results)} (black_adv={pos_ok}, white_adv={neg_ok})", flush=True)

    sizes = {"stc": args.stc, "ltc": args.ltc}
    books = assemble_uho(
        ok,
        sizes,
        args.seed,
        forbidden,
        preserved=preserved if args.preserve_existing else None,
        locked_keys=locked_keys if args.preserve_existing else None,
    )
    for name, need in sizes.items():
        if need > 0 and len(books[name]) < need:
            raise SystemExit(
                f"Only {len(books[name])} verified UHO openings assembled for '{name}' "
                f"(< {need} needed; black_adv={pos_ok}, white_adv={neg_ok}); increase --rollouts or --opengen."
            )

    meta = {
        **ver_meta,
        "book_style": "uho",
        "min_cp": min_cp,
        "max_cp": max_cp,
        "drift": args.drift,
        "rapfi_eval_perspective": "black",
        "builder": "scripts/openings/build_uho_books.py",
        "seed": args.seed,
    }
    common = (
        f"UHO biased 15x15 {rule} openings (realistic YXNBEST rollouts from 26 standard / Gomocup / Swap1 roots "
        f"+ stratified Rapfi opengen), verified by Rapfi at {args.nodes1:,} and {args.nodes2:,} nodes in "
        f"|eval| in [{min_cp}, {max_cp}] cp (same sign, drift <= {args.drift}), 50/50 Black/White zero-mean balanced, "
        "D4-deduplicated and disjoint from all existing balanced and cross-split books."
    )
    if args.stc > 0:
        bb.write_book(stc_path, f"stc-uho-{rule}", books["stc"], "UHO STC SPRT + SPSA tuning book. " + common, meta, rule=rule)
    if args.ltc > 0:
        bb.write_book(ltc_path, f"ltc-uho-{rule}", books["ltc"], "HELD-OUT UHO LTC validation book (never tune on it). " + common, meta, rule=rule)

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


if __name__ == "__main__":
    raise SystemExit(main())
