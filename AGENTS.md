# Momoku Agent Tuning & Contribution Guide

Momoku is a standalone C++20 15×15 Freestyle Gomoku search engine with a UCI-like protocol and Rapfi Mix9SVQ NNUE evaluation (value + optional policy). This repository is designed so contributors and coding agents can run Stockfish-style scientific optimization loops and submit verifiable Pull Requests.

## Quick Commands

All cross-platform verification, benchmarking, Pentanomial SPRT matching, SPSA tuning, and PR report generation live in a single zero-dependency CLI: `scripts/momoku_tune.py`.

```bash
# 1. Build (Rapfi Mix9SVQ NNUE AVX2) + run unit/NNUE tests + protocol smoke + bench + ASan/UBSan
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/verify.json

# 2. Deterministic Stockfish-style bench signature (fixed depth 12)
python3 scripts/momoku_tune.py bench --engine build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --depth 12 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4

# 3. Paired alternating A/B speed test (for [perf] patches)
python3 scripts/momoku_tune.py bench-ab --base /tmp/momoku_base --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --rounds 9 --depth 14 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --output /tmp/bench_ab.json

# 4. Stage 1 STC Pentanomial SPRT [0, +8] on stc_tune_256.json, fishtest clock 10+0.1 (auto-scaled by NPS)
python3 scripts/momoku_tune.py match --preset stc --base /tmp/momoku_base --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --output /tmp/stc

# 5. Stage 2 LTC Pentanomial SPRT [0, +8] on HELD-OUT ltc_validate_256.json, fishtest clock 60+0.6
python3 scripts/momoku_tune.py match --preset ltc --base /tmp/momoku_base --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --output /tmp/ltc

# 5b. Independent audit of a match directory: re-judges every game from raw moves, re-derives the
#     pentanomial/LLR/Elo, checks the seeded opening schedule & stopping rule, and (fixed-node only)
#     replays sampled games with the hashed binaries. `match` already runs it once automatically.
python3 scripts/momoku_tune.py verify-games --dir /tmp/stc --replay 16
#     Open /tmp/stc/report.html in a browser: LLR / Elo curves, pentanomial, telemetry, and a
#     15x15 replay of every game (opt in to a separate live renderer with --live-report).

# 6. SPSA parameter tuning (always on STC book, NEVER on LTC book)
python3 scripts/momoku_tune.py spsa --engine build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --category pruning --iterations 40 --pairs-per-iter 8 --output /tmp/spsa

# 7. Check PR guardrails & generate Stockfish-style PR description
python3 scripts/momoku_tune.py pr-check --base-ref origin/master --verify-report /tmp/verify.json --stc-report /tmp/stc/report.json --ltc-report /tmp/ltc/report.json --output /tmp/pr_body.md
```

Set `MOMOKU_NNUE_WEIGHT=/path/to/mix9svqfreestyle_bsmix.bin.lz4` to avoid passing `--nnue` repeatedly. On Windows, use `--preset nnue-avx2` (or `release` for SSE4.1). All presets include NNUE; classical evaluation is selected at runtime by leaving weights unloaded or setting `NNUEFile` to `<internal>`.

## What You Can Optimize

1. **Pruning & Search Threshold Parameters** (`src/search_params.h`, exposed via UCI `tuneparams` & `setoption`):
   - `NNUEValueScale`, `NNUEPruning`, `NNUERazorScale`, `NNUEFutilityScale`, `NNUEMoveCountScale`
   - `RazorMaxDepth`, `RazorBase`, `RazorQuad`, `FutilityMaxDepth`, `FutilityBase`, `FutilitySlope`, `FutilityTtSlope`
   - `IIRCutDepth`, `IIRReduction`, `LMPDepthCoeff`, `LMPBase`, `TrivialPruneDepth`, `DispersedPruneDepth`, `DispersedDistance`, `QSearchQuietLimit`
   - `AspirationMinDepth`, `AspirationDeltaBase`, `AspirationDeltaDiv`
2. **Move Ordering & Selection Weights**:
   - `PolicySelfWeight`, `PolicyOppWeight`, `HistoryThreatDiv`, `HistoryQuietDiv`, `CounterMoveBonus`, `HistoryBonusQuad`, `HistoryBonusLin`, `HistoryBonusBias`
   - Rapfi Mix9SVQ NNUE policy ordering & Policy-LMR: `NNUEPolicyWeight`, `NNUEPolicyMinDepth`, `PolicyLmrBias`, `PolicyLmrScale`, `PolicyLmrMax`
   - 3876-entry CombIndex tables via `PolicyFile` / `EvalFile` (`src/eval.cpp`)
3. **New Search Optimizations & Pruning Mechanisms** (`src/search.cpp`, `src/move.cpp`, `src/history.h`, `src/tt.cpp`):
   - Late Move Reductions (LMR) scaled by depth, moveCount, tactical class, and policy score
   - Continuation History (`cont1History` / `cont2History`) & gravity history tuning
   - Threat-aware extensions & bounded tactical search
4. **Pure Speed / NPS Optimizations** (`src/position.cpp`, `src/move.cpp`, `src/tt.cpp`, `src/nnue.cpp`, `src/nnue/*`):
   - Must keep `bench` node count and signature strictly identical (`No functional change`).

## Stockfish-Style Verification Gates (Mandatory for PRs)

Every PR must represent **one clean, attributable hypothesis** (do not mix unrelated refactors, tuning, and new pruning rules).

| PR Type | Commit Prefix | Required Gates |
|---|---|---|
| **Functional Gain** (search/pruning/ordering/params) | `[feature]` or `[tune]` | 1. `verify --asan` PASS<br>2. **STC** Pentanomial SPRT `[0, +8]` (`stc_tune_256.json`) → `H1_ACCEPTED`<br>3. **Held-out LTC** Pentanomial SPRT `[0, +8]` (`ltc_validate_256.json`) → `H1_ACCEPTED` (default game-clock mode, so speed and per-node cost both count)<br>4. Report old & new `bench` node count + signature |
| **Simplification / Non-Regression** | `[refactor]` | 1. `verify --asan` PASS<br>2. **Held-out LTC** `simplify` SPRT `[-8, +2]` → `H1_ACCEPTED` |
| **Pure Speedup (NFC)** | `[perf]` | 1. `verify --asan` PASS<br>2. `bench-ab --rounds 9` → `non_functional_identical == true` AND median NPS gain `>= +1.5%` |
| **Bugfix** | `[bugfix]` | 1. New regression test in `tests/`<br>2. `verify --asan` PASS (plus `simplify` / `stc` if search output changed) |

## Automatic Evaluation Procedure (branch vs `master`)

Agents evaluating any branch (their own or a contributor's) run this loop end to end without asking, and
only report once every required SPRT has **reached a bound**.

1. **Build the baseline from `master` in an isolated worktree** (never reuse a stale binary):
   ```bash
   git fetch origin && git worktree add /tmp/momoku-base origin/master
   (cd /tmp/momoku-base && cmake --preset linux-nnue-avx2 && cmake --build --preset linux-nnue-avx2-build -j)
   ```
   Build the candidate from the branch the same way (`build/cmake/linux-nnue-avx2/bin/release/momok_*_nnue_release`).
2. **Classify the change with the bench signature** (`bench --depth 12` with NNUE, base vs cand):
   - identical signature -> *no functional change*: run `bench-ab --rounds 9`; a `[perf]` PR needs a median
     NPS gain >= +1.5%. If the change also touched protocol / time handling, add step 4's `simplify` gate.
   - different signature -> *functional change*: run step 3.
3. **Functional gate**: `match --preset stc` (clock 10+0.1, `[0, +8]`), and only after `H1_ACCEPTED`,
   `match --preset ltc` (clock 60+0.6, `[0, +8]`, held-out book). Both use the default `--mode clock`.
4. **Non-regression gate** (`[refactor]`, protocol/time-management changes, or when the baseline cannot
   play the candidate's mode): `match --preset simplify` (`[-8, +2]`). `match` refuses clock mode if
   `master` predates `go btime/wtime` support; then use `--mode movetime` (both sides search a fixed
   250 ms per move), as in the first evaluation of the time-management PR. New runs record the baseline clock probe. For an older report without the probe, pass
   `pr-check --legacy-clock-base <trusted-baseline-binary>` to check its digest and probe it locally.
5. **Run settings**: `--workers 48` on a 104-thread host (never more than half the logical CPUs; check
   `uptime` first and lower it if the box is busy), presets' default caps (`stc` 10000 pairs, `ltc`/`simplify`
   8000 pairs), `Threads=1`. Do not stop a match by hand and do not restart it with a new seed to get a
   different answer; the only valid conclusions are the LLR bounds.
6. **When to conclude**: as soon as `match` exits. `H1_ACCEPTED` = gate passed, `H0_REJECTED` = gate
   failed (discard or revise), `INCONCLUSIVE` = cap reached without a decision, which is **not** a pass.
   Then confirm `verify-games` (auto-run by `match`) is `PASS`, open `report.html`, and report: status,
   LLR, Elo ± CI, pentanomial, number of games, wall time, and the report path.

**Expected length** (analytical/Monte-Carlo of `[0, +8]` SPRT on mature NNUE variance `sigma_STC ≈ 145`, `sigma_LTC ≈ 111`):

| True gain | STC `[0, +8]` median pairs | LTC `[0, +8]` median pairs |
|---|---|---|
| 0 Elo | 1200-2000 | 800-1300 |
| +5 Elo | 1600-3500 | 1100-2400 |
| +8 Elo | 1200-2000 | 800-1300 |
| +15 Elo | 450-850 | 320-600 |

Calibration point, `feat/auditable-match-report` vs `master` (2026-12-02, NNUE, `simplify`, movetime
250 ms, 48 workers): `H1_ACCEPTED` after **472 pairs / 944 games in 201 s**, Elo +7.4 ± 17.2,
pentanomial `[61, 22, 293, 28, 68]` (62% WL/DD). Wall-time budget with 48 workers: about 45 s per 100
pairs at movetime 250 ms, about 1.5 min per 100 pairs at STC 10+0.1, and about 9 min per 100 pairs at
LTC 60+0.6, so a typical STC+LTC evaluation finishes within 1-3 hours.

## Hard Rules (Anti-Gaming Guardrails)

- **NEVER weaken or remove tests** in `tests/` to make a change pass.
- **NEVER modify frozen opening books** in `bench/openings/`.
- **NEVER use `bench/openings/ltc_validate_256.json` during SPSA or iterative tuning** — it is strictly held-out for final PR validation.
- **NEVER bump `VERSION`** in contributor PRs (maintainers bump `VERSION` only on release).
- **NEVER download model weights automatically** — always use local weights provided via `MOMOKU_NNUE_WEIGHT` or `--nnue`.
- **Zero faults allowed**: any illegal move, crash, timeout, or node-budget overrun invalidates a match immediately; a time forfeit in clock mode scores as a loss and fails the audit.
- **Time controls follow Fishtest**: gate matches run a real game clock (`--mode clock`, STC 10+0.1 / LTC 60+0.6) scaled by the measured NPS (`REFERENCE_NPS` in `scripts/momoku_tune.py`). `--mode nodes` is only for deterministic debugging / replay, never as the final gate. Engines always run with `Threads=1` (multi-threaded search is not validated).
- For a performance gate, run the candidate harness's `verify --worktree /tmp/momoku-base --preset <preset> --output /tmp/base-verify.json` on the clean checkout of `--base-ref`, then `verify --asan` on the clean candidate.
  Supply `--base-verify-report /tmp/base-verify.json`, `--verify-report` and `--bench-ab-report` to `pr-check`. Both builds, weight digests, sampled NNUE modes and compiler settings must match the intended comparison.
  Declare an intentional NNUE ISA change with e.g. `--isa-comparison AVX512 AVX512VNNI`; this only relaxes ISA equality.
- **Never hand-edit match artifacts** (`games.jsonl`, `report.json`, `audit.json`). Every match directory cited in a PR must pass `verify-games` (`pr-check` re-runs it and blocks on `FAIL`); attach the generated `report.html` so reviewers can inspect curves and replay games.
- **Check `docs/ARCHITECTURE.md` and `bench/experiments.md` first** to avoid re-testing already rejected ideas (e.g., Correction History, NMP, ProbCut, FHR, Rapfi LMP/RFP/QVCF, 4-ply ContHist, child TT prefetch, MovePicker/NodeType template explosion).
- When tuning parameters via `setoption`/SPSA, promote winning values into `src/search_params.h` defaults before running the final held-out LTC gate and opening the PR.
- **Maintainer Authority**: PRs are reviewed and merged by repository maintainers (`.github/CODEOWNERS`) after independent verification (`scripts/momoku_tune.py review-pr`) on a private blind-test opening book. Never self-approve or bypass review gates.
