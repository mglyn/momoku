# Momoku Agent Tuning & Contribution Guide

Momoku is a standalone C++20 15×15 Freestyle Gomoku search engine with a UCI-like protocol and Rapfi Mix9SVQ NNUE evaluation (value + optional policy). This repository is designed so contributors and coding agents can run Stockfish-style scientific optimization loops and submit verifiable Pull Requests.

## Quick Commands

All cross-platform verification, benchmarking, Pentanomial SPRT matching, SPSA tuning, and PR report generation live in a single zero-dependency CLI: `scripts/momoku_tune.py`.

```bash
# 1. Build (Rapfi Mix9SVQ NNUE AVX2) + run unit/NNUE tests + protocol smoke + bench + ASan/UBSan
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/verify.json

# 2. Deterministic Stockfish-style bench signature (fixed depth 12)
python3 scripts/momoku_tune.py bench --engine build/nnue/AVX2/release/momok_0.0.9_nnue_release --depth 12 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4

# 3. Paired alternating A/B speed test (for [perf] patches)
python3 scripts/momoku_tune.py bench-ab --base /tmp/momoku_base --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release --rounds 9 --depth 14 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --output /tmp/bench_ab.json

# 4. Stage 1 STC Pentanomial SPRT [0, +20] on stc_tune_256.json, fishtest clock 10+0.1 (auto-scaled by NPS)
python3 scripts/momoku_tune.py match --preset stc --base /tmp/momoku_base --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --output /tmp/stc

# 5. Stage 2 LTC Pentanomial SPRT [0, +15] on HELD-OUT ltc_validate_256.json, fishtest clock 60+0.6
python3 scripts/momoku_tune.py match --preset ltc --base /tmp/momoku_base --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --output /tmp/ltc

# 5b. Independent audit of a match directory: re-judges every game from raw moves, re-derives the
#     pentanomial/LLR/Elo, checks the seeded opening schedule & stopping rule, and (fixed-node only)
#     replays sampled games with the hashed binaries. `match` already runs it once automatically.
python3 scripts/momoku_tune.py verify-games --dir /tmp/stc --replay 16
#     Open /tmp/stc/report.html in a browser: LLR / Elo curves, pentanomial, telemetry, and a
#     15x15 replay of every game (live-refreshing while the match is still running).

# 6. SPSA parameter tuning (always on STC book, NEVER on LTC book)
python3 scripts/momoku_tune.py spsa --engine build/nnue/AVX2/release/momok_0.0.9_nnue_release --category pruning --iterations 40 --pairs-per-iter 8 --output /tmp/spsa

# 7. Check PR guardrails & generate Stockfish-style PR description
python3 scripts/momoku_tune.py pr-check --base-ref origin/master --verify-report /tmp/verify.json --stc-report /tmp/stc/report.json --ltc-report /tmp/ltc/report.json --output /tmp/pr_body.md
```

Set `MOMOKU_NNUE_WEIGHT=/path/to/mix9svqfreestyle_bsmix.bin.lz4` to avoid passing `--nnue` repeatedly. On Windows, use `--preset nnue-avx2` (or `release` for classical).

## What You Can Optimize

1. **Pruning & Search Threshold Parameters** (`src/search_params.h`, exposed via UCI `tuneparams` & `setoption`):
   - `NNUEValueScale`, `NNUEPruning`, `NNUERazorScale`, `NNUEFutilityScale`, `NNUEMoveCountScale`
   - `RazorMaxDepth`, `RazorBase`, `RazorQuad`, `FutilityMaxDepth`, `FutilityBase`, `FutilityQuad`
   - `IIRCutDepth`, `IIRReduction`, `LMPDepthCoeff`, `LMPBase`, `TrivialPruneDepth`, `DispersedPruneDepth`, `DispersedDistance`, `QSearchQuietLimit`
   - `AspirationMinDepth`, `AspirationDeltaBase`, `AspirationDeltaDiv`
2. **Move Ordering & Selection Weights**:
   - `PolicySelfWeight`, `PolicyOppWeight`, `HistoryThreatDiv`, `HistoryQuietDiv`, `CounterMoveBonus`, `HistoryBonusQuad`, `HistoryBonusLin`, `HistoryBonusBias`
   - Rapfi Mix9SVQ NNUE policy ordering: `NNUEPolicyWeight`, `NNUEPolicyMinDepth`
   - 3876-entry CombIndex tables via `PolicyFile` / `EvalFile` (`src/eval.cpp`)
3. **New Search Optimizations & Pruning Mechanisms** (`src/search.cpp`, `src/move.cpp`, `src/history.h`, `src/tt.cpp`):
   - Late Move Reductions (LMR) scaled by depth, moveCount, tactical class, and history score
   - Killer moves / Continuation History / Gravity history tuning
   - Threat-aware extensions (single-reply / forcing threat extensions) & refined VCF/qsearch
   - MovePicker candidate maintenance or staged tactical/quiet generation
4. **Pure Speed / NPS Optimizations** (`src/position.cpp`, `src/move.cpp`, `src/tt.cpp`, `src/rapfi_bridge.cpp`):
   - Must keep `bench` node count and signature strictly identical (`No functional change`).

## Stockfish-Style Verification Gates (Mandatory for PRs)

Every PR must represent **one clean, attributable hypothesis** (do not mix unrelated refactors, tuning, and new pruning rules).

| PR Type | Commit Prefix | Required Gates |
|---|---|---|
| **Functional Gain** (search/pruning/ordering/params) | `[feature]` or `[tune]` | 1. `verify --asan` PASS<br>2. **STC** Pentanomial SPRT `[0, +20]` (`stc_tune_256.json`) → `H1_ACCEPTED`<br>3. **Held-out LTC** Pentanomial SPRT `[0, +15]` (`ltc_validate_256.json`) → `H1_ACCEPTED` (default game-clock mode, so speed and per-node cost both count)<br>4. Report old & new `bench` node count + signature |
| **Simplification / Non-Regression** | `[refactor]` | 1. `verify --asan` PASS<br>2. **Held-out LTC** `simplify` SPRT `[-15, +2]` → `H1_ACCEPTED` |
| **Pure Speedup (NFC)** | `[perf]` | 1. `verify --asan` PASS<br>2. `bench-ab --rounds 9` → `non_functional_identical == true` AND median NPS gain `>= +1.5%` |
| **Bugfix** | `[bugfix]` | 1. New regression test in `tests/`<br>2. `verify --asan` PASS (plus `simplify` / `stc` if search output changed) |

## Hard Rules (Anti-Gaming Guardrails)

- **NEVER weaken or remove tests** in `tests/` to make a change pass.
- **NEVER modify frozen opening books** in `bench/openings/`.
- **NEVER use `bench/openings/ltc_validate_256.json` during SPSA or iterative tuning** — it is strictly held-out for final PR validation.
- **NEVER bump `VERSION`** in contributor PRs (maintainers bump `VERSION` only on release).
- **NEVER download model weights automatically** — always use local weights provided via `MOMOKU_NNUE_WEIGHT` or `--nnue`.
- **Zero faults allowed**: any illegal move, crash, timeout, or node-budget overrun invalidates a match immediately; a time forfeit in clock mode scores as a loss and fails the audit.
- **Time controls follow Fishtest**: gate matches run a real game clock (`--mode clock`, STC 10+0.1 / LTC 60+0.6) scaled by the measured NPS (`REFERENCE_NPS` in `scripts/momoku_tune.py`). `--mode nodes` is only for deterministic debugging / replay, never as the final gate. Engines always run with `Threads=1` (multi-threaded search is not validated).
- **Never hand-edit match artifacts** (`games.jsonl`, `report.json`, `audit.json`). Every match directory cited in a PR must pass `verify-games` (`pr-check` re-runs it and blocks on `FAIL`); attach the generated `report.html` so reviewers can inspect curves and replay games.
- **Check `bench/experiments.md` first** to avoid re-testing already rejected ideas (e.g., child TT prefetch, MovePicker/NodeType template explosion).
- When tuning parameters via `setoption`/SPSA, promote winning values into `src/search_params.h` defaults before running the final held-out LTC gate and opening the PR.
- **Maintainer Authority**: PRs are reviewed and merged by repository maintainers (`.github/CODEOWNERS`) after independent verification (`scripts/momoku_tune.py review-pr`) on a private blind-test opening book. Never self-approve or bypass review gates.
