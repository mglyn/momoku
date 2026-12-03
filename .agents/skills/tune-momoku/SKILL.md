---
name: tune-momoku
description: End-to-end Stockfish-style tuning, search optimization, Pentanomial SPRT verification, and PR creation workflow for Momoku (with Rapfi Mix9SVQ NNUE).
---

# Momoku Agent Tuning & PR Workflow

Use this skill whenever asked to tune parameters (pruning thresholds, move ordering / policy weights), implement search/pruning optimizations, improve NPS, and open a verified Pull Request in `momoku`.

## Step 0: Read Constraints & Check Environment

1. Read `AGENTS.md` and `bench/experiments.md`.
2. Ensure the working tree is clean and create a dedicated feature branch from `master`:
   ```bash
   git checkout -b tune/<short-topic>
   ```
3. Confirm Rapfi NNUE weight path (use local file; **never download weights**):
   - Default local path: `../third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4` or `$MOMOKU_NNUE_WEIGHT`.

## Step 1: Freeze Baseline Binary & Signature

Build the unmodified baseline and copy its binary + shared library to `/tmp/momoku-base/` so `base` and `cand` can be compared fairly even after you edit `src/`:

```bash
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --output /tmp/momoku-base/verify.json
mkdir -p /tmp/momoku-base
cp build/nnue/AVX2/release/momok_*_nnue_release build/nnue/AVX2/release/libmomoku_rapfi.so /tmp/momoku-base/
```
Record the baseline binary path (`/tmp/momoku-base/momok_0.0.9_nnue_release`) and its exact `bench_nnue` node count and signature.

## Step 2: Choose Optimization Track & Iterate

Pick **one** clear, attributable hypothesis per PR:

### Track A — Parameter Tuning (Pruning Thresholds / Ordering Weights)
1. Inspect available parameters:
   ```bash
   printf "tuneparams\nquit\n" | /tmp/momoku-base/momok_0.0.9_nnue_release
   ```
2. Run SPSA on the STC book (`bench/openings/stc_tune_256.json` ONLY — never touch LTC during tuning):
   ```bash
   python3 scripts/momoku_tune.py spsa \
     --engine /tmp/momoku-base/momok_0.0.9_nnue_release \
     --category pruning \
     --mode nodes --nodes 8000 \
     --iterations 40 --pairs-per-iter 8 \
     --output /tmp/momoku-exp/spsa
   ```
3. Promote the winning defaults into `src/search_params.h`, rebuild, and proceed to Step 3.

### Track B — Search Optimization / New Pruning Mechanism
Examples: LMR, Killer Moves, Continuation History, NNUE Policy move ordering (`NNUEPolicyWeight`), threat extensions, refined forward pruning or VCF qsearch.
1. Implement the minimal, clean C++ change in `src/`.
2. Format with `clang-format -i` on modified files.
3. Run fast correctness & quick screen (`verify`, then `match --preset quick`, a 5+0.05 clock).
4. If quick screen is negative or neutral, revert or revise your hypothesis and log what happened; do not keep noisy/regressing changes.

### Track C — Pure Speedup (Non-Functional Change, `[perf]`)
1. Implement the speed optimization in `src/`.
2. Run `verify --asan` and `bench-ab --rounds 9`:
   ```bash
   python3 scripts/momoku_tune.py bench-ab \
     --base /tmp/momoku-base/momok_0.0.9_nnue_release \
     --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release \
     --rounds 9 --depth 14 \
     --output /tmp/momoku-exp/bench_ab.json
   ```
3. Accept ONLY if `non_functional_identical == true` AND median NPS delta >= `+1.5%`.

## Step 3: Stockfish-Style Two-Stage Gate (STC → Held-Out LTC)

For any functional change (Track A or Track B):

1. **Correctness + Sanitizers**:
   ```bash
   python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/momoku-exp/verify.json
   ```
2. **Stage 1 — STC Pentanomial SPRT** (`[0, +20]` on `stc_tune_256.json`, Fishtest clock 10+0.1 auto-scaled by NPS):
   ```bash
   python3 scripts/momoku_tune.py match --preset stc \
     --base /tmp/momoku-base/momok_0.0.9_nnue_release \
     --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release \
     --output /tmp/momoku-exp/stc
   ```
   Require `H1_ACCEPTED` (zero faults). If `H0_REJECTED`, stop and discard/revise.
3. **Stage 2 — Held-Out LTC Pentanomial SPRT** (`[0, +15]` on `ltc_validate_256.json`):
   - Both stages use the default game-clock mode (`--mode clock`), so NPS changes, pruning efficiency and time management all count, exactly like Fishtest. `--mode nodes` is only for deterministic debugging.
   ```bash
   python3 scripts/momoku_tune.py match --preset ltc \
     --base /tmp/momoku-base/momok_0.0.9_nnue_release \
     --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release \
     --output /tmp/momoku-exp/ltc
   ```
   Require `H1_ACCEPTED` (zero faults) before opening a PR.

## Step 3b: Audit & Inspect the Match Evidence

Each `match --output <dir>` writes `games.jsonl` (every move + per-move depth/score/nodes/time/PV),
`report.json`, `audit.json` and a self-contained `report.html`. Before trusting any result:

```bash
python3 scripts/momoku_tune.py verify-games --dir /tmp/momoku-exp/stc --replay 16
python3 scripts/momoku_tune.py verify-games --dir /tmp/momoku-exp/ltc
```

- All checks must be `PASS` (games re-judged from raw moves, seeded opening schedule, no dropped pairs,
  search budget respected, SPRT/LLR recomputed exactly, stopping rule honoured, sampled fixed-node games
  reproduced move-for-move by the hashed binaries).
- Open `report.html` and skim the LLR/Elo curves plus a few `WW` and `LL` games in the 15x15 replay to make
  sure wins come from better play rather than an engine bug (e.g. a side blundering an open four).

## Step 4: PR Guardrail Audit & Open Pull Request

1. Generate the Stockfish-style PR body and check guardrails (`VERSION`, `bench/openings/` untouched):
   ```bash
   python3 scripts/momoku_tune.py pr-check \
     --base-ref master \
     --summary "<concise description of hypothesis and change>" \
     --verify-report /tmp/momoku-exp/verify.json \
     --base-verify-report /tmp/base-verify.json \
     --bench-ab-report /tmp/momoku-exp/bench_ab.json \
     --stc-report /tmp/momoku-exp/stc/report.json \
     --ltc-report /tmp/momoku-exp/ltc/report.json \
     --output /tmp/momoku-exp/pr_body.md
   ```
2. Commit cleanly with an appropriate prefix (`[perf]`, `[tune]`, `[feature]`, `[bugfix]`, `[refactor]`) and include `Bench: <nodes> (<sig>)` in the commit message body (Stockfish convention).
3. Push branch and open PR:
   ```bash
   git push -u origin HEAD
   gh pr create --title "[tune] search: <short title>" --body-file /tmp/momoku-exp/pr_body.md
   ```
