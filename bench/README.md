# Momoku Bench v1

`momoku_bench` is a local, single-thread performance baseline. It is not a
cross-machine CI gate: compare NPS only on the same machine, power plan,
compiler, and flags. The canonical benchmark uses the same MinGW-w64 GCC/CMake toolchain
as the distributable Release engine.

The suite is deterministic and uses a fixed 15×15 no-forbidden-move fixture.
It reports medians across samples for:

- empty `Position` construction / evaluation initialization;
- incremental `make_move()` + `undo()`;
- normal `MovePicker` generation;
- TT probe + write;
- repeated cleared-TT end-to-end searches, reporting the nodes completed in
  at least the one-second default *active search* window and throughput. TT
  clearing is outside the timed window so every search remains cold without
  turning memory clearing into a search-speed result.

Run it on Windows with:

```powershell
cd momoku
.\scripts\run-bench.ps1
```

Useful options are `-Samples`, `-Scale`, `-SearchTimeMs` (default 1000), and
`-Native`.
The default build is the portable GCC LTO release. `-Native` enables
`-march=native` for the search core and automatic NNUE ISA selection; compare it
only against a build with the same settings. `-NoLto` disables interprocedural
optimization. `-Cpu` defaults to logical CPU 2, keeping local
measurements on the same core. The variants are separate CMake build trees, so
compare only equal labels printed by the benchmark.

`-TTPrefetch` is a search-code candidate build. It prefetches the child TT
cluster immediately before `make_move()` and must be judged against the default
portable LTO build with identical benchmark settings.

For a candidate change, do not compare two disconnected long runs. Use the
alternating A/B runner, which executes one 1-second baseline search and one
candidate search per round on the same logical CPU and reports the median of
the per-pair deltas:

```powershell
.\scripts\compare-bench.ps1 -BaselinePreset bench -CandidatePreset <candidate-preset> -Rounds 9
```

Rejected and accepted local experiments are recorded in `experiments.md`.

The deterministic per-workload signatures and final `bench_signature` catch
accidental functional drift. Throughput is only a local performance signal;
record the compiler version, flags, CPU, and power mode alongside any baseline
result.

`baseline_v1.md` preserves the previous fixed-node measurement; `baseline_v2.md`
preserves an earlier GCC result. `baseline_v3.md` records the historical MSVC
measurements. Rebuild the baseline with the current GCC toolchain before making
a performance comparison; compiler comparison results are in
[the Windows report](../docs/benchmarks/windows-mingw.md).
