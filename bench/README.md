# Momoku Bench v1

`momoku_bench` is a local, single-thread performance baseline. It is not a
cross-machine CI gate: compare NPS only on the same machine, power plan,
compiler, and flags.

The suite is deterministic and uses a fixed 15×15 no-forbidden-move fixture.
It reports medians across samples for:

- empty `Position` construction / evaluation initialization;
- incremental `make_move()` + `undo()`;
- normal `MovePicker` generation;
- TT probe + write;
- a cleared-TT fixed-node end-to-end search.

Run it on Windows with:

```powershell
cd momoku
.\scripts\run-bench.ps1
```

Useful options are `-Samples`, `-Scale`, `-SearchNodes`, and `-Native`.
`-Native` adds `-march=native` to the benchmark only; it must not be used to
compare against a portable release build.

The deterministic per-workload signatures and final `bench_signature` catch
accidental functional drift. Throughput is only a local performance signal;
record the compiler version, flags, CPU, and power mode alongside any baseline
result.
