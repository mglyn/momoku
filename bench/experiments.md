# Local Performance Experiments

Each candidate uses the alternating runner rather than two disconnected timing
runs. The final decision is based on the median paired node delta; a speed
candidate still needs a later engine-vs-engine regression before it can be
treated as a chess-strength improvement.

## Accepted: portable MSVC LTO

- Baseline: `bench` (`portable-lto`), MSVC 19.44, Threads=1, Hash=16 MiB,
  logical CPU 2.
- Candidate: `bench-no-lto` (`portable-no-lto`), same settings.
- Nine alternating one-second pairs: disabling LTO had a median delta of
  `-6.13%`.
- Decision: Release and the canonical benchmark use portable x64 + LTO.

## Rejected: child TT-cluster prefetch

- Candidate: prefetch the child TT cluster immediately before each
  `Position::make_move()` in main search and qsearch, following the placement
  used by Pikafish and Rapfi.
- Nine alternating one-second pairs against `portable-lto`: median paired delta
  `-1.46%`.
- Decision: all candidate code, CMake flags and presets were removed. The
  existing 32-byte/3-entry TT layout and large-page fallback remain unchanged.
