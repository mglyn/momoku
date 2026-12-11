# 引擎协议与可调参数

常用命令：

```text
uci
tuneparams
isready
setoption name Threads value 1
setoption name Hash value 64
setoption name NNUEFile value /path/to/mix9svqfreestyle_bsmix.bin.lz4
setoption name NNUEHugePages value auto
setoption name EvalFile value /path/to/momoku-eval.txt
setoption name PolicyFile value /path/to/momoku-policy.txt
ucinewgame
position startpos moves 7,7 7,8
go movetime 1000
go btime 60000 wtime 60000 binc 600 winc 600
go nodes 100000
go depth 12
eval
policy
bench 12
stop
quit
```

- `eval` 输出当前局面的静态评估分与胜/和/负千分比（行棋方视角）：`info eval cp <cp> wdl <w> <d> <l> nnue <0|1>`。
- `policy` 输出当前局面的候选着法先验概率分布（千分比降序）：`info policy nnue <0|1> <x,y>:<permille> ...`。
- 启用 `setoption name MultiPV value N` 时，搜索输出的每条 `info depth ...` 行均携带 `multipv <1..N>` 字段。

- `tuneparams` 以 JSON 输出 [src/search_params.h](../src/search_params.h) 中全部 40 项可调参数（含 `default`/`min`/`max`/`step`/`category`），涵盖：
  - **NNUE 控制**（`nnue`）：`NNUEValueScale`、`NNUEPruning`、`NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`；
  - **剪枝与 LMR**（`pruning`）：`Razor*`、`Futility*`、`IIR*`、`LMP*`、`TrivialPruneDepth`、`Dispersed*`、`QSearchQuietLimit`、`PolicyLmrBias`、`PolicyLmrScale`、`PolicyLmrMax`；
  - **Aspiration 窗口**（`aspiration`）：`AspirationMinDepth`、`AspirationDeltaBase`、`AspirationDeltaDiv`；
  - **选点与排序权重**（`ordering`）：`PolicySelfWeight`、`PolicyOppWeight`、`History*`、`CounterMoveBonus`、`NNUEPolicyWeight`、`NNUEPolicyMinDepth`，以及 3876 维外部 `EvalFile` / `PolicyFile`；
  - **棋钟时间管理**（`time`）：`MoveOverhead`、`TimeMovesToGo`、`TimeOptimumPct`、`TimeMaximumPct`、`TimeIterStopPct`（配合 `go btime/wtime/binc/winc` 生效）。
- 启用 Swap1 开局时，先发 `setoption name Swap1 value true`，再发 `position startpos` 和 `go depth 1`。空盘上引擎返回 `bestmove 7,1`。
- 轮到第二手时，先传入实际首着（例如 `position startpos moves 7,1`），再发 `go depth 12 swapable`。这允许引擎在本次搜索中选择交换，并以 `bestmove swap` 表示交换。
- `NNUEHugePages`（`auto` / `on` / `off`，默认 `auto`）：控制 Linux 透明大页（THP `madvise`）。`auto` 为共享权重启用大页，仅在单线程（`Threads=1`）时为每线程 `Evaluator` 启用大页（避免多线程高 RSS）；`on` 强制共享权重与每线程 `Evaluator` 均用大页；`off` 引擎不主动请求 THP（使用普通分配；若 Linux 系统策略为 `always`，实际页大小仍由内核决定）。
- 切换权重或参数会自动清空置换表与搜索历史。
