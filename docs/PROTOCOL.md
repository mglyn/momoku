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
go nodes 100000
go depth 12
bench 12
stop
quit
```

- `tuneparams` 以 JSON 输出 [src/search_params.h](../src/search_params.h) 中全部可调参数（含 `default`/`min`/`max`/`step`/`category`），涵盖：
  - **NNUE 控制**：`NNUEValueScale`、`NNUEPruning`、`NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`；
  - **剪枝阈值**：`Razor*`、`Futility*`、`IIR*`、`LMP*`、`TrivialPruneDepth`、`Dispersed*`、`QSearchQuietLimit`；
  - **Aspiration 窗口**：`AspirationMinDepth`、`AspirationDeltaBase`、`AspirationDeltaDiv`；
  - **选点与排序权重**：`PolicySelfWeight`、`PolicyOppWeight`、`History*`、`CounterMoveBonus`、`NNUEPolicyWeight`、`NNUEPolicyMinDepth`，以及 3876 维外部 `EvalFile` / `PolicyFile`。
- `NNUEHugePages`（`auto` / `on` / `off`，默认 `auto`）：控制 Linux 透明大页（THP `madvise`）。`auto` 为共享权重启用大页，仅在单线程（`Threads=1`）时为每线程 `Evaluator` 启用大页（避免多线程高 RSS）；`on` 强制共享权重与每线程 `Evaluator` 均用大页；`off` 引擎不主动请求 THP（使用普通分配；若 Linux 系统策略为 `always`，实际页大小仍由内核决定）。
- 切换权重或参数会自动清空置换表与搜索历史。
