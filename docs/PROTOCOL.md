# 引擎协议与可调参数

Momoku 原生支持 **UCI-like** 与 **Piskvork / Gomocup** 双协议（默认自动按首行命令识别，也可通过命令行 `--uci` / `--piskvork` 显式指定）。

---

## 一、UCI-like 协议

常用命令：

```text
uci
tuneparams
isready
setoption name Rule value freestyle
setoption name Threads value 1
setoption name Hash value 64
setoption name nodestime value 0
setoption name NNUEFile value /path/to/mix9svqfreestyle_bsmix.bin.lz4
setoption name NNUEBlackFile value /path/to/mix9svqrenju_bs15_black.bin.lz4
setoption name NNUEWhiteFile value /path/to/mix9svqrenju_bs15_white.bin.lz4
setoption name NNUEHugePages value auto
setoption name DatabaseFile value /path/to/opening.db
setoption name DatabaseReadonly value true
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

### 核心选项与命令说明

- **规则切换（`Rule`）**：支持 `freestyle`（无禁手，默认）、`standard`（精确五连，长连不胜）、`renju`（连珠，黑方三三/四四/长连禁手）。切换规则自动载入该规则独立标定的默认搜索参数；Renju 模式使用 `NNUEBlackFile` / `NNUEWhiteFile` 双权重槽。
- **`eval` / `policy` / `MultiPV`**：
  - `eval` 输出静态评估分与胜/和/负千分比（行棋方视角）：`info eval cp <cp> wdl <w> <d> <l> nnue <0|1>`；
  - `policy` 输出候选着法先验概率分布（千分比降序）：`info policy nnue <0|1> <x,y>:<permille> ...`；
  - 启用 `MultiPV` 时，每条 `info depth ...` 行均携带 `multipv <1..N>` 字段。
- **63 项可调搜索参数（`tuneparams`）**：以 JSON 输出 [src/search_params.h](../src/search_params.h) 中全部 **63 项**可调参数（含 `default`/`min`/`max`/`step`/`category`/`tuneGroup`/`tuneScope`），按正交分组涵盖：
  - **NNUE 缩放**（`scale`）：`NNUEValueScale`；
  - **前向剪枝与重搜**（`forward_pruning`）：`Razor*`、`Futility*`、`LMPDepthCoeff`、`LmrDeeperBase`、`LmrDeeperSlope`；
  - **奇异延伸**（`singular`）：`SingularMinDepth`、`SingularTtDepthMargin`、`SingularBetaSlope`、`SingularDepthPct`、`SingularDoubleExtMargin`；
  - **离散阈值**（`discrete`）：`IIRCutDepth`、`IIRReduction`、`LMPBase`、`TrivialPruneDepth`、`Dispersed*`、`QSearchQuietLimit`；
  - **Policy-LMR 与浅层 Policy 裁剪**（`policy_lmr`）：`PolicyLmrBias`、`PolicyLmrScale`、`PolicyLmrMax`、`PolicyLmr2dSlope`、`PolicyLmrMaxSlope`、`PolicyLmrTtPv`、`PolicyLmrCutNode`、`PolicyLmrNotImproving`、`PolicyLmrGivesThreat`、`PolicyLmrUselessDefend`、`PolicyPruneMaxDepth`、`PolicyPruneBias`、`PolicyPruneSlope`；
  - **Aspiration 窗口**（`aspiration`）：`AspirationMinDepth`、`AspirationDeltaBase`、`AspirationDeltaDiv`；
  - **选点与排序权重**（`ordering` / `classical`）：`HistoryThreatDiv`、`HistoryQuietDiv`、`Cont1HistoryPct`、`Cont2HistoryPct`、`CounterMoveBonus`、`HistoryBonusQuad`、`HistoryBonusLin`、`HistoryBonusBias`、`HistoryHighFailMargin`、`HistoryMalusPct`、`NNUEPolicyWeight`，以及经典模式 `PolicySelfWeight`、`PolicyOppWeight` 与外部 `EvalFile`/`PolicyFile`；
  - **棋钟时间管理**（`time` + `fixed`）：`MoveOverhead`、`TimeMovesToGo`、`TimeOptimumPct`、`TimeMaximumPct`、`TimeIterStopPct`、`TimePhaseAmpPct`、`TimePhaseCenter`、`TimePhaseWidth`、`TimeFallSlope`、`TimeStableSlope`、`TimeInstabPct`（配合 `go btime/wtime/binc/winc` 生效）。
- **YXDB 压缩开局库**：通过 `DatabaseFile` 挂载 LZ4 压缩 YXDB（搭配 `DatabaseReadonly`、`DatabaseCompress`、`DatabaseQueryPly`、`DatabaseBookMinDepth`、`DatabaseWritePly`、`DatabaseWriteMinDepth`、`DatabaseBackups`），未挂载时主搜索走零开销 `search<false>` 路径。
- **Swap1 一手交换**：先发 `setoption name Swap1 value true`，空盘 `go depth 1` 返回规则感知平衡首手（Freestyle/Standard 为 `7,1`，Renju 为 `7,2`）；第二手发 `go depth 12 swapable` 允许引擎评估并返回 `bestmove swap`。
- **`nodestime`**（`0..10000`，默认 `0`）：Stockfish 风格的节点时间模式（Nodes-as-Time）。设为 `0` 时使用真实挂钟毫秒；设为正整数 `N`（例如 `450` 对应 `450k` 虚拟 NPS）时，引擎在 `go btime/wtime/binc/winc` 与 `go movetime` 下以 `nodes_searched / N` 计算虚拟已用毫秒数，使动态时间管理与 SPSA 在笔记本、手机（Termux）及异构集群上完全确定性、无降频抖动与超时判负（`info` 行仍报告真实 `time` / `nps` 与精确 `nodes`）。
- **`NNUEHugePages`**（`auto` / `on` / `off`，默认 `auto`）：控制 Linux 透明大页（THP `madvise`）。`auto` 为共享权重启用大页，仅在单线程（`Threads=1`）时为每线程 `Evaluator` 启用大页；`on` 强制均启用；`off` 不主动请求 THP。
- 切换权重、规则或参数会自动清空置换表与搜索历史。

---

## 二、Piskvork / Gomocup 协议（PR #164）

面向 Gomocup / Piskvork 对弈裁判的原生协议前端，支持 `START 15`、`BEGIN`、`TURN x,y`、`BOARD ... DONE`、`INFO <key> <val>`（`timeout_turn` / `timeout_match` / `time_left` / `max_memory` / `rule` 等）、`RESTART`、`TAKEBACK`、`ABOUT`、`END`。

启动示例：

```bash
# 自动识别或显式强制 Piskvork 模式
./momok_0.0.9_nnue_release --piskvork --rule freestyle --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4 --hash 256 --threads 1

# Renju 双权重模式
./momok_0.0.9_nnue_release --piskvork --rule renju \
  --nnue-black /path/to/mix9svqrenju_bs15_black.bin.lz4 \
  --nnue-white /path/to/mix9svqrenju_bs15_white.bin.lz4 \
  --hash 256 --threads 1
```
