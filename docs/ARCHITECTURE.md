# Momoku 引擎架构、设计取舍与优化历史

> **基线快照**：`master @ f447fb1`（已合入至 **PR #165**，支持 15×15 **Freestyle / Standard / Renju** 三规则、`1/8-ply` 连续浮点深度与无损 10-bit TT、YXDB 开局库、Piskvork/Gomocup 与 UCI 双协议、Lazy SMP 多线程及 WebAssembly）  
> **参考定位**：本文档记录 Momoku 各个核心模块的代码位置、机制不变量、关键设计取舍、已验证的优化演进历史，以及已证伪方案档案（防止重复探索）。

---

## 一、全局架构与代码地图

```mermaid
flowchart LR
    PROTO["UCI / Piskvork / WASM 协议入口<br/>src/protocol/{uci,piskvork,cli_main,wasm_entry}.*"] --> ENG["Engine 门面 & RuleProfile<br/>src/engine.* + src/rule.h"]
    ENG --> TP["ThreadPool & Worker (Lazy SMP)<br/>src/threads.*"]
    TP --> ID["迭代加深 / Aspiration / 动态 TM<br/>src/search.cpp + src/time_management.*"]
    ID --> AB["Worker::search (PVS · 1/8-ply 浮点深度)<br/>src/search.cpp"]
    AB --> QS["Worker::qsearch (局部冲四)<br/>src/search.cpp"]
    AB <--> TT["TranspositionTable (无锁原子 64B 5-slot · 10-bit 深度)<br/>src/tt.*"]
    AB <--> DB["YXDB 压缩开局库<br/>src/db/{database,db_search}.*"]
    QS <--> TT
    AB --> MP["MovePicker (SoA) & History<br/>src/move.* + src/history.h"]
    QS --> MP
    AB <--> POS["Position (位棋盘/棋型/candCol) & Renju 规则插件<br/>src/position.* + src/eval.* + src/rules/renju.*"]
    MP --> POS
    AB --> NNUE["Nnue (单/双权重懒同步 Mix9SVQ)<br/>src/nnue.* + src/nnue/*"]
    MP --> NNUE
    QS --> NNUE
```

| 模块 | 文件 | 核心职责 |
|---|---|---|
| 通用类型与规则枚举 | `src/common.h`, `src/rule.h` | `Square`、`Piece`、`FType`（7 档威胁）、`CAND_RANGE = 3`、`Value` / `VALUE_MATE`、`SearchDepth`（`float`，`1.0 = 0.5 ply`，`0.25 = 1/8 ply`）、`Rule`（`Freestyle`/`Standard`/`Renju`） |
| 棋盘状态、候选集与禁手插件 | `src/position.*`, `src/eval.*`, `src/rules/renju.*` | 4 向 2-bit 行编码、`Unit`（8B）、`MoveRestore`（256B 日志悔棋）、`candCol[16]` / `occCol[16]`、经典 `LINE_TABLE`/`CombIndex`、Standard 精确五连与 Renju 递归禁手/反冲四解禁判定插件 |
| NNUE 求值器与原生后端 | `src/nnue.*`, `src/nnue/*` | 线程级单/双视角（Renju 黑白双槽）懒同步 `Evaluator`、Mix9SVQ 增量 `Accumulator`、按 ISA 独立的零 SIMDe 后端（`scalar/sse41/avx2/avx512/neon/wasm`）、Fused Tiled `M=2/M=4` 与 Prebias Sparse Down、流式 LZ4 |
| 着法生成与排序 | `src/move.*`, `src/history.h` | 强制手生成（含 `b4Pos` 反防与 Renju 递归禁手解防）、双范围候选（`SQUARE2_LINE3` / `SQUARE3_LINE4`）、SoA `MovePicker`、NNUE Policy / History / ContHist / CounterMove 评分 |
| 搜索与剪枝核心 | `src/search.*` | `checkMate`（含 Renju 禁手点杀与无着判负）、迭代加深、Aspiration、PVS、TT/DB/Razoring/深层线性 RFP/IIR & PV TT-lag IIR/LMP/浅层 Policy 裁剪/SE & Near-B4 延伸/连续 1/8-ply Policy-LMR & `mainHistory` LMR & 无效防守 LMR、`qsearch`、TT PV 补全、`singleForcedMove` / `singularRoot` 与动态 TM |
| 可调参数元数据 | `src/search_params.h` | **63 项** POD `SearchParams` 快照、按规则独立默认表（`Freestyle`/`Standard`/`Renju`）、正交 `tuneGroup` 与 `tuneScope` 编译期静态断言 |
| 置换表 | `src/tt.*` | 64B 缓存行对齐 5-slot `TTBucket`、12B 无锁原子带 32-bit XOR 校验 `TTEntry`、**10-bit 均匀 `1/8-ply` 深度 + 6-bit 世代**、大页分配 |
| YXDB 开局库引擎 | `src/db/database.*`, `src/db/db_search.*` | LZ4 压缩 YXDB 读写、D4 对称规范化查询、根节点计划与 `search<UseDb>` 编译期零开销特化 |
| 时间管理与开局规则 | `src/time_management.*`, `src/opening.h` | 步数相位 S 型时间分配与 10 项可调动态钟表参数、规则感知 Swap1 开局（Freestyle/Standard `(7,1)`、Renju `(7,2)`）、边缘开局自动扩框 |
| 线程池、门面与协议 | `src/threads.*`, `src/engine.*`, `src/protocol/*` | Lazy SMP 线程池与多核投票、`Engine` 生命周期、UCI / 原生 Piskvork（Gomocup）/ WebAssembly 协议入口 |
| Web 计算器前端 | `web/` | 浏览器端 WASM SIMD128 / Relaxed SIMD 多线程分析与对弈、三规则切换、标定 WDL 模型、63 参高级搜索实验室（Lab）、并行权重预加载与 COI SW 缓存 |
| 调优、弹性集群与审计工具链 | `scripts/momoku_tune.py`, `scripts/momoku_cluster.py`, `tests/*` | `verify`、`bench`、`bench-ab`、Fishtest 校准 `[0,+4]` Pentanomial SPRT、异步 Fishtest SPSA（含 SNR 统计与自动晋级）、UHO 偏置开局库、弹性算力调度集群与 `verify-games` 独立审计 |

---

## 二、核心组件详解与设计取舍

### 2.1 棋盘状态、三规则体系与双范围候选点几何

- **代码位置**：
  - 数据结构与落子：`src/position.h`, `src/position.cpp`, `src/eval.h`, `src/eval.cpp`
  - 规则配置与 Renju 插件：`src/rule.h`, `src/rules/renju.h`, `src/rules/renju.cpp`
- **关键机制**：
  1. **8 字节 `Unit` + 紧凑日志悔棋**（PR #10, PR #77, PR #109）：每个空点仅存 4 个方向字节 `LinePatternPair line[4]` + `typePair`（双 4-bit `FType` 缓存）+ `square`（`sizeof(Unit) == 8`）。PR #77 优化 `make_move_impl` 威胁更新与日志写入，NFC 提速 **`+2.92%` (d14) / `+2.70%` (d20)**；PR #109 补齐过期 `T5Square` 缓存防护。
  2. **三规则完整内核**（PR #115–#122, PR #128）：
     - `Rule::Freestyle`（无禁手长连胜）、`Rule::Standard`（精确五连、长连不胜）、`Rule::Renju`（黑方三三/四四/长连递归禁手，白方长连胜）；
     - Renju 独立插件封装于 `src/rules/renju.*`，覆盖递归禁手判定、伪装 `TH4`/`T4H3` 过滤、反冲四解禁防守、白方禁手点杀与迫着判胜，并经 PR #128 完成热路径 NFC 优化；
     - 三套规则在 `src/search_params.h` 持有完全显式独立的默认搜索参数表，互不静默漂移（PR #147）。
  3. **双范围候选集 `SQUARE2_LINE3` / `SQUARE3_LINE4`**（PR #52, PR #93, PR #99）：
     - 常规内部节点维护 32B 对齐的 `candCol[16]` 未裁切 `SQUARE2_LINE3`（`LINE3 ∪ KNIGHT`，`CAND_RANGE = 3`），单条 AVX2 指令完成 `(prev | mask) & ~occ`，`undo()` 零开销；
     - **PR #99**：根节点、深层 PV 节点（`PvNode && depth >= 10.0f`）以及必败防守兜底懒扩展（`mp.tryExpandWide()`）自动启用更宽的 `SQUARE3_LINE4`，兼顾长程攻防视野与内部节点低分支因子。
- **关键取舍**：
  - 完整 `Box(±3)` 死角过多导致 STC **`-19.63 Elo`**；14 档 `FType` 扩档导致节点膨胀（H45 `-9.99`、H48 `-6.20`）；`make_move_impl` 拆单边分支导致误预测 `-0.70%` NPS。维持 7 档 `FType` + 双范围 `candCol[16]` 显著更优。

---

### 2.2 着法生成、排序与历史启发（`MovePicker` + `History`）

- **代码位置**：`src/move.h`, `src/move.cpp`, `src/history.h`, `src/search.cpp`
- **关键机制**：
  1. **强制手优先级阶梯**：空盘天元 → 己方 `T5` → 对手 `T5`（优先 O(1) 读 `st.T5Square`）→ 己方 `TH4` → 对手 `TH4` → 对手 `T4H3`（PR #75 补齐 `b4Pos` 反冲四牵制，Renju 叠加递归解禁防点）→ 常规候选集。
  2. **SoA 无零初始化布局与向量化选优**（PR #80）：`alignas(32) int16_t moveVals[MAX_MOVE]` + `Square moveSqs[MAX_MOVE]`，消除每节点 ~1.8 KiB 清零。
  3. **全深度 NNUE Policy + 参数化多层历史**（PR #50, PR #64, PR #125, PR #127, PR #153）：
     - `NNUEPolicyWeight`（Freestyle `52` / Standard `60` / Renju `53`）在主搜索全深度生效（PR #158 已移除多余的旧 `NNUEPolicyMinDepth` 固定开关）；
     - 叠加 `mainHistory` + `cont1History`（按 `Cont1HistoryPct` 加权）+ `cont2History`（按 `Cont2HistoryPct` 加权）+ `CounterMoveBonus`；
     - **PR #125**：修复首迭代把未排序 `rootMoves[0]` 误当 `ttMove` 的历史隐患；
     - **PR #127**：在 TT 截断时同步更新威胁着历史，并在强 beta 截断（`bestValue >= beta + HistoryHighFailMargin`）时提高历史奖励深度；
     - **PR #153**：暴露 `Cont1HistoryPct`、`Cont2HistoryPct`、`HistoryHighFailMargin`、`HistoryMalusPct`。
- **关键取舍**：
  - 维持 100% 负历史惩罚默认值（盲降至 55% 在 5,012 局 STC 下亏 `-5.68 Elo`）；放弃对手 `TH4` 精确线防交集（H4 `-13.12 Elo`）、浅层关闭 Policy（H22 `-30.62 Elo`）、4-ply `cont4History`（H49 `-21.74 Elo`）与 `2-Slot Killer`（`expE3 -1.87 Elo`）。

---

### 2.3 评估体系（Rapfi Mix9SVQ NNUE + 跨架构原生 SIMD）

- **代码位置**：`src/nnue.h`, `src/nnue.cpp`, `src/nnue/*`
- **关键机制**：
  1. **双视角 / 双权重懒同步**：Freestyle / Standard 载单权重，**Renju 载黑白双槽权重**（`NNUEBlackFile` / `NNUEWhiteFile`，PR #115 / #118），仅在真正需要静态分或 Policy 时按公共前缀增量推进 `Accumulator::move`。
  2. **全栈零 SIMDe 原生 SIMD 后端**：
     - 覆盖 `scalar`、`sse41`、`avx2`、`avx512`（含 `AVX512VNNI`）、**`neon`（PR #106：ARM64 NEON / DotProd / I8MM 原生后端与 macOS ARM64 CI）** 以及 **`wasm`（SIMD128 / Relaxed SIMD）**，跨后端保持 **0 ULP 逐比特一致**；
     - **PR #143**：引入 Fused Tiled AVX2/AVX512 内核（精确 `M=2/M=4` 分块融合）与 `prebias sparse down`，进一步拉高 AVX2/AVX512 吞吐；
     - **PR #141**：WebAssembly 侧将 NNUE 权重下载/解压与引擎初始化并行化，并由 COI Service Worker 缓存去重版本化资产。
  3. **吞吐水平**：同权重下 Momoku 单核 AVX512VNNI 约 `570–665k NPS`（Botzone AVX2 实测 `210–267k NPS` vs Rapfi `124–182k NPS`），持续保持官方 Rapfi 的 **`1.5× ~ 1.95×`** 吞吐优势。

---

### 2.4 主搜索树（`1/8-ply` 连续深度、PVS、剪枝、延伸与缩减）

- **代码位置**：`src/search.h`, `src/search.cpp`
- **连续深度刻度约定**（**PR #157**）：
  - 搜索内部统一采用 `using SearchDepth = float;`，以 **`2.0f` = `1` full ply、`0.25f` = `1/8` full ply** 为刻度，彻底消除老整数半层截断造成的量化死区；
  - 常规递归 `newDepth = depth - 2.0f`（`opT` 减 `1.0f`，`opT5` 减 `0.0f`），当 `depth < 0.5f` 时进入 `qsearch()`。
- **节点执行流水线与不变量**：

| 步骤 | 机制 | 关键实现与演进 |
|---|---|---|
| **入口与杀棋捷径** | `check_time()`、`checkMate()`、平局、`MAX_PLY`、杀棋距离裁剪 | PR #15 补齐反冲四校验；PR #118 补齐 Renju 禁手点杀与迫着判胜；PR #97/453fced 保护分析模式更短杀棋与严密 MDP |
| **Step 4 / 4b TT & YXDB** | `can_tt_cutoff` + `DbSearch::probe_node`（编译期 `search<UseDb>` 特化） | 非 PV 精确深度 TT 截断 + PR #127 同步更新威胁/安静历史；开启 `DatabaseFile` 时在 TT 前探查压缩开局库 |
| **Step 5 静态评估** | `opT` 继承 `-(ss-1)->staticEval`、`ttHit` 复用 `ttData.eval` 并用 `ttData.value` 精化 | PR #84 禁止 `opT` 代理分污染 `TTEntry.eval`；PR #91 用无副作用副本初始化根前两步真实静态分 |
| **Step 6 Razoring** | `!opT && !opHasT4H3 && !PvNode && depth < RazorMaxDepth && eval + margin < alpha` → `qsearch` | 保留 PR #55 威胁与 fail-high 保护；拒斥 Rapfi 极紧 `6/11/2` 窗（`-16.84 Elo`） |
| **Step 7 深层线性 RFP** | **PR #105**：`FutilityMaxDepth = 24`（上限 `32`），线性斜率 `FutilityBase + slope * max(0, depth - 2 - improving)`，保护 `!opT && !opHasT4H3 && !ss->ttPv && !contB4` | 修复旧高深断层，加入连续冲四 `contB4` 与对手 `T4H3` 护栏，fail-soft 返回 `(eval + beta) / 2` |
| **Step 9 IIR & PV TT-lag IIR** | ① 无 `ttMove` 时 PV / 深层 Cut 节点减 `IIRReduction`；② **PR #163**：有 `ttMove` 但 PV 节点 TT 深度严重滞后时施加连续 `1/8-ply` `compute_pv_tt_lag_reduction` | 老整数深度下曾否决（`H1`），在 `1/8-ply` 连续深度下显著转正并随 PR #163 双绿合入 |
| **Step 12 LMP / 浅层 Policy 裁剪** | ① 循环前 LMP 守卫；② `dispersed` / `trivialMove` 浅层剪枝；③ **PR #144**：Rapfi 式浅层 NNUE Policy 裁剪（`PolicyPruneMaxDepth=16`, `Bias=372`, `Slope=24`） | MovePicker 降序吐出 Policy 分，跌破当前深度阈值即干净 `break`（PR #144 留出集 LTC 强绿） |
| **Step 14 Singular & Near-B4 延伸** | ① **PR #30 + PR #153 参数化 SE**：`SingularMinDepth/TtDepthMargin/BetaSlope/DepthPct/DoubleExtMargin`，单延/双延/Multi-Cut/负延；② **PR #146**：未触发 SE 时对邻近己方上一手的冲四 `ttMove` 施加 Rapfi 式半层延伸 | PR #30 (`+40.7 Elo LTC`) + PR #146 (`+3.3 Elo LTC`) |
| **Step 15/16 连续 `1/8-ply` Policy-LMR** | 二维 `PolicyLmr2dSlope*logD*logM` + Policy 偏移 + **取整前连续累加** `ttPv`/`cutNode`/`!improving`/`givesThreat`（PR #153）+ **`mainHistory` 连续 `statScore` 调减**（PR #163）+ **Rapfi 式无效防守 LMR**（PR #145，`PolicyLmrUselessDefend=4` in PR #163）+ 涨跌自适应重搜 | PR #145 贡献 **`+14.5 Elo LTC`**；PR #163（三项连续深度特性合入）在 UHO LTC 与平衡 LTC 均拿下 **`+7.3 Elo`** |
| **PV 补全** | **PR #97**：`complete_pv_from_tt()` 沿只读 TT 与必杀逻辑补齐被截断的完整主变 | 在 `get_best_thread()` 投票之后执行，避免污染多核投票 |

---

### 2.5 静态 / 局部冲四搜索（`qsearch`）

- **代码位置**：`src/search.cpp`（`Worker::qsearch`）、`src/move.cpp`（`MovePicker::genVCFMove`）
- 维持“局部激战稳定器”定位：`opT5` 跳过 `staticEval`（PR #11）、`opT5 == 1` 单一必应走快路径绕过 `MovePicker`（PR #80）、入口 `check_time()` 响应 `threads.stop`（PR #53）、局部 `EXPAND_L4` 冲四 + `QSearchQuietLimit = 5`。无界全盘 VCF / QVCF 均已证伪。

---

### 2.6 置换表（`TranspositionTable` · 无损 10-bit `1/8-ply` 深度）

- **代码位置**：`src/tt.h`, `src/tt.cpp`
- **关键机制**（PR #68 + **PR #157**）：
  - 64B 缓存行对齐 `TTBucket`（5 × 12B `TTEntry`），无锁原子读写 + 32-bit XOR 校验；
  - **PR #157 位布局升级**：`depthGen`（16-bit）划分为 **10-bit 均匀 `1/8-ply` 深度（`code 3..1023` 对应 `0.25..255.25` 半层 = `127.625` 满层，无损覆盖 `MAX_PLY - 1`）+ 6-bit 世代（64 代）**，**完整保留 `flagsMove` 的 0..12 位不动**（为未来更大棋盘坐标留足位宽）。

---

### 2.7 动态时间管理、YXDB 开局库与协议前端

- **动态时间管理**（PR #47, PR #83, PR #87, PR #153, **PR #156**）：
  - 步数相位曲线与 `fallingEval / instability / timeReduction / effortScale` 全部参数化暴露（共 10 个钟表参数）；
  - **PR #156** 首次通过 Fishtest SPSA（5,000 对 `30+0.3`）优化 Freestyle 静态 4 参（`TimeMovesToGo 20→19`, `TimeOptimumPct 100→106`, `TimeMaximumPct 400→409`, `TimeIterStopPct 60→63`），STC `+8.90 Elo` 绿；动态曲线 6 参（`TimePhase*/Fall/Stable/Instab`）仍待下一轮独立 SPSA。
- **YXDB 压缩开局库**（PR #126 + 2026-12 排毒实测）：
  - 引擎支持原生 LZ4 压缩 YXDB 与编译期零开销 `search<false>`/`search<true>` 切换；
  - **重要实证发现**：早期合入的跨引擎转换库 `freestyle15_swap1_kg24.db`（KataGomo 2,571 条）因跨引擎估值倒挂在 Swap1 实战中反扣 **`-19.0 Elo`**；同时 `DatabaseWritePly > 0` 内节点写入会引入 LMR/IIR 畸变分与 `-17%` NPS 开销。改用 **100% 纯 `MultiPV=1` 根节点 `BOUND_EXACT` 原生 Mix9SVQ 建库**（28,769 条，313 KB，均深 `d36–d39`，冷启 `152 ms`，零 NPS 损耗）后，在 `ring16` 16 种 Swap1 开局上相对裸引擎净赚 **`+35.41 ± 18.46 Elo` (`LOS 99.99%`, 128 对 / 256 局)**。
- **双协议支持**（**PR #164**）：
  - 原生支持 **UCI-like** 与 **Piskvork / Gomocup**（`START`/`TURN`/`BEGIN`/`BOARD`/`INFO`/`END`，支持命令行自动检测及 `--piskvork`/`--uci`/`--nnue`/`--nnue-black`/`--nnue-white`/`--rule`/`--hash`/`--threads`），延迟默认 TT 分配并完整处理异步停机、内存上限与时钟重置。

---

### 2.8 多线程 Lazy SMP 现状

- PR #68 已扫除无锁原子 TT、死锁、原子 `completedDepth` 与 3+ 线程必败投票缺陷；WebAssembly 支持最高 32 线程；PR #162 集群已支持弹性算力调度与多线程评测。
- 当前单线程门控仍为默认验收标准；`Worker::pick_next_depth` 在 `threads.size() < 3` 时未做 2T 跳层分化，且缺少按 `threadIdx` 差异化窗口/LMR 扰动，仍是后续多核专项重点。

---

### 2.9 当前 63 项可调参数快照（`src/search_params.h` @ `f447fb1`）

> PR #158 已移除 5 项旧固定 NNUE 开关（`NNUEPruning`/`NNUERazorScale`/`NNUEFutilityScale`/`NNUEMoveCountScale`/`NNUEPolicyMinDepth`）；PR #147 引入正交 `tuneGroup` 与 `tuneScope` 静态守卫；三规则各自显式维护完整参数表。

| 正交组 (`tuneGroup`) | 参数与 Freestyle 默认值（`f447fb1`） | Standard / Renju 差异项 |
|---|---|---|
| `scale` (`nnue`) | `NNUEValueScale=100` | Renju `94` |
| `forward_pruning` (`shared`) | `RazorMaxDepth=14, RazorBase=43, RazorQuad=12`, `FutilityMaxDepth=24, FutilityBase=35, FutilitySlope=34, FutilityTtSlope=42`, `LMPDepthCoeff=11`, `LmrDeeperBase=45, LmrDeeperSlope=2` | Std: `FutilitySlope=32, TtSlope=53, LMPDepthCoeff=12`<br>Renju: `RazorBase=44, FutilityBase=34, Slope=33, TtSlope=45, LMPDepthCoeff=12` |
| `singular` (`shared`) | `SingularMinDepth=10, SingularTtDepthMargin=6, SingularBetaSlope=150, SingularDepthPct=50, SingularDoubleExtMargin=50` | 全规则相同（待首轮 SPSA） |
| `discrete` (`shared`) | `IIRCutDepth=7, IIRReduction=2, LMPBase=1, TrivialPruneDepth=3, DispersedPruneDepth=3, DispersedDistance=2, QSearchQuietLimit=5` | Std: `IIRCutDepth=8` |
| `aspiration` (`shared`) | `AspirationMinDepth=5, AspirationDeltaBase=9, AspirationDeltaDiv=40483` | Std: `DeltaDiv=39166` |
| `ordering` (`shared`/`nnue`) | `HistoryThreatDiv=161, HistoryQuietDiv=266, Cont1HistoryPct=100, Cont2HistoryPct=100, CounterMoveBonus=29, HistoryBonusQuad=24, HistoryBonusLin=73, HistoryBonusBias=107, HistoryHighFailMargin=100, HistoryMalusPct=100, NNUEPolicyWeight=52` | Std: `ThreatDiv=159, QuietDiv=253, CounterMove=32, Quad=23, Lin=75, Bias=122, PolicyWeight=60`<br>Renju: `NNUEPolicyWeight=53` |
| `classical` | `PolicySelfWeight=83, PolicyOppWeight=101` | 全规则相同 |
| `policy_lmr` (`nnue`) | `PolicyLmrBias=486, Scale=252, Max=500, 2dSlope=45, MaxSlope=35, TtPv=100, CutNode=100, NotImproving=50, GivesThreat=100, UselessDefend=4`, `PolicyPruneMaxDepth=16, Bias=372, Slope=24` | Std: `Bias=465, Scale=233, Max=540, UselessDefend=2`<br>Renju: `Bias=482, Scale=256, UselessDefend=2, PruneBias=351, PruneSlope=25` |
| `time` (`clock`) + `fixed` | `MoveOverhead=10`, `TimeMovesToGo=19, TimeOptimumPct=106, TimeMaximumPct=409, TimeIterStopPct=63`, `TimePhaseAmpPct=80, Center=52, Width=14, FallSlope=60, StableSlope=30, InstabPct=150` | Std/Renju 仍为 `20/100/400/60` |

---

## 三、已合入主线的优化演进历史（PR #4 → #165）

> 所有功能/调优/重构 PR 均经 `verify --asan` + Pentanomial SPRT + `verify-games` 独立审计合入。早期 PR #4–#92 里程碑已凝练归档，PR #93–#165 按阶段完整增补。

### 第一至第四阶段摘要（PR #4 – #92，累计 `+602.8 Elo` vs PR #24 基线）
- **PR #4–#37（NNUE 移植与基础搜索）**：平衡公开开局库、全深度 Mix9SVQ NNUE Value/Policy 排序（`+64 Elo LTC`）、原生零桥接 SIMD 推理、Swap1 平衡开局、二维多因子 `Policy-LMR`、Singular Extensions / Multi-Cut（`+40.7 Elo LTC`）。
- **PR #40–#55（Stockfish 风格剪枝与历史）**：有 `ttMove` RFP 解锁（`+25.3 Elo LTC`）、非 PV 精确深度 TT 截断（`+19.3 Elo LTC`）、步数相位动态 TM（`+40.8 Elo LTC`）、1+2-ply 连续历史（`+15.1 Elo LTC`）、`candCol[16]` 候选集、修复 `cutNode` 94.7% 病灶（`+14.1 Elo LTC`）、多轮联合 SPSA（PR #48/#49/#51/#59）。
- **PR #57–#92（集群、零 SIMDe 全栈 SIMD、WASM 与并发修复）**：分布式 SPRT 集群、按 ISA 独立零 SIMDe 后端 + WebAssembly SIMD128/32T 计算器、PR #68 Lazy SMP 无锁原子 TT 与投票修复、PR #75 `T4H3` `b4Pos` 反防、PR #77/80 热路径与 SoA `MovePicker` NFC 提速、PR #83/87 `singleForcedMove`/`singularRoot` 提前停机、PR #84/91 TT 静评防污染与根真值初始化。

### 第五阶段：深层线性 RFP、双范围候选、ARM64 NEON 与三规则完整引擎（PR #93 – #130）

| PR / Commit | 类型 | 核心内容 | 实测效果 / 验证结果 |
|---|---|---|---|
| **PR #93** (`8855f59`) | `[refactor]` | 开放未裁切 `SQUARE2_LINE3`（`CAND_RANGE = 3`） | 补齐外圈共线 3 格候选 |
| **PR #97** (`2d17b92`) | `[refactor]` | 沿只读 TT 与必杀逻辑自动补全被截断的 PV | 完整主变展示且不污染多核投票 |
| **PR #99** (`bd4ad4f`) | `[refactor]` | 双范围 `SQUARE3_LINE4`（根 / 深层 PV / 必败兜底懒扩） | 兼顾长程攻防与内部低分支开销 |
| **PR #105** (`d14f426`) | `[feature]` | 深层线性 RFP（`FutilityMaxDepth=24`）+ `contB4` & `opHasT4H3` 护栏 | 留出集 LTC 通过；累计至 PR #105 达 `+602.8 Elo` |
| **PR #106** (`2c9758c`) | `[feature]` | 原生 ARM64 NEON / DotProd / I8MM NNUE 后端与 macOS ARM64 CI | 0 ULP 一致，补齐 Apple Silicon / ARM64 高速推理 |
| **PR #109** (`0d3b4eb`) | `[bugfix]` | 防护 `genVCFMove` 过期 `T5Square` 缓存并加固 `make_move_impl` 不变量 | 消除稀有战术边界隐患 |
| **PR #115–#122** (`6e4e57a`→`16bef73`) | `[feature]`/`[refactor]` | `RuleProfile` 基础架构、Standard（精确五连）与 Renju（递归禁手 + 黑白双权重 NNUE）端到端引擎、插件化与冻结开局库 | 完整支持三规则对弈、评测与 Web 计算器（PR #129） |
| **PR #124** (`4ef64e8`) | `[tune]` | Standard 规则 29 参 SPSA 默认搜索参数标定 | Standard 独立参数表落地 |
| **PR #125** (`1c1bb84`) | `[bugfix]` | 首迭代禁止把未排序 `rootMoves[0]` 误种为 `ttMove` | 消除首层错误排序偏置 |
| **PR #126** (`d094164`) | `[feature]` | 接入 LZ4 压缩 YXDB 开局库引擎与 `search<UseDb>` 零开销特化 | 支持毫秒级外置开局库加载与搜索剪枝 |
| **PR #127** (`6d9c303`) | `[feature]` | TT 截断同步更新威胁历史 + 强 beta 截断历史奖励增强 | 留出集 LTC 通过 |
| **PR #128** (`c4477bb`) | `[perf]` | Renju 热路径 NFC 性能优化 | 纯 NFC 显著提升有禁手 NPS |

### 第六阶段：Fishtest `[0,+4]` 与 UHO 标定、Rapfi 特性融合、`1/8-ply` 连续深度与 Piskvork（PR #131 – #165）

| PR / Commit | 类型 | 核心内容 | 实测效果 / 验证结果 |
|---|---|---|---|
| **PR #131 / #132 / #133 / #137 / #151** | `[infra]`/`[feature]` | 校准 `REFERENCE_NPS = 450k`、STC `20+0.2` / LTC `60+0.6` / VLTC `180+1.8` 与 **`[0,+4]` SPRT 门控**；新增分布式异步 Fishtest SPSA（含 SNR 统计与自动晋级）、双边保守胜负裁决与 Freestyle/Renju **UHO 偏置开局库** | 显著缩短统计检验方差并统一评测规范 |
| **PR #134 / #138 / #148–#150 / #155** | `[feature]` | Web UI 三规则标定 WDL 模型、胜率分带着色、63 参高级搜索实验室（Lab）与并行权重预加载（PR #141/142） | 完整浏览器端专业分析体验 |
| **PR #143** (`2090d1f`) | `[perf]` | NNUE Fused Tiled AVX2/AVX512 内核（精确 `M=2/M=4`）+ `prebias sparse down` | 纯 NFC 全线显著提速 |
| **PR #144** (`02efbd2`) | `[feature]` | Rapfi 式浅层 NNUE Policy 裁剪（`PolicyPruneMaxDepth/Bias/Slope`） | 留出集 LTC **`+8.8 Elo`** 强绿 |
| **PR #145** (`2e57daf`) | `[feature]` | Rapfi 式受威胁下无效远距防守 LMR（`PolicyLmrUselessDefend`） | 留出集 LTC **`+14.5 Elo`** 大绿 |
| **PR #146** (`d4aa856`) | `[feature]` | Rapfi 式非 SE 场景邻近己方上步的冲四 `ttMove` 半层延伸 | 留出集 LTC **`+3.3 Elo`** 通过 |
| **PR #147** (`d8afd2c`) | `[refactor]` | 正交 SPSA 分组（`tuneGroup`）、作用域守卫（`tuneScope`）与三规则全显式默认表 | 杜绝跨规则参数漂移与无效调参 |
| **PR #152** (`e9287c5`) | `[tune]` | Renju 核心 12 参 Fishtest SPSA（10,000 对 `20+0.2`） | STC **`+6.85 ± 5.01`** / LTC **`+4.92 ± 3.89 Elo`** 双绿 |
| **PR #153 / #158** (`88272fc`, `cae39bf`) | `[refactor]` | 暴露 24 项 Tier-1 参数（LMR 内部系数取整前连续累加、Singular、Ordering、TM 动态曲线）并移除 5 项旧固定 NNUE 开关（共 63 参，纯 NFC） | 打通细粒度正交 SPSA 入口 |
| **PR #156** (`f96c45c`) | `[tune]` | Freestyle 默认钟表时间管理 4 参 Fishtest SPSA（5,000 对 `30+0.3`） | STC **`+8.90 Elo`** 强绿，LTC 推进验证通过 |
| **PR #157** (`9f2f735`) | `[refactor]` | **`1/8-ply` 连续浮点 `SearchDepth` + 无损 10-bit 均匀 TT 深度 / 6-bit 世代**（保留 `flagsMove` 0..12 位） | 彻底消除半层量化死区，非退化验证通过 |
| **PR #162** (`ad981b0`) | `[feature]` | 弹性算力集群调度器（暂停/恢复、角色鉴权、贡献者统计） | 支撑多云 Spot 弹性吞吐 |
| **PR #163** (`b7e8cc5`) | `[feature]` | 基于 `1/8-ply` 连续深度的三项收益：① 连续 PV TT-lag IIR；② 连续 `mainHistory` `statScore` LMR；③ Freestyle `PolicyLmrUselessDefend 2→4` | UHO LTC **`+7.31 Elo`**；留出**平衡开局库**复验（vs `f96c45c`）同样双绿：平衡 STC **`+8.40 Elo`** (1,358p) / 平衡 LTC **`+7.30 Elo`** (1,386p, `LLR +3.07`) |
| **PR #164** (`f447fb1`) | `[feature]` | 原生 Piskvork / Gomocup 协议前端（含延迟 TT 分配、异步停机与双权重 Renju 支持） | 直接兼容 Gomocup / Piskvork 对弈裁判 |
| **PR #165** (`2874b6c`) | `[docs]` | 更新首页 14,400 局全循环赛 Elo 演进双栏图（vs `Rapfi master 1387d11`） | Freestyle **`+115.3`** / Renju **`+131.7 Elo`** |

### 同权重外部基准参考：Momoku (`PR #163 b7e8cc5`) vs 官方 `Rapfi master` (`1387d11`)
同款官方 Mix9SVQ 权重、`Threads=1`、`Hash=64 MiB`、`20+0.2` 真实时钟、留出 UHO 平衡开局库、`AVX512VNNI + LTO`（共 **14,400 局，0 故障 / 0 超时**）：
- **Freestyle（无禁手）**：相对 `PR #36` 累计 **`+244.6 Elo`**，领先 `Rapfi master` **`+115.3 ± 14.7 Elo`**（直接交锋 **`+110.7 ± 19.1 Elo`**，胜率 `65.42%`）；
- **Renju（有禁手）**：相对 `PR #118` 累计 **`+35.4 Elo`**，领先 `Rapfi master` **`+131.7 ± 11.6 Elo`**（直接交锋 **`+122.0 ± 13.3 Elo`**，胜率 `66.88%`）。

---

## 四、已证伪 / 放弃方向档案（防重复踩坑）

> 下表所有方案均经实测统计否决，**禁止在未改变前提假设的情况下重复提交或重测**。注：若底层假设已发生结构性变化（例如 PR #157 引入 `1/8-ply` 连续深度后，旧整数深度下失败的 PV TT-lag IIR 与 `mainHistory` LMR 均在 PR #163 实测转正），须显式写明变化前提后再做单一对照实验。

### 4.1 搜索、剪枝、窗口、调参方法论与开局库
| 方向 | 实验代号 | 实测结果 | 否决 / 边界根因 |
|---|---|---|---|
| **Static Eval Correction History** | v2 / v3 / H40 | v2 `-5.13`、v3 `-20.02`、H40 (`<4KiB`) `+1.03 ± 14.81` (`H0`, 338p) | Mix9SVQ 静态分本身高度校准；历史残差反而干扰 RFP 边界并增加缓存压力 |
| **Null Move Pruning (NMP)** | `FIX_NMP` | d12–d18 触发次数 `0` | 五子棋弃手给对手极大先手，且浅中层已被深层线性 RFP 覆盖 |
| **ProbCut** | v2 | STC `-8.43` (`H0`) | 浅层零窗探测在五子棋战术易变局面误剪率高 |
| **Fail-High Reduction (FHR)** | H5 / H21 | H5 `-9.46` (202p)、H21 `-12.94` (188p) | 缺少全盘 VCF/活三完备护栏时，非威胁着整层缩减易漏杀 |
| **Rapfi 无上限 / 拼接高深线性 RFP** | H14 / `linear-rfp-d12-23` | H14 `-8.91` (156p)、`d12-23` `-5.34 ± 9.85` (`H0`, 878p) | `depth=2` 零边界误剪；断层拼接缺连续冲四护栏（后由 PR #105 统一连续线性公式 + `contB4` 解决） |
| **Rapfi 极紧浅层 Razoring (`6/11/2`)** | `tight-razor-6-11-2` | STC `-16.84 ± 14.67` (`H0`, 382p) | Momoku `qsearch` 仅扫 `lastMove + EXPAND_L4`，缺全盘 `vcfsearch`，无法承接 `13..61 cp` 窄窗 |
| **Forward Futility Pruning** | v2#3 / H41 | v2 `-14.77` (200p)、H41 `+0.64 ± 15.14` (271p) | 已被 Step 6 Razoring 与 PR #144 浅层 Policy 裁剪覆盖，循环内硬跳过易漏双三 |
| **Rapfi 非线性 LMP / Policy 硬自适应 LMP** | H32 / `policy-adaptive-lmp` | H32 `-47.06` (78p)、`policy-adaptive-lmp` `-19.56` (160p) | 过紧裁掉防守/转换手，或宽分布放宽与硬剪耦合失衡 |
| **全盘 VCF / Rapfi 式 QVCF / 盲触中层 VCF** | Track1 / H34 / H46 / H46b / `internal-fast-vcf` | Track1 `+2.46` (566p)、H34 `-72.57`、H46 `-52.85`、H46b `-55.86`、中层 `d>=6` `-42.56` (`-30.2%` NPS) | 无界组合爆炸、`qsearch` 攻守未拆或中残局高触发率拖崩 NPS |
| **加法 2D LMR / 14 档 FType LMR / `cutoffCnt` LMR / `alphaRed`** | H15 / H33 / H48 / `cutoffcnt` / `alpha-imp-red` | H15 `-1.05`、H33 `-17.04`、H48 `-6.20`、`cutoffcnt` `-4.25` (941p)、`alpha-imp-red` `+1.91` (`H0`, 3,998p) | 与现有 `Policy-LMR` 重叠或收益落入门槛之下 |
| **削弱安静历史负惩罚（`malus=55%`）+ 旧显式历史 LMR** | `Split B` / `B1` | `Split B` `-5.68 ± 5.85` (`H0`, 2,506p / 5,012g) | 静子五子棋被反驳着法持续无效，应保持高负惩罚；`mainHistory` 进 LMR 后在 PR #163 改用 `1/8-ply` 连续低幅公式成功转正 |
| **2-Slot Killer Moves** | H6→`expE3` | 后 PR #64 基线：`expE3` `-1.87` (278p) | 已被强化后的 `cont1/cont2` + NNUE Policy 完全吸收 |
| **紧致 SE / 时钟模式下放宽 Aspiration Window** | H18 / `FIX_C2` / H27 / `FIX_B2` / **`feat/aspiration-window` (2026-12)** | 8,000 对 UHO SPSA → STC **`-0.69`** (`1,504p H0`)；纯非对称 `165/125` → STC **`-1.37`** (`1,382p H0`)；`movetime 400ms` 早期全窗逃逸 `FailLowFull=2` → **`-7.66 ~ -8.06`** (`1,096p H0`) | 真实时钟下 `master` 窄窗（`Base=9, Div=40483, ×1.333`）已贴合 Mix9SVQ 方差；仅固定硬截断 `movetime` 下温和非对称 + 晚兜底（`FL=155%/FH=125%/Full=4`）呈微弱正向 `+2.66 Elo` (`1,500p`) |
| **高维重调已饱和老参数（>15 维大杂烩 SPSA）** | `fs-base21p` (2026-12) | 21 维 16,000 对 SPSA → STC **`-2.22 ± 4.67`** (`H0`) | 混入已多轮饱和的老维度会把 SPSA 方差拉爆并淹没信号；必须锁定未调过的 **4–10 维正交处女地** |
| **跨引擎 YXDB 与内节点写入 YXDB** | `kg24.db` / `New_Botzone600K` (2026-12) | `No_DB vs kg24.db`: **`+19.02 Elo`** (`LOS 92.1%`)；60 万内节点库 vs `No_DB`: **`0.00 ± 15.61`**（NPS **`-17%`**） | 跨引擎估值倒挂直接送局；`DatabaseWritePly > 0` + `MultiPV > 1` 写入 LMR/IIR 畸变分且 `std::map` 拖慢开局；必须使用 **纯 `MultiPV=1` 根节点 `BOUND_EXACT` 原生建库**（28.8K 库对 `No_DB` **`+35.41 Elo, LOS 99.99%`**） |
| **4-Ply 连续历史 / 杀手着提前至 Policy 前 / TT 激进老化** | H49 / H23 / H29 | H49 `-21.74` (`-3.1%` NPS)、H23 d16 节点 `+42%`、H29 `-10.22` | 挤爆 L2 / NNUE Policy 首着排序远强于杀手着 / 五子棋高置换图复用忌激进老化 |
| **完整 `Box(±3)` / 去马点 / 精确 `TH4` 线防 / 浅层关 Policy** | H1a / `C_L3_B2` / H4 / H22 | `Box(±3) -19.63`、`C_L3_B2 -7.46`、H4 `-13.12`、H22 `-30.62` | 分支膨胀 / 丢稀疏开局马点 / 计算重于省节点 / 浅层 LMP 极度依赖 Policy |
| **超短时控过拟合 SPSA / 激进 TM** | H38 / H26 / `TM_V2a` | H38 STC `+26.4` → **LTC `-12.32 H0`**；H26 `-5.37`；`TM_V2a -3.05` | 过短单步时控过拟合浅搜，留出集 LTC 成功拦截 |

### 4.2 非功能性性能优化（`[perf]` NFC）
| 方向 | 实测结果 | 否决根因 |
|---|---|---|
| 子节点 TT 预取（`make_move` 前预取子表） | `-1.46%` NPS | 早期 32B 3-entry TT 下覆盖主搜索与 `qsearch`（9 组交替 1s 成对测速），额外指令与缓存带宽竞争高于命中收益 |
| `search`/`qsearch`/`MovePicker` 模板特化 | `-0.66%` / `-0.77%` NPS | `NodeType` 模板（相对 `portable-lto`）与 `MovePicker` `P_main`/`P_VCF` 拆分（相对 `SearchManager final`）均因代码膨胀增加指令缓存压力 |
| 禁用便携 Release LTO（MSVC 19.44 对照） | `-6.13%` NPS | 关闭 LTO 吞吐显著回退，故发布构建与基准默认开启 LTO |
| `_candRow[15]` 增量行位棋盘（H13） | `-2.69%` NPS | 内层 32 邻居分支开销大于枚举节省（后由 `candCol[16]` 取代） |
| `make_move_impl` 绕过 `COMB_TABLE` / 拆单边分支（H30 / P2） | `-0.17%` / `-0.70%` NPS | EPYC L2 下无条件查表快于高误预测分支 |
| `Accumulator::move` 跳过未变 codebook（H16/H39a） | `-0.04%` / `-1.39%` NPS | 射线上 codebook 几乎每格都变，分支误预测负收益 |
| `starBlock4` 融合 `linearBatchCrelu`（H42） | `-1.77%` NPS | 寄存器压力上升引发溢出 |

> 注：早期本地微基准中已保留的零行为变更项包括默认开启便携 Release LTO 以及 `SearchManager final`（9 组配对中位数 `+1.48%`，噪声区间内主要为封闭类型层次与去虚化而保留）。

---

## 五、基于 `master @ f447fb1` 的下一步演进方向

1. **现代 Stockfish 17 搜索树机制补课（充分利用 `1/8-ply` 连续深度）**：
   - **`opponentWorsening`**（`ss->staticEval + (ss - 1)->staticEval > 0`）：零额外求值开销接入 RFP 边界与连续 LMR；
   - **All-Node Fail-Low 给父着法加历史分**（`bestValue <= alpha` 时奖励导致全线反驳的 `st.move`）；
   - **`ttThreat` 连续 LMR**（对应 Stockfish `ttCapture`）+ **接活死代码 `rootDelta` 驱动 PV LMR 缩放** + **父节点缩减反悔（`priorReduction`）**；
   - **`cont1History`/`cont2History` 接入连续 `1/8-ply` LMR `statScore`** 与根部 **`lowPlyHistory`**；
   - **连续 `nodesEffort` 时间分配曲线**（替代当前单段 `0.88 -> 0.85` 阶梯）+ fail-low 期间软停保护。
2. **高 ROI 处女地小维度正交 SPSA**（严禁混入已饱和老 21 参）：
   - `Time` 动态曲线 6 参（`TimePhase*/Fall/Stable/Instab`）、`PolicyLmr` 内部 9 参、`singular` 5 参、`ordering` 新 6 参。
3. **多线程 Lazy SMP 线程多样性与多核扩展天梯**：
   - 修复 `threads.size() < 3` 2T 零跳层分化，引入按 `threadIdx` 差异化的窗口/LMR 轻扰动，并通过集群系统评测 `1T/2T/4T/8T` 扩展效率。
4. **自研 NNUE 网络与权重演进**：
   - 依托 Momoku 相对 Rapfi 近 `1.5×–1.95×` 的推理吞吐与自动化自弈集群，持续迭代自主训练的下一代 NNUE 网络结构与权重。
