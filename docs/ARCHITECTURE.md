# Momoku 引擎架构、设计取舍与优化历史

> **基线快照**：`master @ 7b6a49a`（已合入至 PR #92、PR #87 与未裁切 `SQUARE2_LINE3`，15×15 Freestyle Gomoku，支持单线程与 Lazy SMP 多线程及 WebAssembly）  
> **参考定位**：本文档记录 Momoku 各个核心模块的代码位置、机制不变量、关键设计取舍、已验证的优化演进历史，以及已证伪方案档案（防止重复探索）。

---

## 一、全局架构与代码地图

```mermaid
flowchart LR
    PROTO["UCI / WASM 协议入口<br/>src/protocol/uci.cpp + wasm_entry.cpp"] --> ENG["Engine 门面 & 选项<br/>src/engine.*"]
    ENG --> TP["ThreadPool & Worker (Lazy SMP)<br/>src/threads.*"]
    TP --> ID["迭代加深 / Aspiration / 动态 TM<br/>src/search.cpp + src/time_management.*"]
    ID --> AB["Worker::search (PVS)<br/>src/search.cpp"]
    AB --> QS["Worker::qsearch (局部冲四)<br/>src/search.cpp"]
    AB <--> TT["TranspositionTable (无锁原子 64B 5-slot)<br/>src/tt.*"]
    QS <--> TT
    AB --> MP["MovePicker (SoA) & History<br/>src/move.* + src/history.h"]
    QS --> MP
    AB <--> POS["Position (位棋盘/棋型/candCol)<br/>src/position.* + src/eval.*"]
    MP --> POS
    AB --> NNUE["Nnue (双视角懒同步 Mix9SVQ)<br/>src/nnue.* + src/nnue/*"]
    MP --> NNUE
    QS --> NNUE
```

| 模块 | 文件 | 核心职责 |
|---|---|---|
| 通用类型与棋盘常量 | `src/common.h` | `Square`、`Piece`、`FType`（7 档威胁）、`CAND_RANGE = 3`、`Value` / `VALUE_MATE`、`Depth`（半层刻度） |
| 棋盘状态与候选集 | `src/position.h`, `src/position.cpp` | 4 向 2-bit 行编码、`Unit`（8B）、`MoveRestore`（256B 日志悔棋）、`candCol[16]` / `occCol[16]`、Zobrist |
| 经典单线与组合棋型 | `src/eval.h`, `src/eval.cpp` | 16 种单线棋型 `LinePattern`、`LINE_TABLE`、3,876 维无序 `CombIndex`、经典 value/policy 权重表 |
| NNUE 求值器与原生后端 | `src/nnue.h`, `src/nnue.cpp`, `src/nnue/*` | 线程级双视角 `Evaluator`、Mix9SVQ 增量 `Accumulator`、按 ISA 独立的零 SIMDe 后端（`scalar/sse41/avx2/avx512/wasm`）、流式 LZ4 |
| 着法生成与排序 | `src/move.h`, `src/move.cpp`, `src/history.h` | 强制手生成（含 `b4Pos` 反防 `collectT4H3Defence`）、SoA `MovePicker`、NNUE Policy / History / ContHist / CounterMove 评分 |
| 搜索与剪枝核心 | `src/search.h`, `src/search.cpp` | `checkMate`、迭代加深、Aspiration、PVS、TT/Razoring/RFP/IIR/LMP/SE/Policy-LMR、`qsearch`（含 `opT5` 快路径）、`singleForcedMove` / `singularRoot` 与动态 TM 停机 |
| 可调参数元数据 | `src/search_params.h` | 40 项 POD `SearchParams` 快照与反射表（零热路径 `std::map` 访问） |
| 置换表 | `src/tt.h`, `src/tt.cpp` | 64B 缓存行对齐 5-slot `TTBucket`、12B 无锁原子带 32-bit XOR 校验 `TTEntry`、大页分配 |
| 时间管理与开局规则 | `src/time_management.*`, `src/opening.h` | 步数相位 S 型时间分配、Swap1 平衡开局 `(7,1)` / 边缘开局独立扩框 / 换手判断 |
| 线程池、门面与协议 | `src/threads.*`, `src/engine.*`, `src/protocol/*` | Lazy SMP 线程池与多核投票、`Engine` 生命周期、UCI 命令行与 WebAssembly 导出入口 |
| Web 计算器前端 | `web/` | 浏览器端 WASM SIMD128 / Relaxed SIMD 多线程分析与对弈界面（GitHub Pages / Cloudflare Pages） |
| 调优、集群与审计工具链 | `scripts/momoku_tune.py`, `scripts/momoku_cluster.py`, `tests/*` | `verify`、`bench`、`bench-ab`、Pentanomial SPRT、SPSA、跨平台分布式集群、异常检测与 `verify-games` 独立审计、`pr-check` |

---

## 二、核心组件详解与设计取舍

### 2.1 棋盘状态、增量棋型与候选点几何

- **代码位置**：
  - 数据结构：`src/position.h:34-112`（`Range`、`Unit`、`MoveRestore`、`StateInfo`、`Position`）
  - 落子 / 悔棋：`src/position.cpp`（`make_move_impl<MaintainClassicalEval>`、`undo`、`PackedUnit` 布局优化）
  - 候选掩码表：`src/position.cpp:33-60`（`S2L3_COL_MASK[225][16]`）
  - 单线与组合表：`src/eval.h:39-125`、`src/eval.cpp`
- **关键机制**：
  1. **8 字节 `Unit` + 紧凑日志悔棋**（PR #10, PR #77）：每个空点仅存 4 个方向字节 `LinePatternPair line[4]` + `typePair`（双 4-bit `FType` 缓存）+ `square`（共 `sizeof(Unit) == 8`）。PR #77 进一步优化了 `make_move_impl` 威胁更新与日志写入，NFC 提速 **`+2.92%` (d14) / `+2.70%` (d20)**。
  2. **编译期分离经典分维护**（PR #25）：`make_move_impl<false>` 在 NNUE 模式下跳过 `st.valueP1` 经典全局分加减；仅当加载经典评估时走 `<true>`。
  3. **7 档威胁等级 `FType`**：`TNone / TH3 / T4 / TDH3 / T4H3 / TH4 / T5`，每个空点仅记入其最强档位到 `st.cntT[FType][Side]`。
  4. **未裁切 `SQUARE2_LINE3` 列位棋盘候选集 `candCol[16]` / `occCol[16]`**（PR #52, `8855f59`, PR #85）：
     - `StateInfo` 中以 32B 对齐的 `uint16_t candCol[16]` 维护 `SQUARE2_LINE3`（`LINE3 ∪ KNIGHT`：四向距离 1–3 + 八个马步偏移）；
     - `8855f59` 将 `CAND_RANGE` 由 `2` 提升至 **`3`**，不再裁切外圈 `dist=3` 共线射线点，完整对齐 Rapfi `SQUARE2_LINE3`（同时仍排除非共线 `dist=3` 角点与 `dist=4` 死点）；
     - PR #85 将边缘开局自动扩框与 `Swap1` 解耦，常规模式与经典 UCI Policy 同样覆盖边缘开局。
- **关键取舍**：
  - **为何用 `16×uint16_t candCol[16]` 而非 `_cand[1024]` 或 `4×uint64_t candBB[4]`？**  
    实测 9 轮 `bench-ab` 对决（H43）：`candCol[16]` 在单条 256-bit AVX2 寄存器内完成 `(prev | mask) & ~occ`，`undo()` 为零开销，`tzcnt` 直接得 `(x, y)` 无需查表，NFC 下 `+0.86%`、S2L3 下 **`+3.43%`**（9/9 全胜），优于 `candBB[4]` 与 `_cand[1024]`。
  - **为何用 `SQUARE2_LINE3` 而不开放完整 `Box(±3)`？**  
    完整 `Box(±3)` 引入大量死角点导致中盘分支膨胀、NPS 降 `-3.07%` 且 STC **`-19.63 Elo` (`H0_REJECTED`)**；而保留 `LINE3 ∪ KNIGHT` 兼顾了稀疏开局马点（`+9.48 Elo`）与外圈 3 格共线延展。
  - **为何不扩展 `FType` 到 14 档（对齐 Rapfi `Pattern4`）？**  
    虽可将 `FType` 扩至 14 档不增字节，但将 `trivialMove` 放宽到 `== TNone` 导致浅层节点暴涨 `+20.8%`（H45 `-9.99 Elo`）；用 14 档驱动 LMR 亦导致 d16 节点涨 `+9%`（H48 `-6.20 Elo`）。维持现有 7 档更紧凑高效。
  - **为何不在 `make_move_impl` 拆分单边 `oldLine[P1] != newLine[P1]`？**  
    实测拆分支后因分支误预测反而使 d18/d22 NPS 下降 `-0.65% ~ -0.70%`；EPYC 1 MiB L2 下无条件查表更快。

---

### 2.2 着法生成与排序（`MovePicker` + 历史启发）

- **代码位置**：
  - 选点器：`src/move.h`、`src/move.cpp`（`MovePicker::genMove` L397、`genVCFMove` L482、`extraScore` L516、`popBestMove` L345）
  - `T4H3` 精确防守与 `b4Pos` 反防：`src/move.cpp:45-210`（`findB4CompletionSquares`、`collectB3CounterDefences`、`collectT4H3Defence`）
  - 历史表定义：`src/history.h:31-72`（`StatsEntry<int16_t, 10000>`、`MainHistory`、`CounterMoveHistory`、`ContinuationHistory`）
  - 历史更新：`src/search.cpp`（`statBonus`、TT 截断更新、beta 截断奖惩）
- **关键机制**：
  1. **强制手优先级阶梯**（`src/move.cpp:397-480`）：  
     空盘天元 → 己方 `T5` → 对手 `T5`（优先 O(1) 读取 `st.T5Square` 缓存）→ 己方 `TH4` → 对手 `TH4`（扫描包围盒内 `type(us) >= T4 || type(op) >= T4`）→ 对手 `T4H3`（PR #75 补齐 Rapfi 式 `b4Pos` 反冲四牵制与中和点 `collectT4H3Defence`）→ 常规 `candCol[16]`。
  2. **SoA 无零初始化布局与向量化选优**（PR #80）：`MovePicker` 将 `ExtMove` 拆为紧凑 SoA（`alignas(32) int16_t moveVals[MAX_MOVE]` + `Square moveSqs[MAX_MOVE]`），消除每节点 ~1.8 KiB 冗余清零，使 `findBestMoveIndex()` 可自动向量化；`extraScore()` 在单选且不进 Policy-LMR 时早退，并在 2 的幂历史除数下走无分支移位除法。
  3. **全深度 NNUE Policy + 多层历史排序**（`src/move.cpp:516-590`）：
     - `shouldUseNnuePolicy()`：只要 `NNUEPolicyWeight > 0`（默认 `52`）且 `depth >= NNUEPolicyMinDepth`（默认 `1`），且非 `T5/己方TH4` 即调用 NNUE Policy；
     - NNUE 策略分从 `int(nnueLogit * NNUEPolicyWeight)` 起算，加上 `mainHistory / hDiv + cont1History / hDiv + cont2History / hDiv`（向零截断，威胁除数 `161`、安静除数 `266`），非 `opT5` 局面均启用安静防守历史与 `CounterMoveBonus`（`29`，PR #64 放开 `!opT5`），总分限幅 `[-30000, 30000]`。
  4. **1-ply + 2-ply 连续历史**（PR #50）：`cont1History[side][prev1][sq]` 与 `cont2History[side][prev2][sq]`（合计 ~405 KiB，驻留 L2），仅参与 `MovePicker` 排序，**不重复计入 LMR**。
- **关键取舍**：
  - **为何保持 100% 负历史惩罚（malus）与非 PV TT fail-low 惩罚？**  
    核对 `dhbloo/rapfi`（`history.cpp:93-131`）与 Stockfish 源码确认两者均采用全额 `-bonus` 惩罚；实测将 malus 减至 55% 并改显式历史 LMR 在 5,012 局 STC 下亏损 **`-5.68 ± 5.85 Elo` (`H0_REJECTED`)**。五子棋落子不移动，被反驳的安静着持续有效。
  - **为何放弃对手 `TH4` 精确线防交集（H4）？**  
    两次全盒扫描 + bitset 造成 `-4.0%` NPS 损失，远大于 `-1.4%` 节点节省，STC 实测 **`-13.12 Elo` (`H0_REJECTED`)**；保留 `type>=T4` 单次扫描更优。
  - **为何坚持 `NNUEPolicyMinDepth = 1` 全深度调用 Policy？**  
    尝试抬到 `depth >= 3`（H22）虽提速 `+7.4%` NPS，但浅层受 LMP 限制仅搜前 3–4 着，失去 NNUE Policy 排序导致 STC **`-30.62 Elo` (`H0_REJECTED`)**。
  - **为何只做 1+2-ply 而不加 4-ply `cont4History`（H49）或 2-Slot Killer？**  
    4-ply 挤爆 L2（`-3.1%` NPS、`-21.74 Elo`）；`2-Slot Killer` 在 PR #59 重标定后的基线上复测 `expE3` 为 `-1.87 Elo`，已被强化后的 `cont1/cont2` + Policy 完全吸收。

---

### 2.3 评估体系（Rapfi Mix9SVQ NNUE + 经典评估）

- **代码位置**：
  - 线程级评估器与同步：`src/nnue.h`、`src/nnue.cpp`（`Evaluator::sync`、`Nnue::evaluate`、`Nnue::evaluatePolicy`）
  - 增量累加器与算子契约：`src/nnue/backend.h`、`src/nnue/nnue_accumulator.h`、`src/nnue/nnue_accumulator.cpp`（`Accumulator::move` / `undo`）
  - 价值与策略头入口与权重流：`src/nnue/network.h`、`src/nnue/network.cpp`、`src/nnue/weight_stream.*`、`src/nnue/weights.cpp`
  - 按 ISA 独立的原生算子后端（零 SIMDe，PR #67 / #70 / #72）：`src/nnue/backends/backend_{scalar,sse41,avx2,avx512,wasm}.cpp`
- **关键机制**：
  1. **双视角懒同步**：`Evaluator` 维护 `accumulators[2]`（黑/白视角各一），仅在真正调用 `evaluate` / `evaluatePolicy` 时回退到与 `Position` 的公共前缀并增量 `move()`，跳过所有被剪枝/TT 截断的节点。
  2. **全栈原生 SIMD 优化**（PR #12, #22, #31–#35, #37, #62, #63, #67, #70, #72）：
     - 加载期零 permute 权重预重排与符号偏置折叠，彻底消除推理期跨通道 permute；
     - 4 向射线按距离交错更新 + 预计算 25-bit 分组提交掩码 + 2× 展开 + `mapSum` 预取 + 持久 `deltaConv`；
     - AVX-512 融合 `starBlockFused` 与 16-ZMM 寄存器常驻 4-way Policy；WebAssembly 原生 SIMD128 与 Relaxed SIMD 内核；
     - 流式 LZ4 权重加载消除 ~13 MiB 峰值内存；`NNUEHugePages`（`auto/on/off`）减少 TLB miss。
  3. **当前 CPU 热点画像**（`master @ 86003fe`，Zen 5 AVX512VNNI 4s 实战中局 `perf` 采样，~`665k NPS`，单核速度达同权重官方 Rapfi 的 **`1.87× ~ 1.95×`**）：
     - `Accumulator::move`：**37.1%**
     - `starBlock4<64, 64>` + `evalValueHead`：**19.9%**（`15.8% + 4.1%`）
     - `Position::make_move_impl<false>`：**9.5%**
     - `Nnue::evaluatePolicy`：**8.6%**
     - `MovePicker`（`nextMove` + `extraScore` + `popBestMove`）：**8.8%**
     - `TranspositionTable::probe`：**4.6%**，`Worker::search`：**3.7%**
- **关键取舍**：
  - **静态评估校正（Correction History）已证伪**：v2（`-5.13`）、v3（`-20.02`）、H40 `<4KiB` L1 轻表（`+1.03 ± 14.81 H0_REJECTED`）均未通过——Mix9SVQ 静态分本身校准度极高。
  - **`Accumulator::move` 跳过未变 codebook（H16/H39a）与 `starBlock4` 融合 CReLU（H42）均已证伪**：前者分支误预测 `-1.39%`，后者寄存器溢出 `-1.77%`。

---

### 2.4 主搜索树（PVS、剪枝、延伸与缩减）

- **代码位置**：`src/search.cpp:28-260`（纯函数契约）、`src/search.cpp:277-755`（迭代加深、Aspiration、`singleForcedMove`/`singularRoot` 与动态 TM）、`src/search.cpp:758-1240`（`Worker::search`）
- **深度刻度约定**：**`2` 单位 = `1` full ply**（支持半层 `±1` 精确缩减/延伸；常规 `newDepth = depth - 2`，`opT` 减 `1`，`opT5` 减 `0`）。
- **节点执行流水线与不变量**：

| 步骤 | 位置 | 机制 | 关键不变量 / 设计取舍 |
|---|---|---|---|
| **入口与杀棋捷径** | `search.cpp:28-51, 780-810` | `check_time()`、`checkMate()`、平局、`threads.stop`、`MAX_PLY`、杀棋距离裁剪 | `checkMate` 在己方有 `TDH3`/`T4H3` 时必须确认对手无 `T4`/`T4H3`/`TH4` 反冲四（PR #15 修复）；`Stack` 紧凑维持 `<= 24B`（PR #80） |
| **Step 4 TT 截断** | `search.cpp:192-195, 835-880` | `can_tt_cutoff`: `!PvNode && ttDepth >= depth && bound 匹配` | PR #42 解锁非 PV 精确深度截断（+19.3 Elo LTC）；PR #64 在 `!opT5` 截断时同步安静防守历史 |
| **Step 5 静态评估** | `search.cpp:882-898` | `opT` 继承 `-(ss-1)->staticEval`（`opT5` 直跳 `moves_loop`）；`ttHit` 复用 `ttData.eval` 并用 `ttData.value` 精化 | **PR #84 (`A4`)** 禁止把 `opT` 下的父取反代理分写入 `TTEntry.eval`（消除 TT 静评污染）；**PR #91 (`D1`)** 用无副作用 `Position` 副本为根 `(ss-1)/(ss-2)->staticEval` 写入真实前两步静态分，消除 `+rootStaticEval` 伪 tempo 哨兵 |
| **Step 6 Razoring** | `search.cpp:900-913` | `!opT && !st.cntT[T4H3][op] && !PvNode && depth < 14 && eval + margin < alpha` → 调 `qsearch`，仅 `value <= alpha \|\| stop` 返回 | PR #55 补齐威胁与 fail-high 保护；放弃 Rapfi 极紧浅层 Razor（`6/11/2`, `-16.84 Elo`）——Momoku `qsearch` 非全盘 VCF 无法承接 `13..61 cp` 窄窗 |
| **Step 7 RFP** | `search.cpp:154-164, 915-927` | `!PvNode && !opT && !ttPv && depth < 12 && eval - futMargin >= beta` → 返回 `(eval + beta)/2` | PR #40 允许 `ttMove` 存在时 RFP（`+40` 缓冲），`improving` 收紧至 `3/4`（+25.3 Elo LTC）。放弃无上限线性 RFP（H14 `-8.91`）及断层高深线性延伸（`-5.34`） |
| **Step 9 IIR** | `search.cpp:929-937` | 无 `ttMove` 且 `(PvNode \|\| (cutNode && depth >= 7))` → `depth -= 2`（PR #59 SPSA 调至 2） | 放弃 PV 深度滞后 IIR（PR #64 后 LTC `H0_REJECTED`） |
| **Step 12 循环前 LMP 与浅层剪枝** | `search.cpp:950-1006` | ① **循环前 LMP 守卫**（PR #80）：`(moveCount + 1) > lmpLimit` 在调 `mp.nextMove()` 前提前 `break`，跳过无用全盘选点与 Policy 推理；② `dispersed` 受攻远距剪枝（`d<=3, dist>2`）；③ `trivialMove` 浅层跳过（`d<=3`，**`continue`** 不跳战术着） | 放弃非线性 Rapfi LMP（H32 `-47.06`）、Forward Futility（H41 `+0.64`）和 Policy 硬自适应 LMP（`-19.56`） |
| **Step 14 Singular Extensions** | `search.cpp:140-152, 1010-1035` | `d >= 10`、`ttMove` 下界且 `ttDepth >= d - 6`：`singularBeta = ttVal - 1.5*d`，支持单延 `+2`、双延 `+4`（`!PvNode && val < sBeta - 50`）、Multi-Cut、负延 `-2` | PR #30 贡献 **+40.7 Elo LTC** |
| **Step 15/16 Policy-LMR & `cutNode`** | `search.cpp:102-138, 1045-1075` | 二维 `0.45*logD*logM` + `PolicyLmrBias(486)/Scale(252)/Max(500)` + `ttPv(-2)` / `cutNode(+2)` / `!improving(+1)` / `givesThreat(-2)`；`childCutNode = (lmrDepth < newDepth \|\| PvNode) ? true : !cutNode`；重搜深度按 `value - bestValue` 动态 ±2 半层 | PR #29、PR #41、PR #54（修复 `Cut=94.7%` 病灶，LTC `+14.09 Elo`）、PR #59 SPSA 重锚。注：原始无界负 logit 在边线冷门着上会拉满缩减，已列为下阶段 **Softmax 有界 Policy-LMR** 重点改造项 |
| **Null Move / ProbCut / FHR / `cutoffCnt` / `alphaRed`** | — | **有意不启用** | 均已在 STC/LTC 实测证伪（见第四节） |

---

### 2.5 静态 / 局部冲四搜索（`qsearch`）

- **代码位置**：`src/search.cpp:1244-1410`（`Worker::qsearch`）、`src/move.cpp:482-514`（`MovePicker::genVCFMove`）
- **关键机制**：
  - 主线程进入 `qsearch` 时轮询 `check_time()`，所有 worker 看到 `threads.stop` 立即返回 `VALUE_ZERO`（PR #53）；
  - `opT5` 强制防跳过 `staticEval`（PR #11），且 `opT5 == 1` 单一必应走**直接快路径**绕过 `MovePicker` 实例化（PR #80，约占 26% `qsearch` 节点）；
  - 其余局面先查 TT 复用 `eval` 做 stand-pat，`genVCFMove` 仅在对手上一手附近 `EXPAND_L4` 生成局部 `>= T4` 冲四着并配合 `QSearchQuietLimit = 5` 收尾。
- **关键取舍**：
  - **定位为“局部激战稳定器”，不做无界全盘 VCF / Rapfi 式 QVCF**：  
    全盘 VCF（H34 节点暴涨 7×、`-72.57 Elo`；Track 1 全局 `T4H3` 仅 `+2.46 Elo`）、Rapfi 式 `selfLast + EXPAND_S2L4` QVCF（H46 `-52.85`、H46b `-55.86`）以及高触发率中层 VCF（`-42.56 Elo`, NPS `-30.2%`）均已证伪。实测 103 起短杀漏算中 18.4% 可由 `<0.2 ms` 无 NNUE 纯 VCF 解决，未来若引入需采用严格低频门控或 Root 验毒盾牌。

---

### 2.6 置换表（`TranspositionTable`）

- **代码位置**：`src/tt.h`、`src/tt.cpp`
- **关键机制**：
  - 64B 缓存行对齐 `TTBucket`，内含 5 个 12B `TTEntry`（4B padding）；
  - **无锁原子读写**（PR #68）：通过原子载荷与完整 32-bit XOR 校验（`uint32_t(key) ^ words[0] ^ words[1]`）消除 Lazy SMP 下的撕裂读与 TSan 数据竞争；
  - 替换评分 `replacement_score = depth - age`，保留更深条目（同 key 非 exact 写入若 `depth + 2 < prev.depth` 则保留旧值）。
- **关键取舍**：
  - 不启用子局面 TT 预取（`-1.46%` NPS，`bench/experiments.md`）；不加大 TT 年龄惩罚（H29 `-10.22 Elo`）。

---

### 2.7 动态时间管理、提前停机与开局规则

- **代码位置**：
  - 预算分配：`src/time_management.h`, `src/time_management.cpp:35-58`
  - 动态停机与提前退出：`src/search.cpp:166-220`（`resolve_previous_search_context`、`should_stop_singular_root`）、`src/search.cpp:525-755`
  - 开局规则：`src/opening.h`、`src/position.cpp`（`apply_candidate_expansion`）
- **关键机制**：
  1. **阶段相位曲线**（PR #47，留出集 LTC **`+40.77 Elo`**）：  
     $$\text{phaseScale}(\text{ply}) = 0.75 + \frac{0.80}{1 + \exp((\text{ply} - 52)/14)}$$
     单手硬上限 `max(1 ms, 剩余时间 × 80% − MoveOverhead)`，默认 `MoveOverhead = 10 ms`。
  2. **迭代动态缩放与完整性回滚**：`dynamicFactor = 1.20 * fallingEval * instability * reduction * effortScale`；PR #58 修复每层完成态刷新与中止必败回滚保护。
  3. **棋钟模式专属提前停机**（PR #83, PR #87）：
     - **`singleForcedMove`**（PR #83）：仅在真实棋钟模式（非 `movetime`/`depth`/`nodes`）且仅有唯一合法着法时，先查 TT 复用已有深度/评分后即时出着，省去浪费整手时间；
     - **`singularRoot`**（PR #87）：参考 Rapfi，在纯棋钟模式（`MultiPV=1`）下若全部根着中仅存 1 步非必败着且连续稳定达到所需深度，提前停机把时钟留给关键中盘。
  4. **Swap1 与边缘开局扩框**（PR #28, PR #85）：第 1 手固定平衡点 `(7,1)`；边缘开局自动扩展候选框并将规范扩展区哈希混入根 Zobrist 键隔离 TT（PR #85 已将边缘扩框推广至非 Swap1 常规对局与经典 Policy）；第 2 手在完成至少 1 层搜索且 `score < 0` 时选择交换。

---

### 2.8 多线程 Lazy SMP 现状（已修复核心并发与投票缺陷）

- **代码位置**：`src/threads.h`、`src/threads.cpp`、`src/search.cpp`（`pick_next_depth`）、`src/tt.cpp`
- **现状**（PR #68 `694ebf2` / `d9ec615` + PR #71 `973c845` / `ae25951`）：
  - **已修复并合入主线的 4 项核心并发/投票缺陷**：
    1. **TT 无锁原子化**（`src/tt.cpp`）：消除非原子结构拷贝与原地写造成的撕裂读与 UB；
    2. **线程池死锁与生命周期修复**（`src/threads.cpp`）；
    3. **`completedDepth` 原子跨线程读写**（`std::atomic<Depth>`）；
    4. **`get_best_thread` 必败投票修复**（含 3+ 线程深层必败优先延缓被杀与向非必败线程切换回归测试）。
  - WebAssembly 构建已支持最高 32 线程（`hardwareConcurrency` 封顶 32，PR #71）；分布式评测集群支持 `--threads N` 多线程 SPRT 与 `1T/2T/4T/8T` 扩展性锦标赛。
  - **待推进事项**：当前常规 PR 验收门控仍默认 `Threads=1`；多核下的线程搜索多样性（2T 深度跳层 / 窗口与 LMR 扰动）及大规模 `4T/8T` 多核扩展性天梯评测为后续专项优化方向。

---

### 2.9 当前核心搜索参数快照（`src/search_params.h` @ `7b6a49a`）

| 类别 | 参数与当前默认值（`7b6a49a`，PR #59 28 参联合 SPSA 后） |
|---|---|
| **NNUE 控制** | `NNUEValueScale=100`, `NNUEPruning=0`, `NNUERazorScale=100`, `NNUEFutilityScale=100`, `NNUEMoveCountScale=100` |
| **剪枝** | `RazorMaxDepth=14`, `RazorBase=43`, `RazorQuad=12`, `FutilityMaxDepth=24`, `FutilityBase=35`, `FutilitySlope=34`, `FutilityTtSlope=42`, `IIRCutDepth=7`, `IIRReduction=2`, `LMPDepthCoeff=11`, `LMPBase=1`, `TrivialPruneDepth=3`, `DispersedPruneDepth=3`, `DispersedDistance=2`, `QSearchQuietLimit=5` |
| **Aspiration** | `AspirationMinDepth=5`, `AspirationDeltaBase=9`, `AspirationDeltaDiv=40483` |
| **排序与 Policy-LMR** | `PolicySelfWeight=83`, `PolicyOppWeight=101`, `HistoryThreatDiv=161`, `HistoryQuietDiv=266`, `CounterMoveBonus=29`, `HistoryBonusQuad=24`, `HistoryBonusLin=73`, `HistoryBonusBias=107`, `NNUEPolicyWeight=52`, `NNUEPolicyMinDepth=1`, `PolicyLmrBias=486`, `PolicyLmrScale=252`, `PolicyLmrMax=500` |
| **时间管理** | `MoveOverhead=10`, `TimeMovesToGo=20`, `TimeOptimumPct=100`, `TimeMaximumPct=400`, `TimeIterStopPct=60` |

---

## 三、已合入主线的优化演进历史（PR #4 → #92）

> 注：所有功能/调优/重构 PR 均经 `verify --asan` + Pentanomial SPRT + `verify-games` 独立审计合入；LTC 数据均来自严格留出集 `ltc_validate_256.json`。完整 11 里程碑（PR #24 → #64，累计 `+535.1 Elo`）22,000 局循环赛折线图见 [README.md](../README.md)。

### 第一阶段：NNUE 移植、SIMD 引擎提速与基础搜索（PR #4 – #37）
| PR / Commit | 类型 | 核心内容 | 实测效果 |
|---|---|---|---|
| PR #4 (`04e957e`) | `[feature]` | 用 Rapfi 校验重建平衡公开开局库（后续 `adbf9bc` 扩至 STC 2048 / LTC 1024，±60 cp 窗口） | 消除开局库偏置 |
| PR #5 (`8d298b8`) | `[tune]` | 启用高深 NNUE Policy 排序 | 留出集 LTC **`+64 Elo`** |
| PR #7–#11 | `[perf]` | LMP 超限 `break`、AVX512VNNI 预设、Cut 节点晚安静着缩减、日志直接悔棋、`opT5` 跳过 `qsearch` 静态评估 | 显著提速与减节点 |
| PR #12 (`645ae8a`) | `[perf]` | 原生移植 Rapfi Mix9SVQ 推理进 Momoku（后续 PR #19 静态链接移除 C 桥接） | 消除桥接开销 |
| PR #15 (`1d44f83`) | `[bugfix]` | 修复 `checkMate` 忽略对手反冲四/双四/四三的错误判胜 | 消除战术误判 |
| PR #22 (`1ecc339`) | `[perf]` | 新增 AVX-VNNI INT8 构建预设 | **`+19.7%` NPS** |
| PR #25 (`c470133`) | `[perf]` | NNUE 模式编译期跳过经典全局分维护（`make_move_impl<false>`） | NFC 提速 |
| PR #26–#27 | `[feature]`/`[tune]` | 全深度 NNUE Policy 排序 + Policy LMR 及其首轮 SPSA 标定 | 大幅棋力跃升 |
| PR #28 (`87ca7fb`) | `[feature]` | Rapfi 风格 Swap1 开局平衡着、边缘扩框与换手逻辑 | 完备 Swap1 支持 |
| PR #29 (`8ea49e3`) | `[feature]` | 二维 `logD*logM` + 多因子（`ttPv`/`cutNode`/`improving`/`givesThreat`）Policy LMR | 显著压缩搜索树 |
| PR #30 (`2a21fe3`) | `[feature]` | Singular Extensions + Double SE + Multi-Cut + Negative Extension | 留出集 LTC **`+40.7 Elo`** |
| PR #31–#35, `646e70d`, `d7c8a0d` | `[perf]`/`[refactor]` | Mix9SVQ 全栈 SIMD 优化：HugePages、mapping 预取、4 路 `starBlock4`、分块提交、持久 `deltaConv`、原生 int32 累加器、射线交错、流式 LZ4 权重解码 | 累计大幅提升 AVX512/AVX2 NPS 并消减 ~13 MiB 峰值内存 |

### 第二阶段：Stockfish 风格剪枝解锁与校验基础设施（PR #40 – #46）
| PR / Commit | 类型 | 核心内容 | 实测效果 |
|---|---|---|---|
| PR #40 (`468ba16`) | `[feature]` | 解锁有 `ttMove` 时的 RFP + `improving` 3/4 缩窗 + fail-soft | 留出集 LTC **`+25.34 ± 18.04 Elo`**（206 对） |
| PR #41 (`0fbe3ed`) | `[feature]` | LMR 重搜涨跌自适应深度（±2 半层）与 `!cutNode` 翻转 | 留出集 LTC 通过 |
| PR #42 (`8de83c5`) | `[feature]` | 非 PV 精确深度 TT 截断不限 `cutNode` | 留出集 LTC **`+19.3 Elo`** |
| PR #46 (`757d418`→`b68d815`) | `[infra]` | 第 100 手起，最近连续 8 手精确评分都在 ±20 cp 内即可判和，硬上限 140 手，五连优先 | 对局耗时省 26–30%，LTC 误判 0.29% |

### 第三阶段：单线程搜索深化与调参（PR #47 – #55）

每行的 Elo 和误差区间均对应当次 PR 与其基线的对局。
| PR / Commit | 类型 | 核心内容 | STC `[0,+20]` | 留出集 LTC |
|---|---|---|---|---|
| **PR #47** (`20c20c9`→`025b01e`) | `[feature]` | 步数相位曲线 `phaseScale(ply)` + 动态时间管理 | `+53.88 ± 32.02` (91p) | **`+40.77 ± 24.43 Elo`** (107p, `[0,+15]`) |
| **PR #48** (`a94dc26`) | `[tune]` | Round-1 27 参联合 SPSA（仅 `stc_tune_256.json`） | `H1_ACCEPTED` (682p) | **`+13.79 ± 10.74 Elo`** (378p, `[0,+15]`) |
| **PR #49** (`064b987`) | `[tune]` | Round-2 28 参正交 SPSA（Aspiration/剪枝/LMR/排序） | `+16.17 ± 12.61` (516p) | **`+22.93 ± 17.35 Elo`** (129p, `[0,+15]`) |
| **PR #50** (`2eb76fd`) | `[feature]` | 1-ply + 2-ply 连续历史表 `cont1History` / `cont2History`（d12 节点 `-15.7%`） | `+27.99 ± 21.32` (199p) | **`+15.14 ± 12.21 Elo`** (356p, `[0,+15]`) |
| **PR #51** (`73b291c`) | `[tune]` | Continuation History 后 16 参精准 SPSA 重标定 | `+18.97 ± 15.26` (275p) | **`+14.61 ± 11.56 Elo`** (345p, `[0,+15]`) |
| **PR #52** (`f3fc536`) | `[refactor]` | `candCol[16]` 替代 `_cand` 数组，生成 `(LINE3 ∪ KNIGHT) ∩ Box(±2)` | 开局马点 `+9.48 Elo` | **`+0.54 ± 12.03 Elo`** (324p, `simplify [-15,+2]`) |
| **PR #53** (`5511efb`→`b00df5a`) | `[bugfix]` | `qsearch()` 入口 `check_time()` + 全 worker `threads.stop` 立即退出 | 纯 NFC | `linux-debug` + ASan + 回归测试 (`qnodes==1`) |
| **PR #54** (`e987792`) | `[refactor]` | 修复非缩减 `NonPV` 子节点 `cutNode` 交替（`Cut 94.7%` 病灶）+ `PolicyLmrBias 408→458` | `+2.69 ± 13.79` (452p) | **`+14.09 ± 20.92 Elo`** (111p, `simplify [-15,+2]`, `LOS 90.7%`) |
| **PR #55** (`ad35441`→`3009d05`) | `[refactor]` | Razoring 补齐 `!opT && !st.cntT[T4H3][op]` 与 `qsearch` fail-high 保护 + 回归测试 | `+3.9` (初版) | **`-3.83 ± 7.66 Elo`** (861p, `simplify [-15,+2]`, `LLR=+2.947`) |

### 第四阶段：分布式集群、全栈原生 SIMD、WebAssembly、Lazy SMP 修复与架构纠偏（PR #57 – #92）

| PR / Commit | 类型 | 核心内容 | 实测效果 / 验证结果 |
|---|---|---|---|
| **PR #57 / #66** | `[infra]` | 跨平台多节点分布式 SPRT & 锦标赛集群（`scripts/momoku_cluster.py`）与深色实时 HTML 看板 | 支撑 64+ 槽位多机并跑与 22,000 局天梯 |
| **PR #58** (`31922aa`) | `[bugfix]` | 每层刷新已完成根状态并在中止必败回滚后重新发布合法 PV | 消除中途停机回滚异常 |
| **PR #59** (`4bce5c9`) | `[tune]` | 后 PR #55 28 参联合 SPSA 重标定（仅 `stc_tune_256.json`） | STC **`+13.2 Elo`** / 留出集 LTC **`+16.1 Elo`** |
| **PR #60** (`cb457db`) | `[infra]` | 将默认 SPRT 门控收紧为 `[0, +8]`（STC/LTC）与 `[-8, +2]`（`simplify`） | 适应高成熟度基线的精细化迭代 |
| **PR #62 / #63** | `[perf]` | 25-bit 预计算分组提交掩码、2× 展开、`mapSum` 预取、权重预处理消除跨通道 permute 与 AVX-512 Policy/`starBlock` 融合 | 全线 NFC 大幅提速（AVX512VNNI 冲至 `~570–660k NPS`） |
| **PR #64** (`3469174`) | `[feature]` | 放开 `!opT5`（`opTH4`/`opT4H3`）安静防守历史、`cont1/2` 与 `counterMove` | 留出集 LTC `[0,+8]` **`H1_ACCEPTED`** |
| **PR #65 / #70–#74 / #78** | `[feature]`/`[perf]` | `src/protocol/` 拆分、WebAssembly 原生 SIMD128 & Relaxed SIMD 后端、6 路并发 Range 权重下载、最高 32 线程 Web 计算器（GitHub Pages / Cloudflare Pages） | 浏览器端原生高速多线程分析与对弈 |
| **PR #67** (`0db1039`) | `[refactor]` | Mix9SVQ NNUE 拆分为按 ISA 独立的零 SIMDe 原生后端（`scalar/sse41/avx2/avx512/wasm`），跨后端 0 ULP 一致 | 消除 SIMDe 依赖与隐式退化风险 |
| **PR #68** (`694ebf2`→`d9ec615`) | `[bugfix]` | **Lazy SMP 并发修复**：无锁原子 TT、死锁修复、原子 `completedDepth` 与 3+ 线程必败投票修复 | 扫除多线程数据竞争与投票缺陷 |
| **PR #75** (`3f564f6`) | `[bugfix]` | `collectT4H3Defence` 补齐 Rapfi 式 `b4Pos` 反冲四牵制与中和防守点 + 回归单测 | 修复复杂 `T4H3` 防守漏着 |
| **PR #77** (`df491e3`→`94543d7`) | `[perf]` | `Position::make_move_impl` 威胁更新与日志悔棋优化 + `PackedUnit` 布局静态断言 | NFC 提速 **`+2.92%` (d14) / `+2.70%` (d20)** |
| **PR #79 / #81 / #82 / #90 / #92** | `[infra]`/`[bugfix]` | 战术与统计异常告警（`blunder_to_mate`/`deep_blunder_to_mate`/`phantom_win`/`eval_cliff`/`low_clock` 按有效时控自适应缩放）、必胜/大优局延缓 140 手判和（`draw_grace`） | 精准捕获搜索盲区并消除假阳性告警 |
| **PR #80** (`8d0ed52`) | `[perf]` | SoA `MovePicker` 无零初始化布局、循环前 LMP 守卫、紧凑 `Stack (<=24B)`、`qsearch` `opT5` 单应快路径 | NFC 显著提速 |
| **PR #83** (`5761174`→`352724d`) | `[refactor]` | `singleForcedMove` 唯一合法着即时出着限定棋钟模式并补 TT 探查 | 避免唯一应手空耗钟表 |
| **PR #84** (`66aac59`) | `[bugfix]` | `A4`：禁止将 `opT` 下的父取反代理评估写入 `TTEntry.eval` | 留出集 LTC `simplify [-8,+2]` **`H1_ACCEPTED`**（`-0.74 ± 5.41`, 1,647p） |
| **PR #85** (`6fc4b8a`→`935623c`) | `[refactor]` | 边缘开局候选扩框与 Swap1 解耦并同步至经典 UCI Policy | 修复非 Swap1 边缘开局候选盲区 |
| **PR #91** (`86003fe`) | `[refactor]` | `D1`：以无副作用副本真实前两步静态分初始化根 `(ss-1)/(ss-2)->staticEval`（消除 `+rootStaticEval` 伪 tempo 哨兵） | STC `+1.88` + 留出集 LTC `simplify [-8,+2]` **`H1_ACCEPTED`**（`-0.13 ± 6.06`, 1,352p） |
| `8855f59` | `[refactor]` | 提升 `CAND_RANGE = 3` 开放未裁切 `SQUARE2_LINE3`（对齐 Rapfi `SQUARE2_LINE3`） | 消除外圈 `dist=3` 共线射线截断 |
| **PR #87** (`7b6a49a`) | `[refactor]` | 棋钟模式下引入 Rapfi 式 `singularRoot` 提前停机 | 仅存唯一非必败根着时提早省钟 |

### 同权重外部基准参考：Momoku (`86003fe`) vs 官方 Rapfi（同 `mix9svqfreestyle_bsmix.bin.lz4`）
在 AMD EPYC Zen 5（`AVX512VNNI` + LTO、`Hash=64 MiB`、`Threads=1`、`stc_tune_256.json` 前 100 开局换先各 200 局、Rapfi 完整 `InternalConfig` + `SQUARE3_LINE4` + 无库）实测：
- **`15+0` 公平包干赛（真实总钟表）**：Momoku **`W/D/L = 49 / 129 / 22`**（`56.75%`，`[1, 12, 50, 33, 4]`），**`+47.2 ± 26.5 Elo`**（95% CI `[+20.9, +74.0]`）；NPS **`573k` vs `306k`（`1.87×`）**，单手耗时 `267.2ms` vs `273.1ms`；
- **`50k` 等节点对照（纯搜索树质量）**：Momoku `W/D/L = 50 / 88 / 62`（`47.00%`，**`-20.9 ± 36.6 Elo`**），其中中后盘（`≥70` 手）Momoku `36 - 28` 占优，净负集中在前中盘（`<50` 手 `3 - 13`）。

---

## 四、已证伪 / 放弃方向档案（防重复踩坑）

> 下表所有方案均经实测统计否决，**禁止在未改变前提假设的情况下重复提交或重测**。

### 4.1 搜索、剪枝与评估校正
| 方向 | 实验代号 | 实测结果 | 否决根因 |
|---|---|---|---|
| **Static Eval Correction History** | v2 / v3 / H40 | v2 `-5.13`、v3 `-20.02`、H40 (`<4KiB`) `+1.03 ± 14.81` (`H0`, 338p) | Mix9SVQ 静态分本身高度校准；历史残差反而干扰 RFP 边界并增加缓存压力 |
| **Null Move Pruning (NMP)** | `FIX_NMP` | d12–d18 触发次数 `0` | 五子棋弃手给对手极大先手，且 `depth < 12` 已被 RFP 覆盖 |
| **ProbCut** | v2 | STC `-8.43` (`H0`) | 浅层零窗探测在五子棋战术易变局面误剪率高 |
| **Fail-High Reduction (FHR)** | H5 / H21 | H5 `-9.46` (202p)、H21 `-12.94` (188p) | 缺少全盘 VCF/活三完备护栏时，非威胁着整层缩减易漏杀 |
| **Rapfi 无上限 / 拼接高深线性 RFP** | H14 / `linear-rfp-d12-23` | H14 `-8.91` (156p)、`d12-23` `-5.34 ± 9.85` (`H0`, 878p) | `depth=2` 零边界误剪；`d=11→12` 二次接线性存在 `616→408 cp` 倒挂断层且缺连冲四护栏 |
| **Rapfi 极紧浅层 Razoring (`6/11/2`)** | `tight-razor-6-11-2` | STC `-16.84 ± 14.67` (`H0`, 382p) | Momoku `qsearch` 仅扫 `lastMove + EXPAND_L4`，缺全盘 `vcfsearch`，无法承接 `13..61 cp` 窄窗 |
| **Forward Futility Pruning** | v2#3 / H41 | v2 `-14.77` (200p)、H41 `+0.64 ± 15.14` (271p) | 已被 Step 6 Razoring 覆盖，循环内硬跳过易漏双三/做棋 |
| **Rapfi 非线性 LMP / Policy 硬自适应 LMP** | H32 / `policy-adaptive-lmp` | H32 `-47.06` (78p)、`policy-adaptive-lmp` `-19.56` (160p 快筛) | 过紧裁掉防守/转换手，或宽分布放宽与硬剪耦合失衡 |
| **全盘 VCF / Rapfi 式 QVCF / 盲触中层 VCF** | Track1 / H34 / H46 / H46b / `internal-fast-vcf` | Track1 `+2.46` (566p)、H34 `-72.57`、H46 `-52.85`、H46b `-55.86`、中层 `d>=6` `-42.56` (`-30.2%` NPS) | 无界组合爆炸、`qsearch` 攻守未拆或中残局高触发率拖崩 NPS |
| **加法 2D LMR / 14 档 FType LMR / Stockfish `cutoffCnt` LMR / Rapfi `alphaRed`** | H15 / H33 / H48 / `cutoffcnt` / `alpha-imp-red` | H15 `-1.05`、H33 `-17.04`、H48 `-6.20`、`cutoffcnt` `-4.25` (941p)、`alpha-imp-red` `+1.91` (`H0`, 3,998p) | 与现有 `Policy-LMR` 重叠或收益落入 `[0,+8]` 门槛之下 |
| **削弱安静历史负惩罚（`malus=55%`）+ 显式历史 LMR / 去 TT fail-low 惩罚** | `Split B` / `B1` | `Split B` `-5.68 ± 5.85` (`H0`, 2,506p / 5,012g) | Rapfi 与 Stockfish 均有意使用全额 `-bonus` 惩罚，静子五子棋被反驳着法持续无效 |
| **2-Slot Killer Moves / PV TT-Depth IIR** | H6→`expE3` / H2→`H1` | 后 PR #64 基线：`expE3` `-1.87` (278p)、`H1` LTC `H0_REJECTED` | 已被强化后的 `cont1/cont2` + Policy 与现有 IIR 吸收 |
| **紧致 SE / 放宽 Aspiration** | H18 / `FIX_C2` / H27 / `FIX_B2` | H18 `+2.42` (502p)、`FIX_C2 -6.35`、H27 `-26.78`、`FIX_B2 -9.90` | 现有 SE 门槛与紧凑 Aspiration（`base=9`）已贴合 Mix9SVQ 分数方差 |
| **4-Ply 连续历史 / 历史进 LMR** | H49 / H31b | H49 `-21.74` (`-3.1%` NPS)、H31b `+3.87` (449p) | 607 KiB 挤爆 L2；历史再进 LMR 与 `PolicyLMR` 重复计数 |
| **杀手着提前至 Policy 前** | H23 | `bench d16` 节点 `+42%` | NNUE Policy 首着排序质量远高于兄弟分支杀手着 |
| **TT 激进老化** (`-8*age`) | H29 | `-10.22 ± 22.36` (`H0`, 153p) | 五子棋置换图高复用，激进老化损失大量深层 TT 命中 |
| **完整 `Box(±3)` / 去马点候选** | H1a / H1b / `C_L3_B2` | `Box(±3) -19.63`、`C_L3_B2 -7.46`、`H1a -3.86` | `Box(±3)` 四角死点徒增节点；去马点丢失稀疏开局 `+9.5 Elo` 收益 |
| **精确 `TH4` 线防交集** | H4 | `-13.12 ± 24.41` (`-4.0%` NPS) | 计算开销高于 `-1.4%` 节点收益 |
| **浅层关闭 NNUE Policy** (`MinDepth=3`) | H22 | `-30.62 ± 32.35` (`H0`, 91p) | 浅层受 LMP 限制仅搜 3–4 着，极度依赖 Policy 排序 |
| **超短时控过拟合 SPSA / 激进 TM** | H38 / H26 / `TM_V2a` | H38 STC `+26.4` → **LTC `-12.32 H0`**；H26 `-5.37`；`TM_V2a -3.05` | 100ms 过度多轮 SPSA 过拟合浅搜，留出集 LTC 成功拦截 |

### 4.2 非功能性性能优化（`[perf]` NFC）
| 方向 | 实测结果 | 否决根因 |
|---|---|---|
| 子节点 TT 预取（`bench/experiments.md`） | `-1.46%` NPS | 额外指令与缓存带宽竞争高于命中收益 |
| `search`/`qsearch`/`MovePicker` 模板特化（`bench/experiments.md`） | `-0.66%` / `-0.77%` NPS | 代码膨胀增加指令缓存压力 |
| `_candRow[15]` 增量行位棋盘（H13） | `-2.69%` NPS | `make_move`/`undo` 内层 32 邻居分支开销大于枚举节省（后被 `candCol[16]` 取代） |
| `make_move_impl` 绕过 `COMB_TABLE` / 拆单边分支（H30 / P2） | `-0.17%` / `-0.70%` NPS | EPYC L2 下无条件查表快于高误预测分支 |
| `ExtMove` 去默认构造 + `qsearch` 零 T4 早退（H35） | `-0.82%` NPS | GCC 15 LTO 已消除冗余写（后由 PR #80 SoA 布局整体替代） |
| `Accumulator::move` 跳过未变 codebook（H16/H39a） | `-0.04%` / `-1.39%` NPS | 射线上 codebook 几乎每格都变，分支误预测负收益 |
| `starBlock4` 融合 `linearBatchCrelu`（H42） | `-1.77%` NPS | 寄存器压力上升引发溢出 |

---

## 五、基于 `master @ 7b6a49a` 的下一步演进方向

1. **Softmax / 有界 Policy-LMR 与前中盘搜索质量深化**：  
   现役 `Policy-LMR` 直接喂入无界原始负 logit 并叠加随深度增长的 `maxPly`，对边线/冷门 VCT 着法缩减过狠（已在 `pair #67` 消融中实锤）；改用 Softmax 有界概率映射（或对负分与战术威胁着独立封顶）并配合 Rapfi 式双级 `lmrExtension` 复搜延伸，重点收复 `50k` 等节点前中盘（`<50` 手）相对 Rapfi 的约 `20–40 Elo` 单节点质量差距。
2. **高密度残局低开销无 NNUE VCF/VCT 战术护栏**：  
   103 起真实 `blunder_to_mate` 样本中，18.4% 为高密度残局（平均 `ply=72`，NNUE 误判 85–100% 和棋）下 `<0.2 ms` 可解的跨区纯 VCF；在补齐健全性单测并严格控制 NPS 损耗（`<1%`）前提下，探索 Root 落子前对手 VCF 验毒盾牌或高和棋盲区门控求解。
3. **多线程 Lazy SMP 线程多样性与多核扩展天梯**：  
   PR #68 已扫除并发数据竞争与投票缺陷；后续引入 2T/4T+ 搜索多样性（深度/窗口/LMR 差异化）并用集群多版本锦标赛系统评估 `1T/2T/4T/8T` 扩展效率，同时探索多核下的异构算杀线程协作。
4. **超越传统 α-β 的原创范式与自主 NNUE 演进**：  
   依托 Momoku 近 `2×` 于 Rapfi 的 Mix9SVQ 吞吐优势，探索 PUCT/MCTS 与 α-β 混合搜索及自弈驱动的下一代 NNUE 网络结构。
