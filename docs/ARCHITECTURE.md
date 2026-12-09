# Momoku 引擎架构、设计取舍与优化历史

> **基线快照**：`master @ 3009d05`（已合入至 PR #55，15×15 Freestyle Gomoku，单线程验证版）  
> **参考定位**：本文档记录 Momoku 各个核心模块的代码位置、机制不变量、关键设计取舍、已验证的优化演进历史，以及已证伪方案档案（防止重复探索）。

---

## 一、全局架构与代码地图

```mermaid
flowchart LR
    UCI["UCI / 协议入口<br/>src/uci.cpp"] --> ENG["Engine 门面 & 选项<br/>src/engine.*"]
    ENG --> TP["ThreadPool & Worker<br/>src/threads.*"]
    TP --> ID["迭代加深 / Aspiration / 动态 TM<br/>src/search.cpp + src/time_management.*"]
    ID --> AB["Worker::search (PVS)<br/>src/search.cpp"]
    AB --> QS["Worker::qsearch (局部冲四)<br/>src/search.cpp"]
    AB <--> TT["TranspositionTable (64B 5-slot)<br/>src/tt.*"]
    QS <--> TT
    AB --> MP["MovePicker & History<br/>src/move.* + src/history.h"]
    QS --> MP
    AB <--> POS["Position (位棋盘/棋型/candCol)<br/>src/position.* + src/eval.*"]
    MP --> POS
    AB --> NNUE["Nnue (双视角懒同步 Mix9SVQ)<br/>src/nnue.* + src/nnue/*"]
    MP --> NNUE
    QS --> NNUE
```

| 模块 | 文件 | 核心职责 |
|---|---|---|
| 通用类型与棋盘常量 | `src/common.h` | `Square`、`Piece`、`FType`（7 档威胁）、`Value` / `VALUE_MATE`、`Depth`（半层刻度） |
| 棋盘状态与候选集 | `src/position.h`, `src/position.cpp` | 4 向 2-bit 行编码、`Unit`（8B）、`MoveRestore`（256B 日志悔棋）、`candCol[16]` / `occCol[16]`、Zobrist |
| 经典单线与组合棋型 | `src/eval.h`, `src/eval.cpp` | 16 种单线棋型 `LinePattern`、`LINE_TABLE`、3,876 维无序 `CombIndex`、经典 value/policy 权重表 |
| NNUE 求值器与内核 | `src/nnue.h`, `src/nnue.cpp`, `src/nnue/*` | 线程级双视角 `Evaluator`、Rapfi Mix9SVQ 增量 `Accumulator`、`starBlock4`、`evaluatePolicy`、流式 LZ4、SIMD 层 |
| 着法生成与排序 | `src/move.h`, `src/move.cpp`, `src/history.h` | 强制手生成（含 `collectT4H3Defence`）、候选枚举、NNUE Policy / History / ContHist / CounterMove 评分 |
| 搜索与剪枝核心 | `src/search.h`, `src/search.cpp` | `checkMate`、迭代加深、Aspiration、PVS、TT/Razoring/RFP/IIR/LMP/SE/Policy-LMR、`qsearch`、动态 TM 停机 |
| 可调参数元数据 | `src/search_params.h` | 40 项 POD `SearchParams` 快照与反射表（零热路径 `std::map` 访问） |
| 置换表 | `src/tt.h`, `src/tt.cpp` | 64B 缓存行对齐 5-slot `TTBucket`、12B 带 32-bit XOR 校验 `TTEntry`、大页分配 |
| 时间管理与开局规则 | `src/time_management.*`, `src/opening.h` | 步数相位 S 型时间分配、Swap1 平衡开局 `(7,1)` / 边缘扩框 / 换手判断 |
| 线程池、门面与协议 | `src/threads.*`, `src/engine.*`, `src/uci.cpp` | Lazy SMP 线程骨架、`Engine` 生命周期、UCI-like 命令行交互与内置 `bench` |
| 调优与审计工具链 | `scripts/momoku_tune.py`, `tests/*` | `verify`、`bench`、`bench-ab`、Pentanomial SPRT、SPSA、`verify-games` 独立重放审计、`pr-check` |

---

## 二、核心组件详解与设计取舍

### 2.1 棋盘状态、增量棋型与候选点几何

- **代码位置**：
  - 数据结构：`src/position.h:34-112`（`Range`、`Unit`、`MoveRestore`、`StateInfo`、`Position`）
  - 落子 / 悔棋：`src/position.cpp:275-415`（`make_move_impl<MaintainClassicalEval>`、`undo`）
  - 候选掩码表：`src/position.cpp:33-60`（`S2L3_COL_MASK[225][16]`）
  - 单线与组合表：`src/eval.h:39-125`、`src/eval.cpp`
- **关键机制**：
  1. **8 字节 `Unit` + 日志悔棋**（PR #10）：每个空点仅存 4 个方向字节 `LinePatternPair line[4]` + `typePair`（双 4-bit `FType` 缓存）+ `square`（共 `sizeof(Unit) == 8`）。落子仅沿 4 向半径 `HALF_LINE_LEN=4` 最多记录 32 个邻居到 `MoveRestore`（256B），`undo()` 直接按日志原地写回，无需重算棋型。
  2. **编译期分离经典分维护**（PR #25）：`make_move_impl<false>` 在 NNUE 模式下跳过 `st.valueP1` 经典全局分加减；仅当加载经典评估时走 `<true>`。
  3. **7 档威胁等级 `FType`**：`TNone / TH3 / T4 / TDH3 / T4H3 / TH4 / T5`，每个空点仅记入其最强档位到 `st.cntT[FType][Side]`。
  4. **列位棋盘候选集 `candCol[16]` / `occCol[16]`**（PR #52）：`StateInfo` 中以 32B 对齐的 `uint16_t candCol[16]` 维护 `(LINE3 ∪ KNIGHT)`（四向距离 1–3 + 八个马步偏移），在 `MovePicker::genMove()`（`src/move.cpp:324-338`）中与 `st.range`（`CAND_RANGE = 2` 的 `Box(±2)` 包围盒）按位与，得到精确候选集 **`(LINE3 ∪ KNIGHT) ∩ Box(±2)`**。
- **关键取舍**：
  - **为何用 `16×uint16_t candCol[16]` 而非 `_cand[1024]` 或 `4×uint64_t candBB[4]`？**  
    实测 9 轮 `bench-ab` 对决（H43）：`candCol[16]` 在单条 256-bit AVX2 寄存器内完成 `(prev | mask) & ~occ`，`undo()` 为零开销，`tzcnt` 直接得 `(x, y)` 无需查表，NFC 下 `+0.86%`、S2L3 下 **`+3.43%`**（9/9 全胜），优于 `candBB[4]` 与 `_cand[1024]`。
  - **为何剪裁到 `Box(±2)` 而不开放 `Box(±3)`？**  
    76 局面遥测显示 `OUTER_L3`（`Box(±3)` 外圈）与非马步 `dist=4` 的 beta 截断率均为 **`0 / 52,660 (0.00%)`**；放开 `Box(±3)` 会导致中盘分支膨胀、NPS 降 `-3.07%` 且 STC **`-19.63 Elo` (`H0_REJECTED`)**。而保留 `Box(±2)` 内的马步点在中盘零额外开销（22/32 中局与无马点比特一致），在稀疏开局能带来 **`+9.48 Elo`**（消除开局马步盲区）。
  - **为何不扩展 `FType` 到 14 档（对齐 Rapfi `Pattern4`）？**  
    虽可将 `FType` 扩至 14 档不增字节，但将 `trivialMove` 放宽到 `== TNone` 导致浅层节点暴涨 `+20.8%`（H45 `-9.99 Elo`）；用 14 档驱动 LMR 亦导致 d16 节点涨 `+9%`（H48 `-6.20 Elo`）。维持现有 7 档更紧凑高效。
  - **为何不在 `make_move_impl` 拆分单边 `oldLine[P1] != newLine[P1]`？**  
    实测拆分支后因分支误预测反而使 d18/d22 NPS 下降 `-0.65% ~ -0.70%`；EPYC 1 MiB L2 下无条件查表更快。

---

### 2.2 着法生成与排序（`MovePicker` + 历史启发）

- **代码位置**：
  - 选点器：`src/move.h`、`src/move.cpp:176-426`（`MovePicker`、`genMove`、`extraScore`、`nextMove`）
  - `T4H3` 精确防守：`src/move.cpp:60-130`（`collectT4H3Defence`）
  - 历史表定义：`src/history.h:31-72`（`StatsEntry<int16_t, 10000>`、`MainHistory`、`CounterMoveHistory`、`ContinuationHistory`）
  - 历史更新：`src/search.cpp:66-68`（`statBonus`）、`src/search.cpp:670-680`（TT 截断更新）、`src/search.cpp:967-1005`（beta 截断奖惩）
- **关键机制**：
  1. **强制手优先级阶梯**（`src/move.cpp:251-340`）：  
     空盘天元 → 己方 `T5` → 对手 `T5`（优先 O(1) 读取 `st.T5Square` 缓存）→ 己方 `TH4` → 对手 `TH4`（扫描包围盒内 `type(us) >= T4 || type(op) >= T4`）→ 对手 `T4H3`（`collectT4H3Defence` 精确防点 + 己方反冲四）→ 常规 `candCol[16]`。
  2. **惰性极值选择**：`nextMove()` 每次 `std::max_element` 挑当前最高分着法换到 `cur`。
  3. **全深度 NNUE Policy + 多层历史排序**（`src/move.cpp:377-426`）：
     - `shouldUseNnuePolicy()`：只要 `NNUEPolicyWeight > 0`（默认 `50`）且 `depth >= NNUEPolicyMinDepth`（默认 `1`），且非 `T5/己方TH4` 即调用 NNUE Policy；
     - NNUE 策略分从 `int(nnueLogit * NNUEPolicyWeight)` 起算，加上 `mainHistory / hDiv + cont1History / hDiv + cont2History / hDiv` 中可用的各项。每项整数除法都向零截断。威胁着的除数默认为 169，安静着为 316。满足反手条件时再加 `CounterMoveBonus`，最后将总分限制在 `[-30000, 30000]`。
  4. **1-ply + 2-ply 连续历史**（PR #50）：`cont1History[side][prev1][sq]` 与 `cont2History[side][prev2][sq]`（合计 ~405 KiB，驻留 L2），仅参与 `MovePicker` 排序，**不重复计入 LMR**。
- **关键取舍**：
  - **为何放弃对手 `TH4` 精确线防交集（H4）？**  
    两次全盒扫描 + bitset 造成 `-4.0%` NPS 损失，远大于 `-1.4%` 节点节省，STC 实测 **`-13.12 Elo` (`H0_REJECTED`)**；保留 `type>=T4` 单次扫描更优。
  - **为何坚持 `NNUEPolicyMinDepth = 1` 全深度调用 Policy？**  
    尝试抬到 `depth >= 3`（H22）虽提速 `+7.4%` NPS，但浅层受 LMP 限制仅搜前 3–4 着，失去 NNUE Policy 排序导致 STC **`-30.62 Elo` (`H0_REJECTED`)**。单个候选点 policy 推理仅需 ~5–15 ns，比多搜一个节点便宜 150–200 倍。
  - **为何保留 `std::max_element` 而不换部分排序 / 分阶段杀手着？**  
    高命中率下大多在第 1–4 步即 beta 截断，`max_element` 常数极小；在 NNUE Policy 前提前试杀手着（H23）会导致 `bench d16` 节点暴涨 `+42%`（Mix9SVQ 首着排序远准于兄弟分支杀手着）。
  - **为何只做 1+2-ply 而不加 4-ply `cont4History`（H49），且不把 `contHist` 计入 LMR（H31b）？**  
    加 4-ply 使表膨胀至 607 KiB，L2 压力掉 `-3.1%` NPS 且 STC **`-21.74 Elo`**；把历史加权进 LMR 会与 `PolicyLMR` 重复计数（H31b 仅 `+3.87` 未过门禁）。

---

### 2.3 评估体系（Rapfi Mix9SVQ NNUE + 经典评估）

- **代码位置**：
  - 线程级评估器与同步：`src/nnue.h`、`src/nnue.cpp:30-188`（`Evaluator::sync`、`Nnue::evaluate`、`Nnue::evaluatePolicy`）
  - 增量累加器：`src/nnue/nnue_accumulator.h`、`src/nnue/nnue_accumulator.cpp:228-541`（`Accumulator::move` / `undo`）
  - 价值与策略头：`src/nnue/network.h`、`src/nnue/network.cpp:59-347`（`starBlock4`、`evaluateValue`、`evaluatePolicy`）
  - SIMD 与权重流：`src/nnue/layers/{isa,vec,activation,linear}.h`、`src/nnue/weight_stream.*`、`src/nnue/weights.cpp`
- **关键机制**：
  1. **双视角懒同步**：`Evaluator` 维护 `accumulators[2]`（黑/白视角各一），仅在真正调用 `evaluate` / `evaluatePolicy` 时回退到与 `Position` 的公共前缀并增量 `move()`，跳过所有被剪枝/TT 截断的节点。
  2. **累加器与网络推理优化**（PR #12, #22, #31–#35, #37）：
     - 4 向射线按距离交错更新（打破 `deltaConv` 写后读依赖链）+ 持久 `deltaConv`（读取即清零）+ 按 5×5 `valueSum` 分块提交（寄存器常驻累加器）；
     - `starBlock4` 在 AVX512VNNI / AVX2VNNI 上 4 路批量推理（非 VNNI AVX2 为 2 路），预偏置有符号输入转化为单条 `vpdpbusd`；
     - `evaluatePolicy` 4 候选点批量 `linearBatch16<4>`；
     - 流式 LZ4 权重加载消除 ~13 MiB 峰值内存；`NNUEHugePages`（`auto/on/off`）减少 TLB miss。
  3. **当前 CPU 热点画像**（`master @ 3009d05`，AVX512VNNI `bench d24`，814k 节点）：
     - `Accumulator::move`：**33.4%**
     - `starBlock4<64, 64>` + `evaluateValue`：**21.8%**
     - `Position::make_move_impl<false>`：**9.4%**
     - `Nnue::evaluatePolicy`：**8.0%**
     - `MovePicker::nextMove` + `extraScore`：**7.7%**
     - `TranspositionTable::probe`：**3.4%**，`Worker::search`：**3.0%**
- **关键取舍**：
  - **静态评估校正（Correction History）已证伪**：v2（`-5.13`）、v3（`-20.02`）、H40 `<4KiB` L1 轻表（`+1.03 ± 14.81 H0_REJECTED`）均未通过——Mix9SVQ 静态分本身校准度极高，额外历史残差反而破坏 RFP 边界判断并引入缓存开销。
  - **`Accumulator::move` 跳过未变 codebook（H16/H39a）与 `starBlock4` 融合 CReLU（H42）均已证伪**：射线上 codebook 几乎每格都变，加分支反而 `-1.39%`；融合 CReLU 加剧寄存器溢出 `-1.77%`。

---

### 2.4 主搜索树（PVS、剪枝、延伸与缩减）

- **代码位置**：`src/search.cpp:28-178`（纯函数契约）、`src/search.cpp:323-485`（迭代加深与 Aspiration）、`src/search.cpp:561-1023`（`Worker::search`）
- **深度刻度约定**：**`2` 单位 = `1` full ply**（支持半层 `±1` 精确缩减/延伸；常规 `newDepth = depth - 2`，`opT` 减 `1`，`opT5` 减 `0`）。
- **节点执行流水线与不变量**：

| 步骤 | 位置 | 机制 | 关键不变量 / 设计取舍 |
|---|---|---|---|
| **入口与杀棋捷径** | `search.cpp:28-51, 600-632` | `check_time()`、`checkMate()`、平局、`threads.stop`、`MAX_PLY`、杀棋距离裁剪 | `checkMate` 在己方有 `TDH3`/`T4H3` 时必须确认对手无 `T4`/`T4H3`/`TH4` 反冲四（PR #15 修复） |
| **Step 4 TT 截断** | `search.cpp:174-177, 666-683` | `can_tt_cutoff`: `!PvNode && ttDepth >= depth && bound 匹配` | PR #42 解锁了非 PV 精确深度截断（不限制 `cutNode`，+19.3 Elo LTC） |
| **Step 5 静态评估** | `search.cpp:685-701` | `opT` 继承 `-(ss-1)->staticEval`（`opT5` 直跳 `moves_loop`）；`ttHit` 复用 `ttData.eval` 并用 `ttData.value` 精化 | 静态分优先从 TT 复用，减少 NNUE 前向次数 |
| **Step 6 Razoring** | `search.cpp:703-716` | `!opT && !st.cntT[T4H3][op] && !PvNode && depth < 14 && eval + margin < alpha` → 调 `qsearch`，仅 `value <= alpha \|\| stop` 返回 | PR #55 修复了默认 `NNUEPruning=0` 下绕过威胁保护及 `qsearch` fail-high 仍直接返回的漏洞，并补齐 `T4H3` 防守保护 |
| **Step 7 RFP** | `search.cpp:136-146, 718-730` | `!PvNode && !opT && !ttPv && depth < 12 && eval - futMargin >= beta` → 返回 `(eval + beta)/2` | PR #40 允许 `ttMove` 存在时 RFP（`+40` 缓冲），`improving` 时收紧至 `3/4`（+25.3 Elo LTC）。放弃 Rapfi 无上限线性 RFP（H14 `-8.91`） |
| **Step 9 IIR** | `search.cpp:734-740` | 无 `ttMove` 且 `(PvNode \|\| (cutNode && depth >= 7))` → `depth -= 1` | 放弃 PV 深度滞后 IIR（H2 `+5.38 Elo` 未达门禁） |
| **Step 12 浅层循环剪枝** | `search.cpp:781-798` | ① LMP：`moveCount > (1.2*d + 2) / (2 - improving)` 立即 **`break`**（PR #7）；② `dispersed` 受攻远距剪枝（`d<=4, dist>2`）；③ `trivialMove` 浅层跳过（`d<=4`，**`continue`** 不跳战术着） | 放弃非线性 Rapfi LMP（H32 `-47.06`）和 Forward Futility Pruning（H41 `+0.64`，与 Razoring 重叠） |
| **Step 14 Singular Extensions** | `search.cpp:121-134, 802-828` | `d >= 10`、`ttMove` 下界且 `ttDepth >= d - 6`：`singularBeta = ttVal - 1.5*d`，排除搜索后支持单延 `+2`、双延 `+4`（`!PvNode && val < sBeta - 50`）、Multi-Cut、负延 `-2` | PR #30 贡献 **+40.7 Elo LTC**；进一步收紧参数（H18 `+2.42`、FIX_C2 `-6.35`）均未过门禁 |
| **Step 15/16 Policy-LMR & `cutNode`** | `search.cpp:84-119, 843-872` | 二维 `0.45*logD*logM` + `PolicyLmrBias(458)/Scale(243)/Max(498)` + `ttPv(-2)` / `cutNode(+2)` / `!improving(+1)` / `givesThreat(-2)`；`childCutNode = (lmrDepth < newDepth \|\| PvNode) ? true : !cutNode`；重搜深度按 `value - bestValue` 动态 ±2 半层 | PR #29（二维 Policy-LMR）、PR #41（涨跌重搜）、PR #54（修复 `Cut=94.7%` 病灶并重锚 `PolicyLmrBias`，LTC `+14.09 Elo`） |
| **Null Move / ProbCut / FHR** | — | **有意不启用** | 五子棋弃手（pass）对对手极度有利，NMP 触发率为 0；ProbCut v2（`-8.43`）与 Fail-High Reduction（H5 `-9.46` / H21 `-12.94`）均因误剪战术线证伪 |

---

### 2.5 静态 / 局部冲四搜索（`qsearch`）

- **代码位置**：`src/search.cpp:1025-1185`（`Worker::qsearch`）、`src/move.cpp:342-375`（`MovePicker::genVCFMove`）
- **关键机制**：
  - 主线程进入 `qsearch` 时调用 `check_time()`。该函数按计数器定期读钟（间隔 512 次调用），完成至少一层迭代后才按时限置位 `threads.stop`。所有 worker 在 `qsearch` 入口看到停止标志就返回 `VALUE_ZERO`，省去已超时后的强制应手递归（PR #53）。
  - `opT5` 强制防跳过 `staticEval`（PR #11），无 stand-pat；其余局面先查 TT 复用 `eval` 做 stand-pat；
  - `genVCFMove` 仅在对手上一手附近 `EXPAND_L4` 生成局部 `>= T4` 冲四着，非冲四安静着受 `qsearchQuietLimit = 4` 限制。
- **关键取舍**：
  - **定位为“局部激战稳定器”，不做无界全盘 VCF / Rapfi 式 QVCF**：  
    全盘 VCF（H34 节点暴涨 7×、`-72.57 Elo`；Track 1 全局 `T4H3` 仅 `+2.46 Elo`）与 Rapfi 式 `selfLast + EXPAND_S2L4` QVCF（H46 `-52.85`、H46b `-55.86`）均在 Momoku 架构下严重退化。

---

### 2.6 置换表（`TranspositionTable`）

- **代码位置**：`src/tt.h`、`src/tt.cpp:27-237`
- **关键机制**：
  - 64B 缓存行对齐 `TTBucket`，内含 5 个 12B `TTEntry`（4B padding）；
  - 12B 结构：`uint32_t key32`（`uint32_t(key) ^ words[0] ^ words[1]` 完整载荷 XOR 校验）+ 8B `TTEntryPayload`（`value`/`eval`/`flagsMove`/`depth`/`generation`）；
  - 替换评分 `replacement_score = depth - age`，保留更深条目（同 key 非 exact 写入若 `depth + 2 < prev.depth` 则保留旧值）。
- **关键取舍**：
  - **不启用子局面 TT 预取**：实测 `-1.46%` NPS（`bench/experiments.md`）；
  - **不加大 TT 年龄惩罚**：`depth + 2*pv - 8*age`（H29）在五子棋高置换图下 STC **`-10.22 Elo`**，保持柔和老化 `depth - age` 更佳。

---

### 2.7 动态时间管理与 Swap1 开局

- **代码位置**：
  - 预算分配：`src/time_management.h`, `src/time_management.cpp:35-58`
  - 动态停机：`src/search.cpp:148-172`（跨手连续性校验 `resolve_previous_search_context`）、`src/search.cpp:486-534`（软停机公式）
  - 开局规则：`src/opening.h:33-83`、`src/position.cpp:417-449`（`apply_candidate_expansion`）
- **关键机制**：
  1. **阶段相位曲线**（PR #47，留出集 LTC **`+40.77 Elo`**）：  
     $$\text{phaseScale}(\text{ply}) = 0.75 + \frac{0.80}{1 + \exp((\text{ply} - 52)/14)}$$
     前期和中盘（0–50 步）分配更多时间，后期逐步降低目标用时。单手预算的硬上限为 `max(1 ms, 剩余时间 × 80% − MoveOverhead)`，默认 `MoveOverhead = 10 ms`。
  2. **迭代动态缩放**：`dynamicFactor = 1.20 * fallingEval * instability * reduction * effortScale`，结合跨手分数跌幅、最佳着变更频率、连续稳定深度和主着节点占比（`>88%` 提早收手）。
  3. **Swap1 开局**（PR #28）：第 1 手固定平衡点 `(7,1)`；边缘开局自动扩展候选框并将规范扩展区哈希混入根 Zobrist 键隔离 TT；第 2 手在完成至少 1 层搜索且 `score < 0` 时选择交换。
- **关键取舍**：
  - 进一步激进加速前中期曲线或同手跌幅（H26 `-5.37`、`TM_V2a -3.05`）均在 STC 证伪，现有相位曲线与动态系数已较均衡。

---

### 2.8 多线程骨架现状与已知问题（尚未开启验证）

- **代码位置**：`src/threads.h`、`src/threads.cpp`、`src/search.cpp:298-318`（`pick_next_depth`）、`src/tt.cpp`
- **现状**：已具备 Stockfish 风格 Lazy SMP 骨架（线程池、深度跳层、`get_best_thread` 投票），但当前门控均限定 `Threads=1`。若后续专项启用多线程，必须先修复以下 **4 处已审计缺陷**：
  1. **TT 并发竞态**（`src/tt.cpp:85-94, 142, 218-220`）：非原子结构拷贝与两次原地写（`refresh_generation`/`refresh_move`），TSan 下存在 UB 与撕裂读风险；
  2. **`get_best_thread` 必败逻辑反转**（`src/threads.cpp:272-275`）：`bestThreadInProvenLoss` 分支用 `newThreadScore < bestThreadScore` 选了更短被杀，且 `else if` 阻断了向非必败线程切换；
  3. **缺少线程多样性**：`pick_next_depth` 在 `threads.size() < 3` 时退化为 `lastDepth + 1`（双线程完全重复搜索），4+ 线程亦缺少根着法/窗口/LMR 扰动；
  4. **`completedDepth` 非原子跨线程读写**（`src/search.cpp:307`）：TSan 报数据竞争。

---

### 2.9 当前核心搜索参数快照（`src/search_params.h`）

| 类别 | 参数与当前默认值（`3009d05`） |
|---|---|
| **NNUE 控制** | `NNUEValueScale=100`, `NNUEPruning=0`, `NNUERazorScale=100`, `NNUEFutilityScale=100`, `NNUEMoveCountScale=100` |
| **剪枝** | `RazorMaxDepth=14`, `RazorBase=37`, `RazorQuad=12`, `FutilityMaxDepth=12`, `FutilityBase=5`, `FutilityQuad=9`, `IIRCutDepth=7`, `IIRReduction=1`, `LMPDepthCoeff=12`, `LMPBase=2`, `TrivialPruneDepth=4`, `DispersedPruneDepth=4`, `DispersedDistance=2`, `QSearchQuietLimit=4` |
| **Aspiration** | `AspirationMinDepth=5`, `AspirationDeltaBase=8`, `AspirationDeltaDiv=41003` |
| **排序与 Policy-LMR** | `PolicySelfWeight=88`, `PolicyOppWeight=101`, `HistoryThreatDiv=169`, `HistoryQuietDiv=316`, `CounterMoveBonus=36`, `HistoryBonusQuad=26`, `HistoryBonusLin=83`, `HistoryBonusBias=123`, `NNUEPolicyWeight=50`, `NNUEPolicyMinDepth=1`, `PolicyLmrBias=458`, `PolicyLmrScale=243`, `PolicyLmrMax=498` |
| **时间管理** | `MoveOverhead=10`, `TimeMovesToGo=20`, `TimeOptimumPct=100`, `TimeMaximumPct=400`, `TimeIterStopPct=60` |

---

## 三、已合入主线的优化演进历史（PR #4 → #55）

> 注：所有功能/调优/重构 PR 均经 `verify --asan` + Pentanomial SPRT + `verify-games` 独立审计合入；LTC 数据均来自严格留出集 `ltc_validate_256.json`。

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
| PR #46 (`757d418`→`b68d815`) | `[infra]` | 第 100 手起，最近连续 8 手的精确评分都在 ±20 cp 内即可判和。硬上限为第 140 手，五连优先 | 对局耗时省 26–30%，LTC 误判 0.29% |

### 第三阶段：单线程搜索与调参（PR #47 – #55）

每行的 Elo 和误差区间均对应当次 PR 与其基线的对局。
| PR / Commit | 类型 | 核心内容 | STC `[0,+20]` | 留出集 LTC |
|---|---|---|---|---|
| **PR #47** (`20c20c9`→`025b01e`) | `[feature]` | 步数相位曲线 `phaseScale(ply)` + 动态时间管理 | `+53.88 ± 32.02` (91p) | **`+40.77 ± 24.43 Elo`** (107p, `[0,+15]`) |
| **PR #48** (`a94dc26`) | `[tune]` | Round-1 27 参联合 SPSA（仅 `stc_tune_256.json`） | `H1_ACCEPTED` (682p) | **`+13.79 ± 10.74 Elo`** (378p, `[0,+15]`) |
| **PR #49** (`064b987`) | `[tune]` | Round-2 28 参正交 SPSA（Aspiration/剪枝/LMR/排序） | `+16.17 ± 12.61` (516p) | **`+22.93 ± 17.35 Elo`** (129p, `[0,+15]`) |
| **PR #50** (`2eb76fd`) | `[feature]` | 1-ply + 2-ply 连续历史表 `cont1History` / `cont2History`（d12 节点 `-15.7%`） | `+27.99 ± 21.32` (199p) | **`+15.14 ± 12.21 Elo`** (356p, `[0,+15]`) |
| **PR #51** (`73b291c`) | `[tune]` | Continuation History 后 16 参精准 SPSA 重标定 | `+18.97 ± 15.26` (275p) | **`+14.61 ± 11.56 Elo`** (345p, `[0,+15]`) |
| **PR #52** (`f3fc536`) | `[refactor]` | `candCol[16]` 替代 `_cand` 数组，生成 `(LINE3 ∪ KNIGHT) ∩ Box(±2)` | 开局马点 `+9.48 Elo` | **`+0.54 ± 12.03 Elo`** (324p, `simplify [-15,+2]`) |
| **PR #53** (`5511efb`→`b00df5a`) | `[bugfix]` | `qsearch()` 入口 `check_time()` + 全 worker `threads.stop` 立即退出 | 纯 NFC（d12 比特一致） | `linux-debug` + ASan + 回归测试 (`qnodes==1`) |
| **PR #54** (`e987792`) | `[refactor]` | 修复非缩减 `NonPV` 子节点 `cutNode` 交替（`Cut 94.7%` 病灶）+ `PolicyLmrBias 408→458` | `+2.69 ± 13.79` (452p) | **`+14.09 ± 20.92 Elo`** (111p, `simplify [-15,+2]`, `LOS 90.7%`) |
| **PR #55** (`ad35441`→`3009d05`) | `[refactor]` | Razoring 补齐 `!opT && !st.cntT[T4H3][op]` 与 `qsearch` fail-high 保护 + 回归测试 | `+3.9` (初版) | **`-3.83 ± 7.66 Elo`** (861p / 1,722g, `simplify [-15,+2]`, `LLR=+2.947`) |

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
| **Rapfi 无上限线性 RFP** | H14 | `-8.91 ± 21.82` (`H0`, 156p) | `depth=2` 零边界站立截断在隐蔽威胁下误剪 |
| **Forward Futility Pruning** | v2#3 / H41 | v2 `-14.77` (200p)、H41 `+0.64 ± 15.14` (271p) | 已被 Step 6 Razoring 覆盖，循环内硬跳过易漏双三/做棋 |
| **Rapfi 非线性 LMP** (`3+(d/2)^1.3`) | H32 | `-47.06 ± 36.63` (`H0`, 78p) | 比现行线性 LMP 过紧约 2 倍，大量裁掉防守/转换手 |
| **全盘 VCF / Rapfi 式 QVCF** | Track1 / H34 / H46 / H46b | Track1 `+2.46` (566p)、H34 `-72.57`、H46 `-52.85`、H46b `-55.86` | 组合爆炸或 `selfLast + EXPAND_S2L4` 混入远端冲四、漏掉局部反冲四 |
| **加法 2D LMR / 14 档 FType LMR** | H15 / H33 / H48 | H15 `-1.05`、H33 `-17.04`、H48 `-6.20` | 破坏现行 `PolicyLMR` 平衡，且 `TDF2`/连续进攻减缩使 d16 节点涨 `+9%` |
| **紧致 SE / 放宽 Aspiration** | H18 / `FIX_C2` / H27 / `FIX_B2` | H18 `+2.42` (502p)、`FIX_C2 -6.35`、H27 `-26.78`、`FIX_B2 -9.90` | 现有 SE 门槛与紧凑 Aspiration（`base=8`）已贴合 Mix9SVQ 分数方差 |
| **4-Ply 连续历史 / 历史进 LMR** | H49 / H31b | H49 `-21.74` (`-3.1%` NPS)、H31b `+3.87` (449p) | 607 KiB 挤爆 L2；历史再进 LMR 与 `PolicyLMR` 重复计数 |
| **杀手着提前至 Policy 前** | H23 | `bench d16` 节点 `+42%` | NNUE Policy 首着排序质量远高于兄弟分支杀手着 |
| **TT 激进老化** (`-8*age`) | H29 | `-10.22 ± 22.36` (`H0`, 153p) | 五子棋置换图高复用，激进老化损失大量深层 TT 命中 |
| **未裁切 `Box(±3)` / 去马点候选** | H1a / H1b / `C_S2L3_FULL` / `C_L3_B2` | `Box(±3) -19.63`、`C_L3_B2 -7.46`、`H1a -3.86` | `Box(±3)` 零截断徒增节点；去马点丢失稀疏开局 `+9.5 Elo` 收益 |
| **精确 `TH4` 线防交集** | H4 | `-13.12 ± 24.41` (`-4.0%` NPS) | 计算开销高于 `-1.4%` 节点收益 |
| **浅层关闭 NNUE Policy** (`MinDepth=3`) | H22 | `-30.62 ± 32.35` (`H0`, 91p) | 浅层受 LMP 限制仅搜 3–4 着，极度依赖 Policy 排序 |
| **超短时控过拟合 SPSA / 激进 TM** | H38 / H26 / `TM_V2a` | H38 STC `+26.4` → **LTC `-12.32 H0`**；H26 `-5.37`；`TM_V2a -3.05` | 100ms 过度多轮 SPSA 会过拟合浅搜，留出集 LTC 成功拦截 |

> **注（留待新基线再评估的微正信号）**：`2-Slot Killer Moves`（仅作排序加分，H6 `+6.51 ± 9.47 Elo, LOS 91.1%`, 1,014p）与 `PV TT-Depth IIR`（H2 `+5.38 ± 10.77 Elo, LOS 83.6%`, 840p）在旧 `Cut=94.7%` 基线上曾有稳定小正信号，但单测未达 `[0,+20]`。

### 4.2 非功能性性能优化（`[perf]` NFC）
| 方向 | 实测结果 | 否决根因 |
|---|---|---|
| 子节点 TT 预取（`bench/experiments.md`） | `-1.46%` NPS | 额外指令与缓存带宽竞争高于命中收益 |
| `search`/`qsearch`/`MovePicker` 模板特化（`bench/experiments.md`） | `-0.66%` / `-0.77%` NPS | 代码膨胀增加指令缓存压力 |
| `_candRow[15]` 增量行位棋盘（H13） | `-2.69%` NPS | `make_move`/`undo` 内层 32 邻居分支开销大于枚举节省（后被 `candCol[16]` 取代） |
| `make_move_impl` 绕过 `COMB_TABLE` / 拆单边分支（H30 / P2） | `-0.17%` / `-0.70%` NPS | EPYC L2 下无条件查表快于高误预测分支 |
| `ExtMove` 去默认构造 + `qsearch` 零 T4 早退（H35） | `-0.82%` NPS | GCC 15 LTO 已消除冗余写 |
| `Accumulator::move` 跳过未变 codebook（H16/H39a） | `-0.04%` / `-1.39%` NPS | 射线上 codebook 几乎每格都变，分支误预测负收益 |
| `starBlock4` 融合 `linearBatchCrelu`（H42） | `-1.77%` NPS | 寄存器压力上升引发溢出 |

---

## 五、基于 `master @ 3009d05` 的下一步演进建议

1. **新基线精准 SPSA 重标定**（仅在 `stc_tune_256.json`，较长单步时控如 120–150ms 防过拟合）：  
   PR #48/#49/#51 的全部参数都拟合于修复前的 `Cut=94.7%` 畸形树；现在 `cutNode` 交替、`T4H3` 安全 Razoring 与 `candCol[16]` 已全部落地，重标定 LMR / 剪枝 / 排序参数（尤其 `cutNode` LMR 差值、PolicyLMR 与 LMP/RFP）是最直接的棋力红利。
2. **`Accumulator::move` 专项 `[perf]`（占总耗时 33.4%）**：  
   针对提交循环中 105 个离散 `mapConv[oldMapConvIdx]` L3 读做预取/批处理，并检查 `MovePicker::extraScore` 内层 3× 运行时整型除法 `/ hDiv`。
3. **多线程 Lazy SMP 专项**：  
   修复 2.8 节列出的 4 处并发/投票硬伤，补齐 TSan 测试与 2T/4T 线程多样性，并在 `scripts/momoku_tune.py` 中增加多核扩展性验证（既可直接服务多核对局，也能加速自弈数据生成）。
4. **自弈与自主 NNUE 演进**：  
   单线程与多核基础设施就绪后，用现役引擎自弈生成训练数据，迭代自研 NNUE 结构与权重，突破上游 `Mix9SVQ` 天花板。
