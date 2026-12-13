# Momoku 引擎调优与优化指南

本指南面向人类贡献者与 Coding Agent，梳理 Momoku（15×15 无禁手五子棋 C++20 + Rapfi Mix9SVQ NNUE 引擎）的 **六大优化方向**、**代码切入点**、**实证验证流程** 以及 **避坑索引**。

> **核心原则（对齐 Stockfish / Fishtest）**：每次只验证**一个可归因的假设**，先固定干净 `master` 基线再改代码，一切结论以 **真实棋钟 Pentanomial SPRT（STC 10+0.1 → 留出 LTC 60+0.6）** 和 **`verify-games` 独立审计** 为准，绝不凭直觉或单次浅搜拍板。  
> **动工前必读**：[架构、设计取舍与优化历史](ARCHITECTURE.md)（含全部组件源码定位、已合入 PR 演进与**完整已证伪方案清单**，避免重复踩坑）。

---

## 一、六大优化方向与代码地图

### 1. 搜索与推理性能（NPS 优化 · `[perf]`）

**目标**：在不改变搜索树结果（`bench` 节点数与签名逐比特一致，即 **NFC / No Functional Change**）的前提下提升每秒搜索节点数（NPS），让同等时间下搜得更深。

- **核心热路径文件**（`master @ 86003fe`，Zen 5 AVX512VNNI 4s 实战中局 `perf` 实测占比）：
  - [src/nnue/nnue_accumulator.cpp](../src/nnue/nnue_accumulator.cpp)（**37.1%**）：Mix9SVQ 增量累加器 `Accumulator::move`（四射线交错更新、25-bit 分组提交掩码、持久 `deltaConv`）。
  - [src/nnue/network.cpp](../src/nnue/network.cpp) / [src/nnue/backends/](../src/nnue/backends/)（**28.5%**）：`starBlock4` / `evalValueHead`（`19.9%`）与 `evalPolicyHead`（`8.6%`）按 ISA 独立的零 SIMDe 原生 SIMD 算子内核。
  - [src/position.cpp](../src/position.cpp)（**9.5%**）：`make_move_impl<false>` 四方向单线棋型更新、`PackedUnit` 日志悔棋与 `candCol[16]` 维护。
  - [src/move.cpp](../src/move.cpp)（**8.8%**）：SoA `MovePicker::nextMove()`、`extraScore()` 与向量化 `popBestMove()`。
  - [src/tt.cpp](../src/tt.cpp)（**4.6%**）：64B 5-slot 无锁原子置换表探测与写入（已验证子表预取无效，详见 [bench/experiments.md](../bench/experiments.md) 与 [ARCHITECTURE.md](ARCHITECTURE.md)）。
- **验证标准**：
  ```bash
  # 绑核交替成对测速（要求 non_functional_identical == true 且中位 NPS 增益 >= +1.5%）
  python3 scripts/momoku_tune.py bench-ab \
    --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
    --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
    --nnue "$MOMOKU_NNUE_WEIGHT" \
    --rounds 9 --depth 18 --cpu 0 --output /tmp/bench_ab.json
  ```

---

### 2. 剪枝、缩减与延伸策略（`[tune]` / `[feature]`）

**代码位置**：[src/search.cpp](../src/search.cpp)（`compute_lmr_reduction`、`compute_singular_decision`、`compute_rfp_margin` 与 Step 4–16）及 [src/search_params.h](../src/search_params.h)。

当前引擎已实现并参数化的核心机制（均可通过 `tuneparams` 导出、`setoption` 调节）：

| 机制 | 代码位置 | 现有可调参数 | 现状与调优要点 |
|---|---|---|---|
| **TT 截断** | `search.cpp` Step 4 | — | `can_tt_cutoff` 允许非 PV 精确深度截断（不限 `cutNode`） |
| **Razoring** | `search.cpp` Step 6 | `RazorMaxDepth`, `RazorBase`, `RazorQuad` | 已保护 `!opT && !st.cntT[T4H3][op]` 与 `qsearch` fail-high 回落主搜索 |
| **RFP（反向无效剪枝）** | `search.cpp` Step 7 | `FutilityMaxDepth`, `FutilityBase`, `FutilitySlope`, `FutilityTtSlope` | 深层线性边界 `FutilityBase + slope * max(0, depth - 2 - improving)`（`ttMove` 用 `FutilityTtSlope`），保护 `!opT && !st.cntT[T4H3][op] && !ss->ttPv && !contB4` 并 fail-soft 返回 `(eval + beta) / 2` |
| **IIR（内部迭代缩减）** | `search.cpp` Step 9 | `IIRCutDepth`, `IIRReduction` | 无 `ttMove` 时对 PV / 深层 Cut 节点减深 |
| **LMP / 分散 / 平庸剪枝** | `search.cpp` Step 12 | `LMPDepthCoeff`, `LMPBase`, `TrivialPruneDepth`, `Dispersed*` | 循环前 LMP 守卫超限提前 `break` 跳过选点与 Policy；`trivialMove` 浅层 `continue` 不跳过战术着 |
| **Singular Extensions** | `search.cpp` Step 14 | — | 支持单延 `+2`、双延 `+4`、Multi-Cut 与负延 `-2` |
| **二维多因子 Policy-LMR** | `search.cpp` Step 15–16 | `PolicyLmrBias`, `PolicyLmrScale`, `PolicyLmrMax` | `0.45*logD*logM` + Policy 偏移 + `ttPv`/`cutNode`/`improving`/`givesThreat` + 涨跌自适应重搜 + 正确 `childCutNode` 交替 |
| **Aspiration 窗口** | `search.cpp` 根节点循环 | `AspirationMinDepth`, `AspirationDeltaBase`, `AspirationDeltaDiv` | 基于 `meanSquaredScore` 动态伸缩 |

> **避坑提醒**：NMP（五子棋弃手过亏，触发率为 0）、ProbCut、Fail-High Reduction、Forward Futility Pruning、Rapfi 无上限线性 RFP、Rapfi 非线性 LMP 与 Static Eval Correction History 均已实测否决，详见 [ARCHITECTURE.md 第四节](ARCHITECTURE.md)。

**自动化参数调优（SPSA，严禁使用留出集）**：
```bash
python3 scripts/momoku_tune.py spsa \
  --engine /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --category pruning \
  --iterations 60 --pairs-per-iter 16 \
  --output /tmp/spsa_pruning
```
> 严禁在 SPSA 或反复试参阶段使用 `bench/openings/ltc_validate_256.json`！所有调参只能在 `stc_tune_256.json` 上进行，避免过短单步时控（如过短 movetime 易在留出 LTC 过拟合），胜出参数写回 `src/search_params.h` 后再进完整 STC → 留出 LTC 终验。

---

### 3. 选点生成与着法排序（Move Ordering）

**代码位置**：[src/move.cpp](../src/move.cpp)（`MovePicker::genMove()`、`extraScore()`、`collectT4H3Defence()`）、[src/position.cpp](../src/position.cpp)（`candCol[16]`）、[src/history.h](../src/history.h)。

- **现有候选与排序体系**：
  1. **强制手阶梯**：`T5[us]` → `T5[op]`（`T5Square` 缓存）→ `TH4[us]` → `TH4[op]`（`>=T4` 单次扫描）→ `T4H3[op]`（精确防点 + `b4Pos` 反防牵制 + 反冲四，PR #75）→ `candCol[16]` 未裁切 `SQUARE2_LINE3`（`CAND_RANGE = 3`，`8855f59`）；
  2. **TT 着法（`ttMove`）**：最优先探测；
  3. **全深度 NNUE Policy Head**：`NNUEPolicyWeight=52`、`NNUEPolicyMinDepth=1`（同时驱动 Policy-LMR）；
  4. **多层历史与反手启发**：`MainHistory`（`HIST_THREAT` / `HIST_QUIET`）+ 1-ply / 2-ply `ContinuationHistory`（`cont1History` / `cont2History`，405 KiB L2 常驻）+ `CounterMoveHistory`（PR #64 已对全部 `!opT5` 局面开放安静防守历史与反手）；经典模式回退至 3876 维 `PolicyFile` 表（`PolicySelfWeight` / `PolicyOppWeight`）。
- **已验证边界**：
  - `NNUEPolicyMinDepth` 提高到 `3` 虽涨 `+7.4%` NPS 但损失 `-30.6 Elo`（浅层受 LMP 限制极度依赖 Policy 首着精度）；
  - 4-ply `cont4History` 挤占 L2（`-3.1%` NPS、`-21.7 Elo`）；把杀手着提前到 NNUE Policy 之前会使节点暴涨 `+42%`；`2-Slot Killer Moves` 在 PR #59 重标定后的基线上亦已复测证伪（`-1.87 Elo`）。

---

### 4. NNUE 交互与权重演进

- **现有 NNUE 控制参数**（[src/search_params.h](../src/search_params.h)）：
  - `NNUEValueScale`（默认 `100`）、`NNUEPruning`（`0` 默认 / `1` 保守放宽 / `2` 关闭前向剪枝）、`NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`、`NNUEPolicyWeight`、`NNUEPolicyMinDepth`；
  - 详见 [NNUE 使用与性能优化指南](NNUE.md)。
- **后续方向**：
  - 在保持现有搜索框架下，通过自弈管线生成训练数据并迭代自研 NNUE 网络结构与权重。

---

### 5. 开局库、时间管理与多线程扩展

- **冻结平衡开局库**（[scripts/openings/build_books.py](../scripts/openings/build_books.py)）：
  - `bench/openings/stc_tune_256.json`（**2,048 个开局**，仅用于 STC 与 SPSA 调参）；
  - `bench/openings/ltc_validate_256.json`（**1,024 个留出开局**，严格仅用于最终 LTC / `simplify` 验收）；
  - 均经 D4 对称去重且互斥，由 Rapfi Mix9SVQ 100 万 + 400 万节点双档验证（评分 `±60` 以内、漂移 `≤45`）。
- **动态时间管理**（[src/time_management.cpp](../src/time_management.cpp)、[src/search.cpp](../src/search.cpp)）：
  - 已实现步数相位 S 型曲线 `phaseScale(ply)` 与 `fallingEval / instability / timeReduction / effortScale` 动态软停机（PR #47，留出集 LTC `+40.77 Elo`），并在纯棋钟模式下支持 `singleForcedMove`（PR #83）与 Rapfi 式 `singularRoot` 提前停机（PR #87）；可调参数为 `MoveOverhead` / `TimeMovesToGo` / `TimeOptimumPct` / `TimeMaximumPct` / `TimeIterStopPct`。
- **多线程 Lazy SMP 专项**：
  - PR #68 已修复无锁原子 TT、死锁、原子 `completedDepth` 与 3+ 线程 `get_best_thread` 必败投票缺陷（详见 [ARCHITECTURE.md 2.8 节](ARCHITECTURE.md)）。常规 PR 门控仍默认 `Threads=1`，后续可借助 [docs/CLUSTER.md](CLUSTER.md) 专项推进多核搜索多样性与 `2T/4T/8T` 扩展性验证。

---

### 6. 静态搜索（`qsearch`）边界

**代码位置**：[src/search.cpp](../src/search.cpp)（`Worker::qsearch`）与 [src/move.cpp](../src/move.cpp)（`MovePicker::genVCFMove`）。

- 现状：`opT5` 强制防已跳过 `staticEval`（PR #11）并对 `opT5 == 1` 单一必应走绕过 `MovePicker` 的直接快路径（PR #80），入口已轮询 `check_time()` 并在 `threads.stop` 时由所有 worker 立即中止（PR #53），`genVCFMove` 仅在对手上一手附近 `EXPAND_L4` 生成局部 `>= T4` 冲四着并配合 `QSearchQuietLimit = 5` 收尾。
- 经验教训：无界全盘 VCF（`-72.6 Elo`）、Rapfi 式 `selfLast + EXPAND_S2L4` QVCF（`-52.9 / -55.9 Elo`）以及高触发率盲目中层 VCF（`-42.6 Elo`, NPS `-30.2%`）均出现严重退化；若未来需要长程算杀，应设计严格低频门控或 Root 验毒盾牌式的独立无 NNUE 求解器而非扩大 `qsearch`。

---

## 二、标准调优工作流（从想法到合入 PR）

```text
查 ARCHITECTURE.md 避坑 → 提出单一假设 → [可选 SPSA 寻优 (仅 STC 库)]
    → 写入代码默认值 → verify --asan --strict-format
    → Stage 1 STC (10+0.1, [0,+8]) → Stage 2 留出 LTC (60+0.6, [0,+8])
    → verify-games 审计 + report.html 复盘 → pr-check 生成 PR 描述
    → 开 PR（CI 全绿 + 维护者私有盲测复核）
```

### 实操命令速查

```bash
export MOMOKU_NNUE_WEIGHT=/path/to/mix9svqfreestyle_bsmix.bin.lz4

# 0. 在隔离 worktree 编译干净的 master 基线（切勿复用旧二进制）
git fetch origin && git worktree add /tmp/momoku-base origin/master
(cd /tmp/momoku-base && cmake --preset linux-nnue-avx2 && cmake --build --preset linux-nnue-avx2-build -j)

# 1. 写入代码后全量正确性、格式与 Sanitizer 校验
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --strict-format --output /tmp/exp/verify.json

# 2. Stage 1：正式 STC 棋钟 SPRT（10+0.1，自动按 NPS 缩放，跑到触界）
python3 scripts/momoku_tune.py match --preset stc \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --workers 32 --output /tmp/exp/stc

# 3. Stage 2：留出 LTC 棋钟 SPRT（60+0.6，严格留出集，跑到触界）
python3 scripts/momoku_tune.py match --preset ltc \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --workers 32 --output /tmp/exp/ltc

# 4. 独立审计与交互式报告（浏览器打开 report.html 查看 LLR/Elo 曲线与 WW/LL 回放）
python3 scripts/momoku_tune.py verify-games --dir /tmp/exp/ltc

# 5. 红线审计并生成标准 PR 描述
python3 scripts/momoku_tune.py pr-check --base-ref origin/master \
  --verify-report /tmp/exp/verify.json \
  --stc-report /tmp/exp/stc/report.json \
  --ltc-report /tmp/exp/ltc/report.json \
  --output /tmp/exp/pr_body.md
```

完整历史案例与逐代 Elo 账本（PR #4 → #92）请参见 [ARCHITECTURE.md 第三节](ARCHITECTURE.md)。
