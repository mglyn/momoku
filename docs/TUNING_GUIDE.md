# Momoku 引擎调优与优化指南

本指南面向人类贡献者与 Coding Agent，系统梳理 Momoku（15×15 无禁手五子棋 C++20 + Rapfi Mix9SVQ NNUE 引擎）的 **六大核心优化方向**、**代码切入点**、**实证验证流程** 以及 **避坑经验**。

> **核心原则（对齐 Stockfish / Fishtest）**：每次只验证**一个可归因的假设**，先固定 `master` 基线再改代码，一切结论以 **真实棋钟 Pentanomial SPRT（STC 10+0.1 → 留出 LTC 60+0.6）** 和 **`verify-games` 独立审计** 为准，绝不凭直觉或单次浅搜拍板。

---

## 一、六大优化方向与代码地图

### 1. 搜索性能（NPS 优化 · `[perf]`）

**目标**：在不改变搜索树结果（`bench` 节点数与签名完全一致，即 **NFC / No Functional Change**）的前提下提升每秒搜索节点数（NPS），让同等时间下搜得更深。

- **核心热路径文件**：
  - [src/rapfi_bridge.cpp](../src/rapfi_bridge.cpp) / [src/nnue.cpp](../src/nnue.cpp)：NNUE 占总耗时约 70%–80%。已落地 PR #1（移除冗余 `Board::move/undo`，实测 `+7.7%` NPS）。后续可探索：增量 `beforeMove/afterUndo` 直接挂钩 `Position::make_move/undo`（省去每次 `extractMoves` + `syncMoves` 线性扫描）。
  - [src/position.cpp](../src/position.cpp)：落子/悔棋四方向单线棋型更新与候选点维护。
  - [src/move.cpp](../src/move.cpp)：`MovePicker` 延迟生成与增量选点（避免在早期就对全部候选点排序）。
  - [src/tt.cpp](../src/tt.cpp)：置换表探测与写回对齐（注意已验证子表预取在 `bench/experiments.md` 中无效，不要重复踩坑）。
- **验证标准**：
  ```bash
  # 交替成对测速（要求 non_functional_identical == true 且中位 NPS 增益 >= +1.5%）
  python3 scripts/momoku_tune.py bench-ab \
    --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
    --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
    --rounds 9 --depth 14 --output /tmp/bench_ab.json
  ```

---

### 2. 剪枝策略与阈值（`[tune]` / `[feature]`）

**代码位置**：[src/search.cpp](../src/search.cpp)（Step 6–12）与 [src/search_params.h](../src/search_params.h)。

当前引擎已实现且参数化的剪枝机制（均可通过 `setoption` 动态调整、通过 `tuneparams` 导出）：

| 机制 | 代码位置 | 现有可调参数 | 调优思路 |
|---|---|---|---|
| **Razoring** | `search.cpp` Step 6 | `RazorMaxDepth`, `RazorBase`, `RazorQuad` | 浅层低分直接进 `qsearch`；注意 NNUE 分值量纲比古典评估大，盲目放大倍数容易漏杀或欠剪 |
| **Futility Pruning** | `search.cpp` Step 7 | `FutilityMaxDepth`, `FutilityBase`, `FutilityQuad` | 非 PV 节点静态评估远超 `beta` 时提前截断；可结合 `improving` 动态收放 |
| **IIR（内部迭代缩减）** | `search.cpp` Step 9 | `IIRCutDepth`, `IIRReduction` | 无 TT 着法时对 PV / 深层 Cut 节点减深 |
| **LMP（着法数剪枝）** | `search.cpp` Step 12 | `LMPDepthCoeff`, `LMPBase` | 按 `moveCount` 和 `improving` 截断后排安静着法 |
| **孤立/分散着法剪枝** | `search.cpp` Step 12 | `TrivialPruneDepth`, `DispersedPruneDepth`, `DispersedDistance` | 浅层跳过远离战场的无关落子 |
| **Aspiration 窗口** | `search.cpp` 根节点循环 | `AspirationMinDepth`, `AspirationDeltaBase`, `AspirationDeltaDiv` | 迭代加深窗口宽度；结合 `meanSquaredScore` 动态伸缩 |

**高潜力新机制（`[feature]`）**：
- **LMR（Late Move Reductions）**：当前主循环 `newDepth = depth - (opT5 ? 0 : (opT ? 1 : 2))` 尚未引入对后排安静着法的对数减深。实施要点：必须结合历史分/NNUE Policy 排名平滑减深，并配合零窗口验证重搜，严格在真实棋钟（而非纯固定节点）下验证，避免浅层搜索噪音和 NPS 拖累。
- **Null Move / ProbCut**：五子棋迫着（冲四/活三）极多，只有在 `!opT` 且无局部迫着威胁时才可尝试保守 ProbCut，需严防战术盲区。

**自动化参数调优（SPSA，仅限 STC 开局库）**：
```bash
python3 scripts/momoku_tune.py spsa \
  --engine /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --category pruning \
  --mode nodes --nodes 12000 \
  --iterations 40 --pairs-per-iter 12 \
  --output /tmp/spsa_pruning
```
> 严禁在 SPSA 或反复试参阶段使用 `bench/openings/ltc_validate_256.json`！所有调参只能在 `stc_tune_256.json` 上进行，胜出参数写回 `src/search_params.h` 后再进 LTC 留出集终验。

---

### 3. 选点评分与着法排序（Move Ordering）

Alpha-Beta 的效率极度依赖“第一手就发生 Beta 截断”。

- **代码位置**：[src/move.cpp](../src/move.cpp)（`MovePicker::extraScore()`）、[src/history.h](../src/history.h)、[src/eval.cpp](../src/eval.cpp)。
- **现有四层排序信号**：
  1. **TT 着法（`ttMove`）**：最高优先级；
  2. **古典棋型 Policy 表**：`PolicySelfWeight`、`PolicyOppWeight`（以及 3876 维外部 `PolicyFile`）；
  3. **历史启发 & 反手启发**：`HistoryThreatDiv`、`HistoryQuietDiv`、`CounterMoveBonus`、`HistoryBonusQuad/Lin/Bias`；
  4. **Rapfi Mix9SVQ NNUE Policy Head**：`NNUEPolicyWeight`、`NNUEPolicyMinDepth`。
- **高潜力扩展**：
  - **Continuation History（2-ply / 4-ply 延续历史）**：记录上一步对手/己方着法后的最佳应对；
  - **Killer Moves（杀手着法）**：同层引发 Beta 截断的非迫着着法；
  - **NNUE Policy 与 LMP/LMR 联动**：NNUE Policy 置信度极低的后排着法可更激进地剪枝或减深。

---

### 4. 调用 NNUE 的阈值控制（算力与精度的核心权衡）

在 CPU 上，NNUE 评估比古典评估慢约 4–5 倍，但局面判断和选点远强于古典评估。**“在哪些节点调用 NNUE、怎么缩放其分值”是 ROI 最高的杠杆之一**。

- **现有 NNUE 控制参数**（[src/search_params.h](../src/search_params.h)）：
  - `NNUEValueScale`：NNUE 评估值缩放比例（影响与剪枝阈值、Aspiration 窗口的相对尺度）；
  - `NNUEPruning`（`0` 默认 / `1` 保守放宽 / `2` 关闭前向剪枝）及 `NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`；
  - `NNUEPolicyWeight` 与 `NNUEPolicyMinDepth`：控制 NNUE Policy 排序的权重及**最低触发深度**。
- **关键经验（来自实测）**：
  - **深度阈值决定成败**：早期在 `NNUEPolicyMinDepth = 4` 调用 Policy Head 时，叶节点附近调用过于频繁，NPS 下降抵消了排序收益（几乎 +0 Elo）；将阈值提高到 **`NNUEPolicyMinDepth = 8`、`NNUEPolicyWeight = 250`** 后，仅在子树庞大的高层节点调用 Policy（且复用 `evaluateValue` 已维护好的增量累加器），NPS 开销仅 ~6.5%，换来超过 **+80~110 Elo** 的净提升！
  - **避免盲目放大剪枝倍率**：实测单纯将 `NNUERazorScale=200, NNUEFutilityScale=200` 放宽反而带来约 `-66 Elo` 退化（有效搜索深度下降），说明调整 NNUE 剪枝阈值时必须同时关注 LMP 与有效深度。
- **后续方向**：
  - **Eval 阈值触发/混合评估**：在明显单边局面或极浅层使用快速古典评估替代 NNUE，把 NNUE 算力留给关键分支；
  - **Policy 缓存**：在 TT 或节点栈上缓存高层节点的 NNUE Policy Top-K，避免迭代加深重复计算。

---

### 5. 搜索数据库、开局库与新特性

- **开局库体系**（[scripts/openings/build_books.py](../scripts/openings/build_books.py)）：
  - 已内置三套 D4 严格互斥、经 Rapfi Mix9SVQ 100 万 + 400 万节点双档验证的 256 局面平衡库（覆盖 Gomocup 官方赛事开局、26 标准开局 + 第五手打点、Swap1 平衡点、`rapfi-balanced-29-v1` 与 `opengen`）。
- **外部权重与搜索数据库扩展方向**：
  - **古典评估/选点表热加载**：已有 `setoption name EvalFile/PolicyFile`，可接入离线监督/自对弈训练出的 3876 维 CombIndex 表；
  - **开局/定式数据库（Opening Book / Rapfi DB）**：可参考 `third_party/rapfi/Rapfi/database/`（`.db` / `.lib`）在根节点查询已证明胜负或平衡分支，避免开局浪费时间；
  - **时间管理调优（`time` 类 5 参数）**：`MoveOverhead`、`TimeMovesToGo`、`TimeOptimumPct`、`TimeMaximumPct`、`TimeIterStopPct`（[src/time_management.cpp](../src/time_management.cpp)），现在可直接在 `clock` 模式下用 STC/LTC 调优（例如引入“根节点最佳着法稳定性 / 分数骤降加时”机制）；
  - **多线程 Lazy SMP 验证**：目前测试框架锁定 `Threads=1`；开放多线程前需单独补齐多线程 TSAN/竞态回归测试及多核扩展性（2/4/8 线程 Elo 增益）验收。

---

### 6. VCF 与静态搜索（`qsearch`）策略

**代码位置**：[src/search.cpp](../src/search.cpp)（`Worker::qsearch`，第 757–912 行）与 [src/move.cpp](../src/move.cpp)（`P_VCF` 着法生成）。

- **现有机制**：
  - 主搜索深度耗尽后进入 `qsearch`，生成冲四/必防（`P_VCF`）着法，由 `QSearchQuietLimit` 控制非冲四着法数量上限。
- **高价值优化方向**：
  1. **消除强制堵四（`opT5`）节点的无效 `staticEval`**：在 `qsearch` 中当 `opT5` 为真时，当前代码仍调用了一次 `staticEval(pos, params)`（触发 NNUE），随后立即将 `bestValue = -VALUE_INFINITE` 跳过 stand-pat，且该静态值不会被 `search`/`qsearch` 再次读取。将其改为 `ss->staticEval = VALUE_NONE` 可直接省去每次强制堵四的 NNUE 耗时。
  2. **独立 VCF 求解器 + 杀棋缓存**：在根节点或高深度节点先用极轻量、无 NNUE 的纯威胁 VCF 搜索（仅扩展 `T5`/`TH4`/`T4`）快速判定必胜/必防，命中即秒杀，大幅减少主树在战术必胜局上的算力浪费。
  3. **有限深度 VCT（连续活三/冲四）**：在 `qsearch` 或浅层主搜索中按威胁强度分级扩展，同时设置严格节点/深度上限防止组合爆炸。

---

## 二、标准调优工作流（从想法到合入 PR）

```text
提出单一假设 → 快速消融初筛 (quick 5+0.05) → [可选 SPSA 寻优 (仅 STC 库)]
    → 写入代码默认值 → verify --asan → Stage 1 STC (10+0.1, [0,+20])
    → Stage 2 留出 LTC (60+0.6, [0,+15]) → verify-games 审计 + report.html 复盘
    → pr-check 生成 PR 描述 → 开 PR（6 项 CI 全绿 + 维护者盲测复核）
```

### 实操命令速查

```bash
# 0. 在隔离 worktree 编译干净的 master 基线（切勿复用旧二进制）
git fetch origin && git worktree add /tmp/momoku-base origin/master
(cd /tmp/momoku-base && cmake --preset linux-nnue-avx2 && cmake --build --preset linux-nnue-avx2-build -j)

# 1. 快速消融初筛（STC 库，5+0.05 棋钟，48 并发约 40–60 秒）
python3 scripts/momoku_tune.py match --preset quick --mode clock --no-tc-scaling \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand-opt NNUEPolicyWeight=250 --cand-opt NNUEPolicyMinDepth=8 \
  --max-pairs 64 --workers 48 --output /tmp/exp/quick

# 2. 写入代码后全量正确性与 Sanitizer 校验
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/exp/verify.json

# 3. Stage 1：正式 STC 棋钟 SPRT（10+0.1，自动按 NPS 缩放，跑到触界）
python3 scripts/momoku_tune.py match --preset stc \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --workers 48 --output /tmp/exp/stc

# 4. Stage 2：留出 LTC 棋钟 SPRT（60+0.6，严格留出集，跑到触界）
python3 scripts/momoku_tune.py match --preset ltc \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --workers 48 --output /tmp/exp/ltc

# 5. 检查审计与交互式报告（浏览器打开 report.html 查看 LLR/Elo 曲线与 WW/LL 棋谱回放）
python3 scripts/momoku_tune.py verify-games --dir /tmp/exp/ltc

# 6. 生成标准 PR 描述并校验红线
python3 scripts/momoku_tune.py pr-check --base-ref origin/master \
  --verify-report /tmp/exp/verify.json \
  --stc-report /tmp/exp/stc/report.json \
  --ltc-report /tmp/exp/ltc/report.json \
  --output /tmp/exp/pr_body.md
```

---

## 三、完整实战案例：启用高层 NNUE Policy 选点排序

1. **提出假设**：Momoku 已在 `src/rapfi_bridge.cpp` 实现了 Mix9SVQ `evaluatePolicy`，但默认关闭（`NNUEPolicyWeight = 0, NNUEPolicyMinDepth = 4`）。低深度（`depth >= 4`）启用会拖累 NPS，但若将阈值提高到高层子树（`depth >= 8`），只需极少量 Policy 调用即可大幅改善前几层的着法排序。
2. **快速消融（新 STC 库，`clock 5+0.05`，64 对上限）**：
   - `d=10, w=150`：`H1_ACCEPTED`，`+105.3 ± 57.4 Elo`，`ptnml [2, 2, 27, 4, 16]`
   - `d=8, w=120`：`H1_ACCEPTED`，`+81.9 ± 50.0 Elo`，`ptnml [2, 2, 32, 5, 13]`
   - `d=12, w=250`：`H1_ACCEPTED`，`+88.7 ± 50.7 Elo`，`ptnml [3, 1, 30, 9, 13]`
   - **`d=8, w=250`**：`H1_ACCEPTED`，**`+113.1 ± 60.0 Elo`**，`ptnml [6, 1, 24, 10, 21]`，NPS 仅降 `6.5%`
3. **固化代码与正确性校验**：将 `nnuePolicyWeight = 250`、`nnuePolicyMinDepth = 8` 写入 [src/search_params.h](../src/search_params.h)，`verify --preset linux-nnue-avx2 --asan` 全绿（古典 `bench` 保持 `72449 / 0x9c95f6add2ecab40` 零影响，NNUE `bench` 变为 `40186 / 0xc451b55eb75cf483`）。
4. **正式两阶段棋钟验收（vs `master` `04e957e`，48 并发，0 超时）**：
   - **Stage 1 STC（`10+0.1` 缩放 `×1.127`，`[0, +20]`）**：**`H1_ACCEPTED`**（`LLR = +2.995`），**`+66.46 ± 37.66 Elo`**（`LOS 100.0%`，127 对 / 254 盘，`W/D/L = 137/28/89`，`ptnml = [12, 8, 59, 16, 32]`，`verify-games` 9/9 PASS）；
   - **Stage 2 留出 LTC（`60+0.6` 缩放 `×1.098`，`[0, +15]`）**：**`H1_ACCEPTED`**（`LLR = +2.961`），**`+64.28 ± 32.68 Elo`**（`LOS 100.0%`，164 对 / 328 盘，`W/D/L = 161/66/101`，`ptnml = [15, 14, 68, 30, 37]`，`verify-games` 9/9 PASS）。
5. **经验沉淀**：
   - **一定要用真实棋钟测带 CPU 开销的改动**：NNUE Policy 降低了约 6.5% NPS，但在真实棋钟下依然净赚大幅 Elo，证明排序带来的分支缩减远超单节点开销；
   - **把“是否调用”和“权重多大”分开调**：`NNUEPolicyMinDepth` 控制成本边界，`NNUEPolicyWeight` 控制排序力度，二者配合才能找到 Pareto 最优点。
