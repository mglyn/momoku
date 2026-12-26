# Momoku 引擎调优、对局与 PR 验证指南

本指南面向人类贡献者与 Coding Agent，梳理 Momoku（15×15 Freestyle / Standard / Renju 五子棋 C++20 + Rapfi Mix9SVQ NNUE 引擎）的 **六大优化方向**、**代码切入点**、**标准对局/审计与 PR 验证规范** 以及 **避坑索引**。

> **核心原则（对齐 Stockfish / Fishtest）**：每次只验证**一个可归因的假设**，先固定干净 `master` 基线再改代码，一切结论以 **真实棋钟 Pentanomial SPRT（STC `20+0.2` `[0,+4]` → 留出 LTC `60+0.6` `[0,+4]`，深度缩放可选 VLTC `180+1.8`）** 和 **`verify-games` 独立审计** 为准，绝不凭直觉或单次浅搜拍板。  
> **动工前必读**：[架构、设计取舍与优化历史](ARCHITECTURE.md)（含全部组件源码定位、PR #4 → #165 演进与**完整已证伪方案清单**，避免重复踩坑）。

---

## 一、六大优化方向与代码地图

### 1. 搜索与推理性能（NPS 优化 · `[perf]`）

**目标**：在不改变搜索树结果（`bench` 节点数与签名逐比特一致，即 **NFC / No Functional Change**）的前提下提升每秒搜索节点数（NPS），让同等时间下搜得更深。

- **核心热路径文件**：
  - [src/nnue/nnue_accumulator.cpp](../src/nnue/nnue_accumulator.cpp)：Mix9SVQ 增量累加器 `Accumulator::move`（四射线交错更新、25-bit 分组提交掩码、持久 `deltaConv`）。
  - [src/nnue/network.cpp](../src/nnue/network.cpp) / [src/nnue/backends/](../src/nnue/backends/)：`starBlock4` / `evalValueHead` / `evalPolicyHead` 按 ISA 独立的零 SIMDe 原生 SIMD 算子内核（含 PR #106 ARM64 NEON 与 PR #143 Fused Tiled AVX2/AVX512 `M=2/M=4`）。
  - [src/position.cpp](../src/position.cpp) / [src/rules/renju.cpp](../src/rules/renju.cpp)：`make_move_impl<false>` 四方向单线棋型更新、`PackedUnit` 日志悔棋、`candCol[16]` 与 Renju 禁手热路径。
  - [src/move.cpp](../src/move.cpp)：SoA `MovePicker::nextMove()`、`extraScore()` 与向量化 `popBestMove()`。
  - [src/tt.cpp](../src/tt.cpp)：64B 5-slot 无锁原子置换表与 10-bit `1/8-ply` 深度编码（已验证子表预取无效，详见 [ARCHITECTURE.md 第四节](ARCHITECTURE.md)）。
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

**代码位置**：[src/search.cpp](../src/search.cpp)（`1/8-ply` 连续浮点 `SearchDepth`、Step 4–16 纯函数契约）及 [src/search_params.h](../src/search_params.h)（63 项可调参数，按 `Freestyle`/`Standard`/`Renju` 独立维护默认表）。

当前引擎已实现并参数化的核心机制（均可通过 `tuneparams` 导出、`setoption` 调节）：

| 机制 | 代码位置 | 现有可调参数 | 现状与调优要点 |
|---|---|---|---|
| **TT 截断** | `search.cpp` Step 4 | — | 非 PV 精确深度截断 + 同步更新威胁/安静历史（PR #127） |
| **Razoring** | `search.cpp` Step 6 | `RazorMaxDepth`, `RazorBase`, `RazorQuad` | 保护 `!opT && !opHasT4H3` 与 `qsearch` fail-high 回落 |
| **深层线性 RFP** | `search.cpp` Step 7 | `FutilityMaxDepth`, `FutilityBase`, `FutilitySlope`, `FutilityTtSlope` | PR #105：`FutilityMaxDepth=24`，保护 `!opT && !opHasT4H3 && !ss->ttPv && !contB4`，fail-soft 返回 `(eval + beta) / 2` |
| **IIR & PV TT-lag IIR** | `search.cpp` Step 9 | `IIRCutDepth`, `IIRReduction` | 无 `ttMove` 减深 + PR #163 连续 `1/8-ply` PV TT 深度滞后减深 |
| **LMP / 浅层 Policy 裁剪** | `search.cpp` Step 12 | `LMPDepthCoeff`, `LMPBase`, `TrivialPruneDepth`, `Dispersed*`, `PolicyPruneMaxDepth`, `PolicyPruneBias`, `PolicyPruneSlope` | 循环前 LMP 守卫 + PR #144 浅层 NNUE Policy 降序阈值提前 `break` |
| **Singular & Near-B4 延伸** | `search.cpp` Step 14 | `SingularMinDepth`, `SingularTtDepthMargin`, `SingularBetaSlope`, `SingularDepthPct`, `SingularDoubleExtMargin` | 参数化单延/双延/Multi-Cut/负延 + PR #146 非 SE 邻近冲四 `ttMove` 半层延伸 |
| **连续 `1/8-ply` Policy-LMR** | `search.cpp` Step 15–16 | `PolicyLmrBias`, `Scale`, `Max`, `2dSlope`, `MaxSlope`, `TtPv`, `CutNode`, `NotImproving`, `GivesThreat`, `UselessDefend`, `LmrDeeperBase`, `LmrDeeperSlope` | PR #153 取整前连续累加 + PR #145/163 无效防守 LMR + PR #163 连续 `mainHistory` `statScore` 调减 + 涨跌自适应重搜 |
| **Aspiration 窗口** | `search.cpp` 根节点循环 | `AspirationMinDepth`, `AspirationDeltaBase`, `AspirationDeltaDiv` | 真实时钟下窄对称窗已最优（见 [ARCHITECTURE.md 第四节](ARCHITECTURE.md)） |

> **避坑提醒**：NMP、ProbCut、FHR、Forward Futility、Static Eval Correction History、高维重调已饱和老 21 参以及真实时钟拉宽 Aspiration 均已实测否决，详见 [ARCHITECTURE.md 第四节](ARCHITECTURE.md)。

**正交小维度 SPSA 调优（严禁使用留出集）**：
```bash
# 按正交 tuneGroup 锁定未调过的 4–10 维处女地（如 time / singular / policy_lmr / ordering）
python3 scripts/momoku_tune.py spsa \
  --engine /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --group singular \
  --iterations 60 --pairs-per-iter 16 \
  --output /tmp/spsa_singular
```
> 严禁在 SPSA 或反复试参阶段使用 `bench/openings/ltc_*.json`！所有调参只能在 `stc_*` 开局库上进行，推荐优先使用 Fishtest `c_end/r_end` 调度与 4–10 维正交处女地分组；胜出参数写回 `src/search_params.h` 对应规则表后，再进完整 STC → 留出 LTC（或直接留出 LTC）终验。

---

### 3. 选点生成与着法排序（Move Ordering）

**代码位置**：[src/move.cpp](../src/move.cpp)、[src/position.cpp](../src/position.cpp)（`candCol[16]`）、[src/history.h](../src/history.h)。

- **现有候选与排序体系**：
  1. **强制手阶梯**：`T5[us]` → `T5[op]` → `TH4[us]` → `TH4[op]` → `T4H3[op]`（`b4Pos` 反防 + Renju 递归解禁防点）→ 双范围候选（内部 `SQUARE2_LINE3`，根 / 深层 PV / 必败兜底 `SQUARE3_LINE4`，PR #99）；
  2. **TT 着法（`ttMove`）**：最优先探测（PR #125 已修复首迭代未排序误种）；
  3. **全深度 NNUE Policy Head**：`NNUEPolicyWeight`（主搜索 `depth >= 0.5` 全深度启用，同时驱动 Policy-LMR 与浅层 Policy 裁剪）；
  4. **多层历史与反手启发**：`MainHistory`（威胁/安静双桶，TT 截断同步更新）+ `Cont1HistoryPct` / `Cont2HistoryPct` 加权 1/2-ply 连续历史 + `CounterMoveHistory` + `HistoryHighFailMargin` / `HistoryMalusPct`。
- **已验证边界**：4-ply `cont4History` 挤占 L2（`-21.7 Elo`）；杀手着提前至 Policy 前节点 `+42%`；`2-Slot Killer` 已被吸收（`-1.87 Elo`）。

---

### 4. NNUE 交互与权重演进

- **现有控制参数**：`NNUEValueScale`、`NNUEPolicyWeight`；Renju 使用 `NNUEBlackFile` / `NNUEWhiteFile` 双权重槽。
- 详见 [NNUE 使用与性能优化指南](NNUE.md)。后续重点为基于自弈管线的下一代自研 NNUE 网络与权重迭代。

---

### 5. 开局库、时间管理与多线程扩展

- **冻结测试开局库**（`bench/openings/`）：
  - 平衡库：`stc_tune_256.json`（2,048 局）/ `ltc_validate_256.json`（1,024 留出局），Standard 与 Renju 另有对应平衡库；
  - **UHO 偏置开局库**（PR #137）：`stc_uho_freestyle.json` / `ltc_uho_freestyle.json` 及 Renju 对应 UHO 库，用于降低和棋率、提高高成熟度引擎 SPRT 检出效率（关键里程碑仍交叉复验平衡留出集）。
- **YXDB 实战开局库（如 Swap1）**：
  - 实证严禁使用跨引擎转换库或开启 `DatabaseWritePly > 0` + `MultiPV > 1` 写入内节点（均会毒化评估或拉低 NPS）；构建原生 Mix9SVQ 实战库必须采用 **100% 纯 `MultiPV=1` 根节点 `BOUND_EXACT`** 写入。
- **动态时间管理**（[src/time_management.cpp](../src/time_management.cpp)、[src/search.cpp](../src/search.cpp)）：
  - 含步数相位曲线与 `fallingEval / instability / timeReduction / effortScale` 共 10 项钟表参数（PR #153/156），支持 `singleForcedMove` 与 `singularRoot` 提前停机。
- **多线程 Lazy SMP**：详见 [ARCHITECTURE.md 2.8 节](ARCHITECTURE.md) 与 [docs/CLUSTER.md](CLUSTER.md)。

---

### 6. 静态搜索（`qsearch`）边界

**代码位置**：[src/search.cpp](../src/search.cpp)（`Worker::qsearch`）与 [src/move.cpp](../src/move.cpp)（`MovePicker::genVCFMove`）。

- 维持局部 `EXPAND_L4` 冲四稳定器 + `opT5 == 1` 快路径 + `QSearchQuietLimit = 5`。无界全盘 VCF（`-72.6 Elo`）、Rapfi 式 QVCF（`-52.9 / -55.9 Elo`）以及高触发率中层 VCF（`-42.6 Elo`）均已证伪。

---

## 二、标准调优工作流（从想法到合入 PR）

```text
查 ARCHITECTURE.md 避坑 → 提出单一假设 → [可选小维度正交 SPSA (仅 STC 库)]
    → 写入代码默认值 → verify --asan --strict-format
    → Stage 1 STC (20+0.2, [0,+4]) → Stage 2 留出 LTC (60+0.6, [0,+4]，可选 VLTC 180+1.8)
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

# 2. Stage 1：正式 STC 棋钟 SPRT（20+0.2, [0,+4]，自动按 REFERENCE_NPS=450k 缩放，跑到触界）
python3 scripts/momoku_tune.py match --preset stc \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --workers 32 --output /tmp/exp/stc

# 3. Stage 2：留出 LTC 棋钟 SPRT（60+0.6, [0,+4]，严格留出集，跑到触界）
python3 scripts/momoku_tune.py match --preset ltc \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --workers 32 --output /tmp/exp/ltc

# 4. 独立审计与交互式报告（真实棋钟逐局重判与统计核验；固定节点 / nodestime 模式可另加 --replay 16 抽样重放；浏览器打开 report.html 查看 LLR/Elo 曲线与 WW/LL 回放）
python3 scripts/momoku_tune.py verify-games --dir /tmp/exp/ltc

# 5. 红线审计并生成标准 PR 描述
python3 scripts/momoku_tune.py pr-check --base-ref origin/master \
  --verify-report /tmp/exp/verify.json \
  --stc-report /tmp/exp/stc/report.json \
  --ltc-report /tmp/exp/ltc/report.json \
  --output /tmp/exp/pr_body.md

# 6. 维护者权威复验（在隔离 worktree 中用私有盲测集复跑 bench-ab + LTC SPRT，可加 --comment 回帖到 PR）
python3 scripts/momoku_tune.py review-pr --pr <PR编号> --workers 16 --comment
```

### 节点时间模式（`--nodestime`）与异构设备 SPSA

当在笔记本、手机（Termux）或混合算力集群上运行 SPSA（含 `--group time` 动态时间管理参数）或等节点对照实验时，可开启 Stockfish 风格的 `--nodestime`（`auto` 默认取 `450` nodes/ms = `450k` 虚拟 NPS，经典模式 `1280`）：

```bash
# 本地单机（笔记本 / 手机 Termux）确定性虚拟棋钟 SPSA（支持 --group time）
python3 scripts/momoku_tune.py spsa \
  --engine build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --group time --mode clock --tc 20+0.2 --nodestime auto \
  --iterations 60 --pairs-per-iter 4 --workers 2 --output /tmp/spsa_nodestime

# 集群提交 nodestime 异步 SPSA，并在收敛后自动衔接真实挂钟 STC -> LTC 门禁
python3 scripts/momoku_cluster.py submit-spsa \
  --server http://<coordinator>:8765 --engine-ref origin/master \
  --group time --tc 30+0.3 --nodestime auto --total-pairs 5000 \
  --auto-stc --auto-ltc
```

> **注意**：`--nodestime` 会屏蔽每节点真实 CPU 耗时差异，因此非常适合 SPSA 调参与等节点消融，但**不可替代最终 PR 门禁**（`pr-check` 会自动拒绝 `nodestime` 报告，要求最终 STC/LTC 门禁使用真实挂钟 `--mode clock`）。

---

## 三、对局产物、裁决规则、冻结开局库与提交规范

### 1. 可审计对局产物与交互式报告

每次 `match --output <dir>` 都会生成可审计证据：`games.jsonl`（每盘完整落子 + 每手深度/评分/节点/耗时/PV）、`report.json`、`audit.json`，以及**单文件交互式 `report.html`**（浏览器直接打开，无需联网）：包含 LLR 轨迹与 Elo ± 95% CI 收敛曲线、Pentanomial 与分执色战绩、双方搜索遥测对比、**战术与统计异常告警**（短步漏杀 `blunder_to_mate`、深层视野跳变 `deep_blunder_to_mate`、虚报必胜 `phantom_win`、评估断崖 `eval_cliff` 与按有效时控缩放的低时钟预警 `low_clock`）、审计清单、可复现哈希，以及参考 [momolab](https://github.com/mglyn/momolab) 画法的 15×15 棋盘逐手回放（PV 预测、评分曲线点击跳转、按 WW/LL 筛选）。正式比赛期间写逐局日志与配对进度，结束后生成全量回放；需要边下边看时，可给 `match` 加 `--live-report`（独立进程最多每 5 秒刷新一次，与引擎共享 CPU 配额）。

### 2. 计时、采样与判和规则

- **计时与排程**：真实棋钟从裁判发送 `go` 计到读管道线程观察到 `bestmove`，每步另记队列派发延迟 `dispatch_ms`。同一开局换色两盘，先后手顺序按配对编号交替；v3 按预排编号连续入样，首次满足最小样本数且触界时停止计分。在途完成的额外配对保存在 `unscored.jsonl`，其中的故障同样会使整场无效；超时或审计失败返回非零退出码（调查时请保留原目录并核对 `audit.json`，复测使用新目录）。
- **胜负与和棋裁决**：先检查本手是否成五获胜；对局仍在进行时，从第 100 手起，只要最近连续 8 手实际着法都带有精确评分且 `|score| <= 20 cp`，即按评分判和（缺分、`upperbound`、`lowerbound` 或超阈值均清零计数）。第 140 手为非决胜局面的软判和上限；若进入确证杀棋或确认大优（默认 `--draw-grace-cp 300`），自动延缓判和（确证杀棋持续至终局，非杀棋大优最高宽限至 `--draw-grace-max-ply 180`）。`verify-games` 按开赛规则逐局独立核验。

### 3. 冻结开局库来源与隔离规范

仓库内置的平衡开局库均由 [scripts/openings/build_books.py](../scripts/openings/build_books.py) 从五类公开来源构建（Gomocup 2016–2025 官方开局、26 标准开局 + 第五手打点、Swap1 一手交换平衡点、Rapfi 深搜均势集 `rapfi-balanced-29-v1` 及 Rapfi `opengen` 均势补全），全部经 D4 对称去重与 **Rapfi Mix9SVQ 100 万 + 400 万节点双档复核**（评分 `±60` 以内、漂移 `≤45`）后按相同配比互斥切分：
- `bench/openings/stc_tune_256.json`（**2,048 个开局**，文件名沿用旧称以保持兼容，仅用于 STC 初筛与 SPSA 调参）；
- `bench/openings/ltc_validate_256.json`（**1,024 个留出开局**，文件名沿用旧称以保持兼容，仅用于最终 LTC / `simplify` 验收，严禁用于调参）；
- 仓库外另配同源互斥的私有盲测开局库（默认读取 `MOMOKU_PRIVATE_OPENINGS` 或 `../data/momoku-private/blind_review_256.json`，由 `build_books.py` 或 `make-private-book` 生成），配合 `.github/CODEOWNERS` 与 `review-pr` 把关最终合入。

### 4. 提交前缀与 PR 规范

- `[perf]`：非功能性性能优化（须保持 `bench` 节点数与签名逐比特一致，且 `bench-ab` 中位 NPS 增益 `>= +1.5%`）；
- `[tune]`：参数或权重调优（须通过 STC → 留出 LTC Pentanomial SPRT）；
- `[feature]`：新搜索机制、剪枝策略或协议能力（须通过 STC → 留出 LTC Pentanomial SPRT）；
- `[refactor]`：代码简化或重构（须通过留出 LTC `simplify` 非退化 SPRT 或零功能变更校验）；
- `[bugfix]`：正确性或稳定性修复（须附回归测试）。
- 普通贡献 PR **严禁修改 `VERSION`**（版本号由维护者发版时统一递增）。

完整历史案例与逐代 Elo 账本（PR #4 → #165）请参见 [ARCHITECTURE.md 第三节](ARCHITECTURE.md)。
