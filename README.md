# Momoku

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

Momoku 是一个无界面的 15×15 无禁手（Freestyle / Swap1）五子棋 C++20 搜索引擎。它通过标准输入/输出提供 UCI-like 协议，内置古典 CombIndex 评估与 **Rapfi Mix9SVQ NNUE**（Value + 可选 Policy 排序）推理，并自带参考 **Stockfish Fishtest** 方法的跨平台调优与 PR 验证闭环。

## 快速构建

### Linux / macOS（Ninja + GCC/Clang）

```bash
# 推荐：Rapfi Mix9SVQ NNUE (AVX2 + LTO)
cmake --preset linux-nnue-avx2
cmake --build --preset linux-nnue-avx2-build -j
ctest --test-dir build/cmake/linux-nnue-avx2 --output-on-failure

# 纯古典引擎
cmake --preset linux-release
cmake --build --preset linux-release-build -j
ctest --test-dir build/cmake/linux-release --output-on-failure

# Sanitizer (ASan + UBSan)
cmake --preset linux-asan
cmake --build --preset linux-asan-build -j
ctest --test-dir build/cmake/linux-asan --output-on-failure
```

### Windows（MSVC 2022）

```powershell
# Rapfi Mix9SVQ NNUE (AVX2 + LTO)
cmake --preset nnue-avx2
cmake --build --preset nnue-avx2-build

# 纯古典 Release / Debug
cmake --preset release
cmake --build --preset release-build
```

`MOMOKU_NNUE_ISA` 支持 `SSE`（SSE4.1）、`AVX2`（含 FMA）、`AVX512`（F/BW/DQ）与 `AVX512VNNI`（另需 VL 和 VNNI，Linux 构建预设为 `linux-nnue-avx512vnni`），编译期校验原生 SIMDe 宏防止静默退回软件模拟。推理源码随仓库构建。配置前设置环境变量 `MOMOKU_NNUE_WEIGHT` 指向本地权重，即可启用 NNUE 回归测试。

## Agent 调优与 PR 工作流（参考 Stockfish）

贡献者或 Coding Agent 可直接阅读 [docs/TUNING_GUIDE.md](docs/TUNING_GUIDE.md)（覆盖搜索性能、剪枝、选点、NNUE 阈值、数据库/时间管理、VCF 六大方向实战指南）、[AGENTS.md](AGENTS.md) 与 [.agents/skills/tune-momoku/SKILL.md](.agents/skills/tune-momoku/SKILL.md)，使用零依赖跨平台 CLI [scripts/momoku_tune.py](scripts/momoku_tune.py) 完成全流程：

```bash
# 1. 全量验证（编译 + 单元测试 + NNUE 回归 + 协议冒烟 + 确定性 bench + ASan/UBSan）
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/verify.json

# 2. Stockfish 风格确定性 bench（固定深度输出总节点数与签名）
python3 scripts/momoku_tune.py bench --engine build/nnue/AVX2/release/momok_0.0.9_nnue_release --depth 12 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4

# 3. 成对交替 A/B 测速（纯性能优化 [perf] 必须保证 bench 签名一致且 NPS 为正）
python3 scripts/momoku_tune.py bench-ab --base /tmp/base_bin --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release --rounds 9 --depth 14 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4

# 4. SPSA 自动参数调优（支持 pruning / ordering / aspiration / nnue 分类或任意参数子集，仅用 STC 集）
python3 scripts/momoku_tune.py spsa --engine build/nnue/AVX2/release/momok_0.0.9_nnue_release --category pruning --iterations 40 --pairs-per-iter 8 --output /tmp/spsa

# 5. 两阶段 Pentanomial SPRT 对局验证（与 Stockfish Fishtest 对齐的棋钟：STC 10+0.1 -> 严格留出 LTC 60+0.6，按本机 NPS 自动缩放时控）
python3 scripts/momoku_tune.py match --preset stc --base /tmp/base_bin --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release --output /tmp/stc
python3 scripts/momoku_tune.py match --preset ltc --base /tmp/base_bin --cand build/nnue/AVX2/release/momok_0.0.9_nnue_release --output /tmp/ltc

# 5b. 独立审计（逐局按原始落子重新裁判、重算 Pentanomial/LLR/Elo、校验种子开局排程与停止规则，固定节点模式下抽样用同一哈希二进制重下对局）
python3 scripts/momoku_tune.py verify-games --dir /tmp/stc --replay 16

# 6. 红线审计 + 生成标准 PR 描述
python3 scripts/momoku_tune.py pr-check --base-ref origin/master --verify-report /tmp/verify.json --stc-report /tmp/stc/report.json --ltc-report /tmp/ltc/report.json --output /tmp/pr_body.md

# 7. 维护者权威复验（在隔离 worktree 中用私有盲测集复跑 bench-ab + LTC SPRT，并可 --comment 回帖到 PR）
python3 scripts/momoku_tune.py review-pr --pr <PR编号> --workers 16 --comment
```

每次 `match --output <dir>` 都会生成可审计证据：`games.jsonl`（每盘完整落子 + 每手深度/评分/节点/耗时/PV）、`report.json`、`audit.json`，以及**单文件交互式 `report.html`**（浏览器直接打开，无需联网）：LLR 轨迹与 Elo ± 95% CI 收敛曲线、Pentanomial 与分执色战绩、双方搜索遥测对比、审计清单、可复现哈希，以及参考 [momolab](https://github.com/mglyn/momolab) 画法的 15×15 棋盘逐手回放（PV 预测、评分曲线点击跳转、按 WW/LL 筛选）。正式比赛期间写逐局日志和配对进度，结束后生成全量回放。需要边下边看时，可给 `match` 加 `--live-report`，独立进程最多每 5 秒刷新一次；进程与引擎共享同一 CPU 配额。

真实棋钟从裁判发送 `go` 计到其读管道线程观察到 `bestmove`。每步另记队列派发延迟 `dispatch_ms`。同一开局仍换色两盘，先后手顺序按配对编号交替；v3 按预排编号连续入样，首次满足最小样本数且触界时停止计分。在途完成的额外配对保存在 `unscored.jsonl`，其中的故障也会使整场无效。超时或审计失败返回非零退出码。调查时保留原目录并核对 `audit.json`，复测使用新目录。旧版棋谱继续按原规则复审。

仓库内置两份完全互斥（D4 对称去重）的冻结平衡开局库，均由 [scripts/openings/build_books.py](scripts/openings/build_books.py) 从五类公开来源构建（Gomocup 2016–2025 官方开局、26 标准开局 + 第五手打点、Swap1 一手交换平衡点、Rapfi 深搜均势集 `rapfi-balanced-29-v1` 及 Rapfi `opengen` 均势补全），全部经 **Rapfi Mix9SVQ 100 万 + 400 万节点双档复核**（评分 `±75` 以内、漂移 `≤50`）后按相同配比分层切分：
- `bench/openings/stc_tune_256.json`（256 个开局，仅用于 STC 初筛与 SPSA 调参）；
- `bench/openings/ltc_validate_256.json`（256 个留出开局，仅用于最终 LTC / PR 验收，严禁用于调参）；
- 仓库外还配有同源互斥的私有盲测开局库（默认读取 `MOMOKU_PRIVATE_OPENINGS` 或 `../data/momoku-private/blind_review_256.json`，由 `build_books.py` 或 `make-private-book` 生成），配合 `.github/CODEOWNERS` 与 `review-pr` 把关最终合入。

## 协议与可调参数

常用命令：

```text
uci
tuneparams
isready
setoption name Threads value 1
setoption name Hash value 64
setoption name NNUEFile value /path/to/mix9svqfreestyle_bsmix.bin.lz4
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

- `tuneparams` 以 JSON 输出 [src/search_params.h](src/search_params.h) 中全部可调参数（含 `default`/`min`/`max`/`step`/`category`），涵盖：
  - **NNUE 控制**：`NNUEValueScale`、`NNUEPruning`、`NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`；
  - **剪枝阈值**：`Razor*`、`Futility*`、`IIR*`、`LMP*`、`TrivialPruneDepth`、`Dispersed*`、`QSearchQuietLimit`；
  - **Aspiration 窗口**：`AspirationMinDepth`、`AspirationDeltaBase`、`AspirationDeltaDiv`；
  - **选点与排序权重**：`PolicySelfWeight`、`PolicyOppWeight`、`History*`、`CounterMoveBonus`、`NNUEPolicyWeight`、`NNUEPolicyMinDepth`，以及 3876 维外部 `EvalFile` / `PolicyFile`。
- 切换权重或参数会自动清空置换表与搜索历史。

## 代码结构

- `src/position.*`：棋盘状态、落子/悔棋、Zobrist key、候选点、单线模式及增量统计。
- `src/eval.*`：16 单线棋型、3876 维无序 CombIndex 及独立 value/policy 权重表。
- `src/nnue.*` / `src/rapfi_bridge.*` / `src/nnue_isa_check.cpp`：线程级 NNUE 求值器、共享库接口与原生 SIMD 校验。
- `src/nnue/`：从 [Rapfi 1387d11](https://github.com/dhbloo/rapfi/tree/1387d11312190ec66665d361ff07a7c70221b78a/Rapfi/eval) 移植的 Mix9SVQ 推理。`weights.cpp` 读取并预处理权重，`nnue_accumulator.cpp` 维护增量特征，`network.cpp` 计算 value 和 policy，`layers/` 提供 SIMD 内核。LZ4 和 SIMDe 来自同一上游版本，许可证随源码保留。
- `src/search_params.h`：集中式可调参数定义与反射元数据（零热路径 map 查找）。
- `src/move.*`：强制手（含精确 T4H3 防守）、候选点生成、历史/反手/Policy/NNUE Policy 排序。
- `src/search.*`：迭代加深、Aspiration、Alpha-Beta、qsearch/VCF、置换表和 MultiPV。
- `src/threads.*` / `src/tt.*` / `src/engine.*` / `src/uci.cpp`：线程池、64B 5-slot TT、门面与协议入口（含内置 `bench`）。

## 提交规范

- `[perf]`：非功能性性能优化（必须保持 `bench` 节点数与签名完全一致，且 `bench-ab` 显著提速）；
- `[tune]`：参数或权重调优（须通过 STC → 留出 LTC Pentanomial SPRT）；
- `[feature]`：新搜索机制/剪枝策略/协议能力（须通过 STC → 留出 LTC Pentanomial SPRT）；
- `[refactor]`：代码简化/重构（须通过 `simplify` 非退化 SPRT 或零功能变更校验）；
- `[bugfix]`：正确性/稳定性修复（须附回归测试）。

普通 PR 严禁修改 `VERSION`（版本号由维护者发版时统一通过 `scripts/bump-version-and-build.ps1` 递增）。

## 开源协议与致谢

- Momoku 基于 **GNU General Public License v3.0（GPL-3.0-only）** 开源，完整协议条款见 [LICENSE](LICENSE)。
- 与 [Stockfish](https://github.com/official-stockfish/Stockfish) 及 [Rapfi](https://github.com/dhbloo/rapfi) 采用一致的 GPL-3.0 协议：
  - 致谢 **Stockfish** 提供的搜索架构灵感及 Fishtest Pentanomial SPRT / SPSA 统计验证范式；
  - 致谢 **Rapfi** 提供的 Mix9SVQ NNUE 评估网络与五子棋评估生态。
- 二次分发本项目的二进制或衍生修改版本时，请遵守 GPL-3.0 协议，提供相应源码并保留原有版权与许可声明。
