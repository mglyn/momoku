<p align="center">
  <img src="docs/assets/momoku.png" width="144" height="144" alt="Momoku 灰白小猫图标">
</p>

<h1 align="center">Momoku</h1>

<p align="center">15×15 无禁手五子棋搜索引擎</p>

<p align="center">
  <strong><a href="https://mglyn.github.io/momoku">在线分析与人机对弈：https://mglyn.github.io/momoku</a></strong>
</p>

Momoku 使用 C++20 编写，通过标准输入输出与棋盘界面或对局程序通信。搜索支持经典棋型评估和 Rapfi Mix9SVQ NNUE，可以分析指定局面的最佳着法和后续变化。

[在线体验](https://mglyn.github.io/momoku) · [构建与运行](docs/BUILD.md) · [架构与优化历史](docs/ARCHITECTURE.md) · [NNUE 使用与优化](docs/NNUE.md) · [引擎协议](docs/PROTOCOL.md) · [调优指南](docs/TUNING_GUIDE.md) · [对局与验证](docs/TESTING.md) · [分布式集群](docs/CLUSTER.md) · [开发说明](docs/DEVELOPMENT.md)

## 在线体验（Web 版）

直接打开 **[https://mglyn.github.io/momoku](https://mglyn.github.io/momoku)** 即可在浏览器本地运行完整 Momoku 引擎（无需下载安装，支持桌面与手机浏览器）：

- **原生 WebAssembly 加速**：自动启用 WASM SIMD128 / Relaxed SIMD 与多线程（`SharedArrayBuffer`，最高 32 核），并自动拉取及本地缓存 Mix9SVQ NNUE 权重。
- **分析与对弈**：支持自由分析（Multi-PV 实时候选、完整变化预览、胜率走势）、人机对弈（执黑 / 执白 / AI 互搏）、Swap1 一手交换，以及棋谱导入导出与链接分享。

## 棋力演进

在固定同一份 `Mix9SVQ` NNUE 权重与单线程（`Threads=1`）条件下，对从 PR #24 至 PR #105 的 8 个关键里程碑执行 14,000 局留出集全循环赛（每版本 3,500 局，`15+0.15` 真实时钟，`ltc_validate_256.json`），当前主线相对首个静态 NNUE 基线（PR #24）累计提升 **`+602.8 Elo`**，并对所有前序里程碑保持全胜领先：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/elo_progression_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/elo_progression_light.svg">
    <img src="docs/assets/elo_progression_light.svg" alt="Momoku 单线程 8 里程碑 Elo 演进折线图（PR #24 至 PR #105，累计 +602.8 Elo，14,000 局）" width="100%">
  </picture>
</p>

<details>
<summary>查看 8 里程碑完整循环赛数据（Bradley-Terry MLE · 14,000 局 · 3,500 局/版本）</summary>

| 里程碑 | Commit | 主要变更 | 累计 Elo (相对 #24) | 相对主线 (±95% CI) | 单步增量 | 总胜率 (W / D / L) |
|---|---|---|---:|---:|---:|---:|
| **PR #24** `v01-base` | `c0df85c` | 静态链接 Mix9SVQ NNUE 基线（Policy-LMR 之前） | `+0.0` | `-602.8 ± 27.1` | — | `4.84%` (`72 / 195 / 3233`) |
| **PR #36** `v02-lmr-simd` | `646e70d` | 全深度 NNUE Policy + 二维 LMR + SE/Multi-Cut + Mix9SVQ 全栈 SIMD 提速 | `+348.2` | `-254.7 ± 14.4` | `+348.2` | `31.36%` (`531 / 1133 / 1836`) |
| **PR #51** `v03-tm-conthist` | `73b291c` | TT-move RFP + LMR 涨跌重搜 + 动态时间管理 + 1/2-ply 连续历史 + SPSA R1-R2 | `+507.9` | `-94.9 ± 12.7` | `+159.8` | `51.84%` (`1012 / 1605 / 883`) |
| **PR #64** `v04-spsa-grpcmt` | `3469174` | `candCol[16]` + `cutNode` 修复 + 28 参 SPSA-R3 + 累加器 25-bit 分组提交 + 防守历史 | `+538.3` | `-64.5 ± 12.6` | `+30.4` | `56.09%` (`1137 / 1652 / 711`) |
| **PR #80** `v05-hotpath` | `8d0ed52` | `b4Pos` 四三反击防守（#76）+ `make_move` 威胁表与 MovePicker/LMP/Stack 热路径提速 | `+596.4` | `-6.4 ± 12.8` | `+58.1` | `64.16%` (`1390 / 1711 / 399`) |
| **PR #87** `v06-singroot` | `7b6a49a` | 强制手 TT 探查 + `opT` TT 静态分修复 + 边界候选 + `singularRoot` 钟控提前停搜 | `+588.7` | `-14.1 ± 12.8` | `-7.7` | `63.10%` (`1351 / 1715 / 434`) |
| **PR #99** `v07-s3l4-pv` | `bd4ad4f` | 真前序 `staticEval` + `SQUARE2_LINE3` 扩域 + PV 补全 + 双范围 `SQUARE3_LINE4` 候选 | `+592.3` | `-10.6 ± 12.8` | `+3.5` | `63.59%` (`1346 / 1759 / 395`) |
| **PR #105** `v08-linear-rfp` | `d14f426` | 深层线性 RFP（`depth<24`，斜率 `34/42`）+ `!contB4` 与 `!st.cntT[T4H3][op]` 护栏 | **`+602.8`** | **`+0.0 ± 12.8`** | `+10.6` | **`65.03%`** (`1455 / 1642 / 403`) |

> 评测参数：28 组全循环 × 250 换色对 = 7,000 对 / 14,000 局 · 名义时钟 `15+0.15`（按主线 32 并发 `469k NPS` 缩放到 `6.97s+0.070s`）· `Hash=32 MiB` · `Threads=1` · 开局库 `bench/openings/ltc_validate_256.json` · 权重 `mix9svqfreestyle_bsmix.bin.lz4`（`AVX512VNNI`，耗时 1.80 小时；14,000 局中仅旧版 PR #64 出现 1 次 40ms 超时，PR #80–#105 全程 0 故障 / 0 超时）。

</details>

## 参与贡献

欢迎人类贡献者与 Coding Agent 参与搜索算法、NNUE 算子、时间管理、Web 界面及测试基础设施优化。

### 1. 动手前先看
- **了解架构与避坑**：先查阅 [架构与优化历史](docs/ARCHITECTURE.md) 与 [已证伪方案档案](bench/experiments.md)，避免重复验证已淘汰思路；优化方向与切入点见 [调优指南](docs/TUNING_GUIDE.md)。
- **代码导航与构建**：模块划分见 [开发说明](docs/DEVELOPMENT.md)，Linux / Windows MinGW / WASM 构建方式见 [构建与运行](docs/BUILD.md)。
- **Coding Agent 入口**：直接遵循 [AGENTS.md](AGENTS.md) 与 [.agents/skills/tune-momoku/SKILL.md](.agents/skills/tune-momoku/SKILL.md)，可通过零依赖 CLI [scripts/momoku_tune.py](scripts/momoku_tune.py) 完成端到端编译、基准、SPRT 对局、审计与 PR 报告生成。

### 2. PR 类型与验收门禁（Stockfish 风格）

每个 PR 只验证**单一、可归因的假设**，不要把重构、参数调优与新剪枝混在同一个 PR 中：

| PR 类型 | 提交前缀 | 必需验证门禁 |
|---|---|---|
| **棋力 / 参数提升** | `[feature]` / `[tune]` | `verify --asan` PASS → **STC** `[0, +8]` `H1_ACCEPTED` → 留出 **LTC** `[0, +8]` `H1_ACCEPTED`，附新旧 `bench` 节点与签名 |
| **纯提速（无功能变更）** | `[perf]` | `verify --asan` PASS + `bench-ab --rounds 9`（`bench` 节点与签名严格一致，且中位 NPS 提升 `≥ +1.5%`） |
| **重构 / 简化** | `[refactor]` | `verify --asan` PASS + 留出 LTC `simplify` `[-8, +2]` `H1_ACCEPTED`（若不改变搜索结果则验 `bench` 签名一致） |
| **缺陷修复** | `[bugfix]` | 新增 `tests/` 回归测试 + `verify --asan` PASS（若改动搜索输出须补 `simplify` 或 `stc`） |
| **文档 / 界面 / 工程** | `[docs]` / `[infra]` | 常规 CI 6 项检查全绿（改动 `web/` 或 WASM 建议附带 `WASM` 标签验证） |

### 3. 本地验证与 CI 说明

```bash
# 1. 全量编译、单元测试、协议冒烟、确定性 bench 与 ASan/UBSan（权重通过 --nnue 或 MOMOKU_NNUE_WEIGHT 指定）
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/verify.json

# 2. 纯速度 A/B 配对测试（[perf] 补丁）
python3 scripts/momoku_tune.py bench-ab --base /tmp/momoku_base --cand <cand_bin> --rounds 9 --depth 14 --output /tmp/bench_ab.json

# 3. 两阶段 Pentanomial SPRT（STC 10+0.1 初筛 -> 严格留出 LTC 60+0.6 验收，自动按 NPS 缩放棋钟并审计每局）
python3 scripts/momoku_tune.py match --preset stc --base /tmp/momoku_base --cand <cand_bin> --output /tmp/stc
python3 scripts/momoku_tune.py match --preset ltc --base /tmp/momoku_base --cand <cand_bin> --output /tmp/ltc
```

- 完整命令、SPSA 调参、独立裁判审计（`verify-games` + 交互式 `report.html`）与多机并行测试见 [对局与验证](docs/TESTING.md) 和 [分布式集群](docs/CLUSTER.md)。
- **CI 标签**：普通 PR 默认自动运行 6 项必过检查（`clang-format`、Linux GCC/Clang、ASan+UBSan、Windows MinGW、PR Guardrails）；专项平台构建按需通过独立标签触发：
  - **`AVX`**：触发 x86-64 全 5 档 NNUE 矩阵（AVX2 / AVX2VNNI / AVX2VNNIINT8 / AVX-512 / AVX512VNNI）与 Windows INT8 编译检查；
  - **`NEON`**：触发 ARM64（Linux `NEON` / `NEON_DOTPROD` / `NEON_I8MM`、Clang + 原生契约）与 macOS Apple Silicon 构建测试；
  - **`WASM`**：触发全部 5 个 WebAssembly 变体的编译、SIMD 位精确测试与冒烟测试。

### 4. 基本红线
- 不削弱或删除 `tests/` 已有测试，不改动 `bench/openings/` 冻结开局库，不手改对局产物；
- `stc_tune_256.json` 仅用于初筛与 SPSA 调参，`ltc_validate_256.json` 严格留出用于最终 LTC 验收；
- 权重文件不入库，普通 PR 不修改 `VERSION`；PR 需经维护者复核后合入。

## 开源协议与致谢

Momoku 以 [GPL-3.0-only](LICENSE) 发布。搜索与调优借鉴了 [Stockfish](https://github.com/official-stockfish/Stockfish)，NNUE 推理移植自 [Rapfi](https://github.com/dhbloo/rapfi)。
