<p align="center">
  <img src="docs/assets/momoku.png" width="144" height="144" alt="Momoku 灰白小猫图标">
</p>
<h1 align="center">Momoku</h1>
<p align="center">15×15 五子棋搜索引擎（支持无禁手 Freestyle / 标准 Standard / 连珠 Renju）</p>
<p align="center">QQ 交流群：<code>873375521</code></p>
<p align="center">
  <a href="docs/BUILD.md">构建与运行</a> ·
  <a href="docs/PROTOCOL.md">引擎协议</a> ·
  <a href="docs/NNUE.md">NNUE 指南</a> ·
  <a href="docs/TUNING_GUIDE.md">调优与验证</a> ·
  <a href="docs/CLUSTER.md">集群评测</a>
</p>

Momoku 使用 C++20 编写，通过标准输入输出与棋盘界面或对局程序通信。搜索支持经典棋型评估和 Rapfi Mix9SVQ NNUE，可以分析指定局面的最佳着法和后续变化。


## 在线体验（Web 版）

直接打开 **[https://mglyn.github.io/momoku](https://mglyn.github.io/momoku)** 即可在浏览器本地运行完整 Momoku 引擎（无需下载安装，支持桌面与手机浏览器）：

- **原生 WebAssembly 加速**：自动启用 WASM SIMD128 / Relaxed SIMD 与多线程（`SharedArrayBuffer`，最高 32 核），并自动拉取及本地缓存 Mix9SVQ NNUE 权重。
- **分析与对弈**：支持自由分析（Multi-PV 实时候选、完整变化预览、胜率走势）、人机对弈（执黑 / 执白 / AI 互搏）、Swap1 一手交换，以及棋谱导入导出与链接分享。

## 棋力演进

在固定同一份官方 `Mix9SVQ` NNUE 权重与单线程（`Threads=1`、`Hash=64 MiB`、`20+0.2` 真实时钟、`AVX512VNNI + LTO`）条件下，对 **Freestyle（无禁手）** 与 **Renju（有禁手）** 各执行 7,200 局（合计 **14,400 局，0 故障 / 0 超时**）留出 UHO 平衡开局库全循环赛，与 **`Rapfi master` (`1387d11`)** 同台竞技：

- **Freestyle（无禁手）**：当前主线（PR #163）相对 `PR #36` 累计提升 **`+244.6 Elo`**，领先 **`Rapfi master` `+115.3 Elo`**（直接交锋 **`+110.7 ± 19.1 Elo`**，胜率 `65.42%`）；
- **Renju（有禁手）**：当前主线（PR #163）相对 `PR #118` 累计提升 **`+35.4 Elo`**，领先 **`Rapfi master` `+131.7 Elo`**（直接交锋 **`+122.0 ± 13.3 Elo`**，胜率 `66.88%`）。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/elo_progression_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/elo_progression_light.svg">
    <img src="docs/assets/elo_progression_light.svg" alt="Momoku 单线程 Freestyle 与 Renju Elo 演进双栏对比图（对比 Rapfi master 1387d11，共 14,400 局：Freestyle +115.3 Elo，Renju +131.7 Elo）" width="100%">
  </picture>
</p>

<details>
<summary>查看 Freestyle 与 Renju 完整循环赛数据（Bradley-Terry MLE · 14,400 局 · 0 故障）</summary>

### Freestyle（无禁手 · 6 引擎全循环 · 7,200 局 · 2,400 局/引擎）

| 里程碑 / 引擎 | Commit | 主要变更 | 相对 Rapfi Elo (±95% CI) | 相对主线 Elo | 直接交锋 vs Rapfi | 总胜率 (W / D / L) |
|---|---|---|---:|---:|---:|---:|
| **PR #163** `v05-pr163` | `b7e8cc5` | `1/8-ply` 浮点深度 + PV TT-lag IIR + 历史 LMR + 时钟 SPSA | **`+115.3 ± 14.7`** | **`+0.0`** | **`+110.7 ± 19.1`** (`65.42%`) | **`62.21%`** (`959 / 1068 / 373`) |
| **PR #146** `v04-pr146` | `d4aa856` | 浅层策略裁剪 + 无效防守 LMR + near-B4 延伸 + Fused Tiled SIMD | `+112.9 ± 14.7` | `-2.4` | `+107.5 ± 18.2` (`65.00%`) | `61.83%` (`959 / 1050 / 391`) |
| **PR #105** `v03-pr105` | `d14f426` | 四三反击防守 + 热路径提速 + 双范围候选 + 深层线性 RFP | `+100.1 ± 14.6` | `-15.1` | `+106.7 ± 18.4` (`64.90%`) | `59.81%` (`912 / 1047 / 441`) |
| **PR #64** `v02-pr64` | `3469174` | `candCol[16]` + `cutNode` 修复 + 28 参 SPSA + 分组提交 + 防守历史 | `+28.9 ± 14.4` | `-86.3` | `+26.1 ± 19.4` (`53.75%`) | `48.27%` (`664 / 989 / 747`) |
| **Rapfi** `master` | `1387d11` | 官方基准（同款 `mix9svqfreestyle_bsmix.bin.lz4`，`AVX512VNNI + LTO`） | **`0.0 ± 14.5`** | `-115.3` | — | `43.58%` (`532 / 1028 / 840`) |
| **PR #36** `v01-pr36` | `646e70d` | 全深度 NNUE Policy + 二维 LMR + SE/Multi-Cut + SIMD 提速 | `-129.4 ± 16.3` | `-244.6` | `-122.9 ± 20.7` (`33.02%`) | `24.29%` (`189 / 788 / 1423`) |

### Renju（有禁手 · 4 引擎全循环 · 7,200 局 · 3,600 局/引擎）

| 里程碑 / 引擎 | Commit | 主要变更 | 相对 Rapfi Elo (±95% CI) | 相对主线 Elo | 直接交锋 vs Rapfi | 总胜率 (W / D / L) |
|---|---|---|---:|---:|---:|---:|
| **PR #163** `r03-pr163` | `b7e8cc5` | Renju Fishtest SPSA（12 参双绿）+ `1/8-ply` 浮点深度 + 子层机制 | **`+131.7 ± 11.6`** | **`+0.0`** | **`+122.0 ± 13.3`** (`66.88%`) | **`58.14%`** (`1406 / 1374 / 820`) |
| **PR #146** `r02-pr146` | `d4aa856` | 浅层策略裁剪 + 无效防守 LMR + near-B4 延伸 + Fused Tiled SIMD | `+123.1 ± 11.6` | `-8.7` | `+129.0 ± 14.0` (`67.75%`) | `56.53%` (`1344 / 1382 / 874`) |
| **PR #118** `r01-pr118` | `16bef73` | 原生 Renju 禁手引擎 + 黑白双权重 Mix9SVQ 推理 | `+96.4 ± 11.5` | `-35.4` | `+100.0 ± 13.5` (`64.00%`) | `51.54%` (`1167 / 1377 / 1056`) |
| **Rapfi** `master` | `1387d11` | 官方基准（同款 `mix9svqrenju_bs15_black/white`，`AVX512VNNI + LTO`） | **`0.0 ± 12.0`** | `-131.7` | — | `33.79%` (`609 / 1215 / 1776`) |

> 评测参数：Freestyle 15 组全循环 × 240 换色对 = 3,600 对 / 7,200 局（21.9 分钟）；Renju 6 组全循环 × 600 换色对 = 3,600 对 / 7,200 局（44.6 分钟）· 真实时钟 `20+0.2` · `Hash=64 MiB` · `Threads=1` · 留出 UHO 平衡开局库（`ltc_uho_freestyle` / `ltc_uho_renju`）· 同款官方 Mix9SVQ 权重 · `AVX512VNNI + LTO` · 全程 **0 故障 / 0 超时判负**。注：更早期的静态基线演进（PR #24 → PR #105，`+602.8 Elo`）见 [架构与优化历史](docs/ARCHITECTURE.md)。

</details>

## 参与贡献

欢迎人类贡献者与 Coding Agent 参与搜索算法、NNUE 算子、时间管理、Web 界面及测试基础设施优化。

- **架构、代码地图与避坑**：先查阅 [架构与优化历史](docs/ARCHITECTURE.md)（含模块划分、演进历史与完整已证伪方案档案），避免重复验证已淘汰思路。
- **构建、调优与验证**：Linux / Windows MinGW / WASM 构建方式见 [构建与运行](docs/BUILD.md)，优化方向、SPRT/SPSA 验证、裁决规则与提交规范见 [调优与验证指南](docs/TUNING_GUIDE.md)，多机评测见 [分布式集群指南](docs/CLUSTER.md)。
- **Coding Agent 入口**：直接遵循 [AGENTS.md](AGENTS.md)，可通过零依赖 CLI [scripts/momoku_tune.py](scripts/momoku_tune.py) 完成端到端编译、基准、SPRT 对局、审计与 PR 报告生成。
- **交流与反馈**：欢迎加入 QQ 交流群 **`873375521`**（对弈交流、问题反馈与开发讨论），或提交 GitHub Issue / PR。

## 开源协议与致谢

Momoku 以 [GPL-3.0-only](LICENSE) 发布（二次分发二进制或衍生版本时请遵循协议提供源码并保留版权与许可声明）。搜索与调优借鉴了 [Stockfish](https://github.com/official-stockfish/Stockfish)，NNUE 推理移植自 [Rapfi](https://github.com/dhbloo/rapfi)。
