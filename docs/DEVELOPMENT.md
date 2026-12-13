# 开发说明

> 引擎各组件的详细机制、代码位置、关键设计取舍、历史优化与已证伪方案档案见 [架构与优化历史](ARCHITECTURE.md)。

## 代码结构

- `src/position.*`：棋盘状态、落子/悔棋、Zobrist key、列位棋盘候选点 `candCol[16]`、单线模式及增量统计。
- `src/eval.*`：16 单线棋型、3876 维无序 CombIndex 及独立 value/policy 权重表。
- `src/nnue.*`：线程级双视角 NNUE 求值器、增量前缀同步与大页分配策略。
- `src/nnue/`：移植并重构自 [Rapfi 1387d11](https://github.com/dhbloo/rapfi/tree/1387d11312190ec66665d361ff07a7c70221b78a/Rapfi/eval) 的 Mix9SVQ 推理。前端 `weights.cpp` / `weight_stream.*` / `nnue_accumulator.*` / `network.*` 与平台完全无关；算子契约定义在 `backend.h`，各架构原生零 SIMDe 算子后端独立维护在 `backends/backend_{scalar,sse41,avx2,avx512,neon,wasm}.cpp`（按构建目标仅编译单一后端，跨后端逐比特一致）。LZ4 来自同一上游版本，许可证随源码保留。
- `src/search_params.h`：集中式可调参数定义与反射元数据（零热路径 map 查找）。
- `src/move.*` / `src/history.h`：强制手（含 `b4Pos` 反防的精确 T4H3 防守）、SoA `MovePicker`、候选点生成、主历史/1-2 ply 连续历史/反手/Policy/NNUE Policy 排序。
- `src/search.*` / `src/time_management.*` / `src/opening.h`：迭代加深、Aspiration、PVS/剪枝/SE/Policy-LMR、`qsearch`、动态时间管理、`singleForcedMove`/`singularRoot` 提前停机、Swap1 与边缘开局扩框、MultiPV。
- `src/threads.*` / `src/tt.*` / `src/engine.*` / `src/protocol/{uci.cpp,wasm_entry.cpp}`：Lazy SMP 线程池、无锁原子 64B 5-slot TT、门面、UCI 命令行（含内置 `bench`）与 WebAssembly 入口。
- `web/`：浏览器端 WebAssembly 多线程分析与对弈计算器（支持 SIMD128 / Relaxed SIMD 与 6 路并发 Range 权重加载）。
- `scripts/momoku_tune.py` / `scripts/momoku_cluster.py`：本地验证/SPRT/SPSA/审计 CLI 与跨平台分布式评测集群。

## 提交规范

- `[perf]`：非功能性性能优化（必须保持 `bench` 节点数与签名完全一致，且 `bench-ab` 显著提速）；
- `[tune]`：参数或权重调优（须通过 STC → 留出 LTC Pentanomial SPRT）；
- `[feature]`：新搜索机制/剪枝策略/协议能力（须通过 STC → 留出 LTC Pentanomial SPRT）；
- `[refactor]`：代码简化/重构（须通过 `simplify` 非退化 SPRT 或零功能变更校验）；
- `[bugfix]`：正确性/稳定性修复（须附回归测试）。

普通 PR 严禁修改 `VERSION`（版本号由维护者发版时统一通过 `scripts/bump-version-and-build.ps1` 递增）。

## 开源协议与致谢

- Momoku 基于 **GNU General Public License v3.0（GPL-3.0-only）** 开源，完整协议条款见 [LICENSE](../LICENSE)。
- 与 [Stockfish](https://github.com/official-stockfish/Stockfish) 及 [Rapfi](https://github.com/dhbloo/rapfi) 采用一致的 GPL-3.0 协议：
  - 致谢 **Stockfish** 提供的搜索架构灵感及 Fishtest Pentanomial SPRT / SPSA 统计验证范式；
  - 致谢 **Rapfi** 提供的 Mix9SVQ NNUE 评估网络与五子棋评估生态。
- 二次分发本项目的二进制或衍生修改版本时，请遵守 GPL-3.0 协议，提供相应源码并保留原有版权与许可声明。
