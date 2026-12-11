# NNUE 使用与性能优化指南

Momoku 内置移植自 [Rapfi](https://github.com/dhbloo/rapfi) 的 **Mix9SVQ**（15×15 无禁手五子棋）双头 NNUE 推理引擎，同时提供局面价值评估（Value Head）与候选点先验排序（Policy Head）。本文档涵盖 NNUE 的构建、运行配置、Linux 透明大页内存控制、核心推理优化架构以及性能剖析与验证规范。

---

## 一、快速上手与构建预设

所有 CMake 预设均默认静态编译并链接 NNUE，不再区分“NNUE 构建”与“非 NNUE 构建”；引擎启动后未加载权重或设置 `NNUEFile` 为 `<internal>` 时自动使用经典棋型评估。

### 1. 选择指令集预设（`MOMOKU_NNUE_ISA`）

NNUE 采用按 ISA 独立的算子后端架构：CMake 按 `MOMOKU_NNUE_ISA` 仅编译单一原生后端文件（零 SIMDe 依赖），编译期由 [cmake/nnue_isa_probe.cpp](../cmake/nnue_isa_probe.cpp) 与各后端头部 `#error` 守卫校验原生指令集宏，避免静默退回标量/软件模拟。所有后端对 Value Head 与 Policy Head 保持 **0 ULP 逐比特一致**。

| `MOMOKU_NNUE_ISA` | 后端文件 | Linux / Windows 预设 | 核心点积指令 / 特性 | 适用平台 |
|---|---|---|---|---|
| `SSE` | `backend_sse41.cpp` | `linux-release` / `release` | SSE4.1 (`pmaddubsw` + `pmaddwd`) | 通用 x86-64 分发默认 |
| `AVX2` | `backend_avx2.cpp` | `linux-nnue-avx2` / `nnue-avx2` | AVX2 + FMA、零 permute `crelu`/`dot2` | 2013 年后的主流 x86-64 CPU |
| `AVX2VNNI` | `backend_avx2.cpp` | `linux-nnue-avx2vnni` / `native` | 256-bit AVX-VNNI (`vpdpbusd`) + prebias | Intel Alder/Raptor/Arrow Lake、AMD Zen 5 |
| `AVX2VNNIINT8` | `backend_avx2.cpp` | `linux-nnue-avx2vnniint8` / `native` | 256-bit 有符号 8-bit 点积 (`vpdpbssd`) | Intel Arrow Lake 等支持 AVX-VNNI-INT8 的 CPU |
| `AVX512` | `backend_avx512.cpp` | `linux-nnue-avx512` / `native` | AVX-512 F/BW/DQ、融合 `starBlockFused`、16-ZMM 常驻 Policy | 无 VNNI 的 AVX-512 CPU |
| `AVX512VNNI` | `backend_avx512.cpp` | `linux-nnue-avx512vnni` / `native` | 512-bit AVX-512 VNNI (`vpdpbusd`) + VL | Intel Xeon Ice/Sapphire/Granite Rapids、AMD Zen 4/5 |
| `NEON` / `NEON_DOTPROD` | `backend_neon.cpp` | `-DMOMOKU_NNUE_ISA=NEON[_DOTPROD]` | ARM64 32 寄存器、4-way 批处理、原生有符号 `vdotq_s32` | Apple Silicon / ARM64 服务器 |
| `WASM_SIMD` / `WASM_SIMD_RELAXED` | `backend_wasm.cpp` | Emscripten 默认 / `-DMOMOKU_NNUE_ISA=...` | WebAssembly SIMD128（可选 Relaxed SIMD `u7×i8`） | 浏览器 / Wasmtime / Node.js |
| `SCALAR` / `WASM_SCALAR` | `backend_scalar.cpp` | `-DMOMOKU_NNUE_ISA=SCALAR` | 纯 C++20 参考实现与跨后端单测 Oracle | 无 SIMD 环境 / 跨后端真值对照 |
| `native` | 自动选择 | `linux-native` / `native` | 按当前宿主机（x86-64 / ARM64 / Emscripten）自动探测最高可用后端 | 仅限本机自用，切勿对外分发 |

> Windows 统一使用 MinGW-w64 GCC + Ninja（详见 [构建与运行](BUILD.md)），切勿在 Windows 上使用 `linux-*` 预设。

### 2. 运行期加载权重

通过 UCI `setoption` 动态加载本地 Mix9SVQ 权重（仓库不内置也不自动下载权重）：

```text
uci
setoption name NNUEFile value /path/to/mix9svqfreestyle_bsmix.bin.lz4
isready
bench 12
```

- 回退经典棋型评估：`setoption name NNUEFile value <internal>`（或 `default`）。
- 切换权重会自动清空置换表与搜索历史，并递增内部 `generation` 使各工作线程按需重建评估器。
- 使用 `scripts/momoku_tune.py` 的 `verify` / `match` / `spsa` / `review-pr` 时，可设置环境变量 `MOMOKU_NNUE_WEIGHT=/path/to/mix9svqfreestyle_bsmix.bin.lz4` 省去重复传 `--nnue`；注意 **`bench` 与 `bench-ab` 不会自动读取该环境变量**，必须显式传入 `--nnue "$MOMOKU_NNUE_WEIGHT"`（否则测到的是经典评估）。

---

## 二、Linux 透明大页（`NNUEHugePages`）与内存管理

NNUE 运行时包含两类大块内存：

1. **共享权重 `Weight`**（全进程共享，约 18 MiB）：包含单线映射表 `mapping`、卷积权重与 Value/Policy MLP 权重；
2. **每线程评估器 `Evaluator`**（`thread_local`，对象大小 `sizeof(Evaluator)` 约 6.47 MiB；走 Linux 大页路径时按 2 MiB 向上取整申请 **8 MiB**）：包含黑白双视角 `Accumulator` 状态栈与持久化 `deltaConv` 缓冲。

在 Linux 下，通过 `posix_memalign` 按 2 MiB 对齐并调用 `madvise(..., MADV_HUGEPAGE)` 可显著降低 dTLB 缺失；但在多线程高并发（如 `Threads=16`）场景下，如果每个线程的 `Evaluator` 都强制按 2 MiB 向上对齐并申请 THP，会导致实际常驻内存（RSS）膨胀。

因此引擎提供 UCI 选项 **`NNUEHugePages`**（`auto` / `on` / `off`，默认 **`auto`**）：

| `NNUEHugePages` | 共享 `Weight` THP | 每线程 `Evaluator` THP | 适用场景 |
|---|---|---|---|
| **`auto`（默认）** | 启用 | 仅在 `Threads <= 1` 时启用；`Threads > 1` 自动关闭 | 兼顾单线程（Fishtest / 常规单核对局）吞吐与多线程 RSS 控制 |
| `on` | 启用 | 全部线程强制启用 | 内存充足、追求多线程极限吞吐的专用机器 |
| `off` | 不主动请求 | 不主动请求 | 严格限制内存占用或避免主动触发 THP（若系统策略为 `always`，实际页大小仍由内核决定） |

### Linux THP 实测 RSS 对比（`Hash=16 MiB`, `depth 10`, `AVX512VNNI`）

在 Linux `transparent_hugepage/enabled = [madvise]` 环境下实测（AMD Ryzen AI 9 H 365 / WSL2）：

| 配置 | `Threads=1` `VmRSS` / `AnonHugePages` | `Threads=16` `VmRSS` / `AnonHugePages` |
|---|---|---|
| `master`（无大页） | 39.27 MiB / 16.00 MiB | 54.34 MiB / 16.00 MiB |
| `NNUEHugePages=auto`（默认） | 46.67 MiB / 42.00 MiB | **53.45–54.28 MiB** / 34.00 MiB |
| `NNUEHugePages=off` | 39.42 MiB / 16.00 MiB | **53.71 MiB** / 16.00 MiB |
| `NNUEHugePages=on` | 46.93 MiB / 42.00 MiB | 172.61 MiB / 162.00 MiB |

- **实现细节**：
  - `src/nnue.cpp` 仅持有 `std::shared_ptr<const Weight> activeWeight` 保活共享权重，不再额外分配闲置的 `Evaluator` 实例；
  - 切换 `NNUEHugePages` 时直接基于内存中已加载的权重克隆新分配，不重新读取磁盘路径，避免文件移动/删除导致运行中断；
  - 释放大页内存前执行 `madvise(..., MADV_NOHUGEPAGE)`，避免 glibc 复用 VMA 时残留大页标记，保证先设 `NNUEFile` 再设 `Threads=16` 与反序设置具有一致的低 RSS；
  - ASan 构建下自动禁用 `madvise` 大页路径，Windows / macOS 下该选项安全生效但无 `madvise` 调用。
- 复现上表的 RSS 数据前，请确认 `/sys/kernel/mm/transparent_hugepage/enabled` 的输出包含字面量 **`[madvise]`**（方括号标出当前生效策略，例如 `always [madvise] never`；即使系统当前选中 `[never]`，输出文本中依然会出现无方括号的 `madvise`）。

---

## 三、搜索交互参数

NNUE 与搜索树的交互由 [src/search_params.h](../src/search_params.h) 统一管理，可通过 `tuneparams` 查看并用 `setoption` 调整：

| 参数 | 作用说明 |
|---|---|
| `NNUEValueScale` | NNUE Value Head 输出分值缩放比例（相对剪枝阈值与 Aspiration 窗口） |
| `NNUEPruning` | `0` 默认 / `1` 保守放宽 / `2` 关闭 NNUE 下前向剪枝 |
| `NNUERazorScale` / `NNUEFutilityScale` / `NNUEMoveCountScale` | NNUE 启用时的 Razoring、Futility 与 LMP 缩放系数 |
| `NNUEPolicyWeight` | NNUE Policy Head 在 `MovePicker` 中的排序权重（当前默认 `50`，同时驱动 Policy-LMR） |
| `NNUEPolicyMinDepth` | 触发 NNUE Policy Head 的最低剩余深度（当前默认 `1` 全深度启用；实测提高至 `3` 会因浅层 LMP 失准损失 `-30.6 Elo`） |

搜索层调参原则与 SPSA 流程见 [调优指南](TUNING_GUIDE.md)。

---

## 四、代码地图与核心推理优化架构

### 1. 代码模块布局

```text
src/nnue.h, src/nnue.cpp              # 线程级 Evaluator、双视角增量前缀同步、activeWeight 与大页策略
src/nnue/backend.h                    # 平台无关 6 算子契约、15×15 几何表与跨架构共享数据结构
src/nnue/network.h, network.cpp       # 权重结构、Value/Policy 入口转发、LargePageDeleter（零 SIMD 宏）
src/nnue/weights.cpp                  # 权重流式加载、弱引用缓存与 backend::preprocessWeights 调用
src/nnue/weight_stream.h/.cpp         # 流式 LZ4 帧解压（消除 ~13 MiB 加载峰值内存）
src/nnue/nnue_accumulator.h/.cpp      # 四方向单线编码、射线状态收集与算子调度（零 SIMD 宏）
src/nnue/backends/backend_scalar.cpp  # 纯 C++20 参考后端 + 跨后端单测 Oracle
src/nnue/backends/backend_sse41.cpp   # x86-64 原生 SSSE3/SSE4.1 后端（128-bit XMM）
src/nnue/backends/backend_avx2.cpp    # x86-64 原生 AVX2/FMA/AVX-VNNI/AVX-VNNI-INT8 后端（256-bit YMM）
src/nnue/backends/backend_avx512.cpp  # x86-64 原生 AVX-512 F/BW/DQ/VNNI/VL 后端（512-bit ZMM）
src/nnue/backends/backend_neon.cpp    # ARM64 原生 NEON (+ DotProd) 后端（32×128-bit）
src/nnue/backends/backend_wasm.cpp    # WebAssembly 原生 SIMD128 (+ Relaxed SIMD) 后端
```

### 2. 已落地的核心性能优化机制

Momoku 的 NNUE 推理链路经过系列严格 NFC（`bench` 节点数与签名逐比特一致）优化，涵盖内存、累加器与 SIMD 微架构三个层面：

1. **加载期权重预处理与符号偏置折叠**（`weights.cpp` / `backends/backend_*.cpp`）：
   - 各后端在 `preprocessWeights()` 中独立完成适配本架构微内核的权重布局变换：AVX2/AVX-512 将 `crelu`/`dot2` 零 permute 重排与动态 Policy 打包重排直接预折叠进权重（彻底消除推理期 `vpermq`/`vpermd`）；
   - 在 `AVX512VNNI` / `AVX2VNNI` 上将无符号输入与有符号权重的 `XOR 0x80` 偏移量预折叠进 `bias`，使核心乘加循环直接用单条 `vpdpbusd` 完成 4 组 8-bit 乘加；`AVX2VNNIINT8` 使用 `vpdpbssd`，`NEON_DOTPROD` 使用原生有符号 `vdotq_s32`。
2. **Linux 透明大页与单线表预取**（`network.h` / `nnue_accumulator.cpp`）：
   - 对共享 `Weight`（及单线程 `Evaluator`）使用 2 MiB 对齐 + `MADV_HUGEPAGE` 降低 dTLB 缺失；
   - 在 `Accumulator::move` 更新单线特征前预取 `mapping_index` 对应的权重缓存行，掩盖随机查表延迟。
3. **四射线距离交错更新与 SIMD `valueSum` 复制**（`nnue_accumulator.cpp` / `backends/backend_*.cpp`）：
   - 落子时影响 4 条方向（横、竖、主/副对角线）上距离 1–5 的共至多 40 个单线格；将循环改为按距离外层、四方向内层交错更新，减少相邻两次更新的 3×3 `deltaConv` 感受野与 5×5 `valueSum` 桶重叠（在所有可达更新对中，连续更新发生 3×3 重叠的对数由 5,707 降至 2,669 / 6,295），缓解乱序执行中的 Store-to-Load Forwarding 阻塞；
   - 版本栈推进时的 `valueSum` 快照改用显式 SIMD 向量复制。
4. **5×5 分组寄存器化 `commit + valueSum`、持久化 `deltaConv` 与按需 `global` 聚合**（`backend.h` / `backends/backend_*.cpp`）：
   - 将 15×15 棋盘划分为 3×3 共 9 个 5×5 空间块，按 `TouchedGroupMasks` 在向量寄存器内直接累加 `deltaConv` 并同步更新对应 `valueSum` 桶；
   - `deltaConv` 作为 `Accumulator` 持久化成员在读后原地清零，省去每次 `move` 的全盘 `memset`；
   - `global` 9 组汇总延迟至 `evalValueHead` / `evalPolicyHead` 时按需归约，不在高频 `move/undo` 路径重复维护。
5. **按后端定制的 `linearBatch`、`starBlock` 与 Policy Head 微内核**（`backends/backend_*.cpp`）：
   - 每个 ISA 后端按真实物理寄存器数与指令吞吐独立设计分块策略：`AVX-512` 使用 16-ZMM 融合 `starBlockFused` 与 2-tile (`16+17`) 寄存器常驻 Policy Head + 4-way 转置归约；`AVX2VNNI` / `NEON` 采用 4-way `starBlock4` 与 4-way Policy；非 VNNI `AVX2` 与 `WASM_SIMD` 采用 2-way `starBlock4`；`SSE4.1` 保持单路 `starBlock` + 2-way Policy 避免寄存器溢出；
   - 所有后端对 16 通道 Policy 浮点和采用完全一致的 IEEE-754 归约树并启用 `-ffp-contract=off`，保证 `SCALAR` / `SSE4.1` / `AVX2*` / `AVX512*` / `NEON` / `WASM_SIMD` 输出逐比特相同。
6. **GCC 原生 32-bit 向量累加器 `AccOp`**（`backends/backend_{sse41,avx2,avx512}.cpp`）：
   - GCC 默认将 `__m512i`/`__m256i`/`__m128i` 视为 64-bit 向量模式（`V8DI`/`V4DI`/`V2DI`），在 `vpdpbusd`、`vpmaddwd` 与 `vpaddd` 交替出现时容易触发大量模式转换拷贝与栈溢出；
   - 在 GCC 下引入原生 32-bit `vector_size` 累加器类型：VNNI 路径使用有符号 `int32_t` 向量，非 VNNI x86（`AVX2`/`SSE4.1`/`AVX512`）路径使用无符号 `uint32_t` 向量（避免 `-fsanitize=undefined` 下 32-bit 有符号回绕误报），反汇编验证可将热循环内 14–30 条多余寄存器拷贝与 2 处栈溢出彻底清零。

### 3. 实测性能参考

以下为上述优化栈（相对 `master` `b53088c`，全部保持 `bench --depth 20` 节点数 `489174` 与签名 `0x2f5c50ea7e50b2b4` 严格一致）在不同平台上的 9 轮配对 `bench-ab` 中位 NPS 增益参考：

| 平台与编译器 | `AVX512VNNI` | `AVX2VNNI` | `AVX2VNNIINT8` | `AVX2` | `SSE4.1` |
|---|---|---|---|---|---|
| Intel Xeon 6982P-C（Linux, GCC 13） | `+12.46%` | `+14.62%` | — | `+7.63%` | `+5.75%` |
| Intel Core Ultra 7 270K Plus（WSL2, GCC 15.2） | — | `+12.78%` | `+9.32%` | `+9.70%` | `+6.06%` |
| AMD Ryzen AI 9 H 365（WSL2, GCC 13.3） | `+9.72%` | — | — | — | — |

---

## 五、性能验证、剖析方法与避坑记录

### 1. 标准验证与剖析命令

任何 NNUE `[perf]` 改动都必须满足 **零功能变更（NFC）** 且通过 ASan/UBSan 与成对测速门禁：

```bash
export MOMOKU_NNUE_WEIGHT=/path/to/mix9svqfreestyle_bsmix.bin.lz4

# 1. 在干净基线 worktree 上构建并生成 base verify 报告
git worktree add /tmp/momoku-base origin/master
python3 scripts/momoku_tune.py verify --worktree /tmp/momoku-base --preset linux-nnue-avx2 --output /tmp/base-verify.json

# 2. 候选分支构建 + 全量单测 + 协议测试 + ASan/UBSan
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/cand-verify.json

# 3. 绑核交替成对测速（9 轮，要求 non_functional_identical == true 且中位增益 >= +1.5%）
python3 scripts/momoku_tune.py bench-ab \
  --base /tmp/momoku-base/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release \
  --nnue "$MOMOKU_NNUE_WEIGHT" \
  --rounds 9 --depth 20 --cpu 0 --output /tmp/bench_ab.json

# 4. PR 门禁检查
python3 scripts/momoku_tune.py pr-check \
  --base-ref origin/master \
  --base-verify-report /tmp/base-verify.json \
  --verify-report /tmp/cand-verify.json \
  --bench-ab-report /tmp/bench_ab.json
```

Linux 下定位 NNUE 热点指令与寄存器溢出建议使用 `perf` + 反汇编交叉验证：

```bash
perf record -F 999 --call-graph dwarf -- \
  ./build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release bench 18 "$MOMOKU_NNUE_WEIGHT"
perf report --no-children --stdio | head -n 40
objdump -d -C ./build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release | grep -A 80 "linearBatch"
```

### 2. 已实测排除的负优化方向（请勿重复尝试）

以下方向均已在多 ISA 环境下实测验证为负收益或低于单 PR `+1.5%` 门槛，记录于此供后续优化参考（搜索层完整避坑清单见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [bench/experiments.md](../bench/experiments.md)）：

- **NNZ 4 字节零块跳过（`value_l1`/`l2`/`policy_l2`）与 `oldCb == newCb` 射线跳过**：实测 Mix9SVQ 激活值中全零 4B 块仅占 5%–9.9%，且落子后单线编码命中 `oldCb == newCb` 比例为 0.0%，分支开销直接抵消计算节省。
- **非 VNNI `AVX2` / `SSE4.1` 启用 4-way `starBlock4`**：受限于 16 个 XMM/YMM 寄存器与非 VNNI 乘加中间临时量，4-way 会触发严重栈溢出，实测 `AVX2 -4.68%`、`SSE4.1 -8.43%`（因此 `AVX2` 仅保留 2-way、`SSE4.1` 保持单路）。
- **`commit` 引入 `cellsBuf[25]` 二次收集 + `mapSum` 4-ahead 预取**：额外缓冲读写和预取指令增加前端压力，实测 `AVX512VNNI -1.12%`。
- **25-bit `groupMask` 扁平化 `commit` 循环**：增加掩码位扫描分支与寻址复杂度，实测 `AVX2 -0.76%`、`SSE4.1 -1.32%`。
- **`evaluatePolicy` 局部小改（LUT + `MaxAccRegs=24` + `batch8/2` + `_MM_TRANSPOSE4_PS`）**：在默认配置（`NNUEPolicyMinDepth = 1`）的 `bench 20` 实测中，`evaluatePolicy` 仅在展开候选着法的内部节点调用，整体耗时占比仍显著低于高频的增量累加器与 `evaluateValue`，全套叠加仅 `+0.63%–+1.08%`，未达到单 PR `+1.5%` 门槛且增加维护复杂度。
