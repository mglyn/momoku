# 构建与运行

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

### 可选的 256 位 VNNI 构建

支持 AVX-VNNI 的 CPU 可以选择 `AVX2VNNI`；还支持 AVX-VNNI-INT8 的 CPU
可以选择 `AVX2VNNIINT8`，直接执行有符号 8 位点积。这两种构建也要求 AVX2 和 FMA，
不要求 AVX512。普通 AVX2 CPU 不能运行这些专用版本，默认 AVX2 预设保持原有要求。
它们使用 GCC/Clang 的 GNU 命令行，编译器必须支持对应的 `-mavxvnni` /
`-mavxvnniint8` 选项；不支持 MSVC 命令行。Windows 可使用 MinGW GCC 和 Ninja。

```bash
# 先确认目标 CPU 支持 AVX-VNNI-INT8；也可把后缀改为 avx2vnni。
cmake --preset linux-nnue-avx2vnniint8
cmake --build --preset linux-nnue-avx2vnniint8-build --parallel 2
ctest --test-dir build/cmake/linux-nnue-avx2vnniint8 --parallel 1 --output-on-failure
```

可执行文件位于 `build/nnue/AVX2VNNIINT8/release/`（另一个版本为 `AVX2VNNI`）。
`uci` 的 `nnue_isa` 和 benchmark 输出会明确显示采用的指令集。
跨指令集的性能 PR 检查需显式传入 `--isa-comparison AVX2 AVX2VNNIINT8`。
固定节点数/搜索签名应一致；速度提升对应的 Elo 变化要另外用相同计时规则的换色对弈测量。

## 启动引擎

在仓库根目录运行编译出的引擎。例如，Linux 的 AVX2 Release 构建可用以下命令启动。输入 `uci` 并回车，引擎会列出支持的选项并返回 `uciok`。

```bash
./build/nnue/AVX2/release/momok_0.0.9_nnue_release
```

加载 NNUE 权重、摆局和搜索的命令见[引擎协议](PROTOCOL.md)。
