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

## 启动引擎

在仓库根目录运行编译出的引擎。例如，Linux 的 AVX2 Release 构建可用以下命令启动。输入 `uci` 并回车，引擎会列出支持的选项并返回 `uciok`。

```bash
./build/nnue/AVX2/release/momok_0.0.9_nnue_release
```

加载 NNUE 权重、摆局和搜索的命令见[引擎协议](PROTOCOL.md)。
