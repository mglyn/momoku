# 构建与运行

### Linux / macOS（Ninja + GCC/Clang）

```bash
# 推荐：Rapfi Mix9SVQ NNUE (AVX2 + LTO)
cmake --preset linux-nnue-avx2
cmake --build --preset linux-nnue-avx2-build -j
ctest --test-dir build/cmake/linux-nnue-avx2 --output-on-failure

# 默认 SSE4.1 NNUE 构建
cmake --preset linux-release
cmake --build --preset linux-release-build -j
ctest --test-dir build/cmake/linux-release --output-on-failure

# Sanitizer (ASan + UBSan)
cmake --preset linux-asan
cmake --build --preset linux-asan-build -j
ctest --test-dir build/cmake/linux-asan --output-on-failure
```

### Windows（MinGW-w64 GCC + Ninja）

Windows 的 Release、Debug、native 和 benchmark 构建统一使用 MinGW-w64 GCC，不再维护 MSVC 构建或 CI。
安装 CMake、Ninja 和
[MinGW-w64 GCC 15.2](https://github.com/niXman/mingw-builds-binaries/releases/tag/15.2.0-rt_v13-rev0)，
将工具的 `bin` 目录加入 `PATH`。本机验证和 CI 使用 `x86_64 / win32 / seh / ucrt` 版本。
Windows 构建只支持 64 位目标；误选 i686 工具链或使用 `-m32` 会在配置阶段报错。
CMake/Ninja 也可通过 `python -m pip install cmake==3.31.6 ninja==1.13.0` 安装，需将 Python Scripts 目录加入 `PATH`。
无需安装 Visual Studio。

```powershell
# 本机高性能构建：自动选择 NNUE 指令集，开启 LTO
cmake --preset native
cmake --build --preset native-build --parallel 4
ctest --test-dir build/cmake/native --output-on-failure
& (Get-Content build/cmake/native/engine-path-Release.txt).Trim()

# 便携 SSE4.1 发布与 Debug
cmake --preset release
cmake --build --preset release-build --parallel 4
cmake --preset debug
cmake --build --preset debug-build --parallel 4

# 固定 AVX2/FMA
cmake --preset nnue-avx2
cmake --build --preset nnue-avx2-build --parallel 4
```

升级已有工作区时，如果 `build/cmake/<预设>` 曾使用 Visual Studio 生成器，
先执行一次 `cmake --fresh --preset <预设>`，重建 CMake 缓存后再使用上述命令。
`release` / `debug` 等原有预设名和 `scripts/bump-version-and-build.ps1` 发布入口保持一致，编译器改为 GCC。
benchmark 脚本从 CMake 生成的路径文件读取 exe，兼容 Ninja 的单配置输出布局。

Windows 预设静态链接 GCC 运行库，生成原生 exe，无需 WSL 或额外的 MinGW DLL。
`native` 仅适合本机或指令集兼容的机器；对外分发使用明确声明指令要求的固定 ISA 构建。

同一源码、相同 AVX512VNNI 的本机 Windows 对比中，GCC 比 MSVC 的配对 NPS 中位数高 **34.22%**。
AVX2 为 +2.69%、SSE4.1 为 −1.36%，后两组波动较大，不能宣称所有 ISA 都更快。
完整条件和逐对数据见[编译器对比报告](benchmarks/windows-mingw.md)。

常规 CI 自动验证 Linux GCC/Clang、Sanitizer 和 Windows GCC Release、native、Debug。
按需专项构建检查由独立 PR 标签触发（`NNUE` 标签不再触发 CI），分别配置在 `.github/workflows/nnue.yml`、`.github/workflows/neon.yml` 与 `.github/workflows/wasm.yml`：

- 添加 **`AVX`** 标签后运行 x86 NNUE CI（`.github/workflows/nnue.yml`）：Linux AVX2 / AVX2VNNI / AVX2VNNIINT8 / AVX512 / AVX512VNNI 矩阵与 Windows INT8 编译检查。
- 添加 **`NEON`** 标签后运行 ARM64 NEON CI（`.github/workflows/neon.yml`）：在 `ubuntu-24.04-arm` 上构建并按 CPU 特性测试 `NEON` / `NEON_DOTPROD` / `NEON_I8MM`、Clang 原生/I8MM 编译与 ARM64 `tests/build_contract.py`，并在 `macos-latest`（Apple Silicon）上验证原生探测与 `NEON` 0-ULP SIMD 测试。
- 添加 **`WASM`** 标签后运行 WASM PR CI（`.github/workflows/wasm.yml`）：全部 5 个 WASM 变体的编译、Node.js SIMD 位精确测试与冒烟测试（PR 阶段不部署 Pages）。
- 保留标签时，新提交和重新打开 PR 会重新运行；标签变更也会重新判断，移除对应标签会取消未完成的专项 PR 检查并跳过新检查。
- 没有对应标签的 PR 不运行上述专项矩阵与 PR 阶段检查；合入 `master` 的 `push` 不运行 `nnue.yml` / `neon.yml`，但仍按路径自动构建并部署 WASM / Pages。
- Linux（含 ARM64）仅在 runner 支持对应指令集时实际运行原生 SIMD 测试，否则明确记录 SKIPPED；Windows INT8 仅编译。

CI 不下载 NNUE 权重，本机完整验证需使用已有权重：

```powershell
python scripts/momoku_tune.py verify --preset native --nnue C:/path/to/mix9svqfreestyle_bsmix.bin.lz4
```

所有预设都编译并静态链接 NNUE，不再提供非 NNUE 构建。默认 `release` / `debug` / `linux-release` 使用 SSE4.1；AVX2 等预设只选择推理指令集。权重在运行时加载：未加载权重或设置 `NNUEFile` 为 `<internal>` 时使用经典棋型评估，无需重新编译。

`MOMOKU_NNUE_ISA` 支持 x86-64 原生后端 `SSE`（SSE4.1）、`AVX2`（含 FMA）、`AVX2VNNI`、`AVX2VNNIINT8`、`AVX512`（F/BW/DQ）与 `AVX512VNNI`（另需 VL 和 VNNI，Linux 构建预设为 `linux-nnue-avx512vnni`），ARM64 原生后端 `NEON`、`NEON_DOTPROD`（`+dotprod`）与 `NEON_I8MM`（`+dotprod+i8mm`，Linux 构建预设为 `linux-nnue-neon` / `linux-nnue-neon-dotprod` / `linux-nnue-neon-i8mm`），WebAssembly 后端 `WASM_SIMD` / `WASM_SIMD_RELAXED`，以及纯 C++20 参考后端 `SCALAR`。每个后端直接调用目标平台的原生指令集头文件（零 SIMDe 依赖），编译期校验原生指令集宏防止静默退回软件模拟。推理源码随仓库构建。配置前设置环境变量 `MOMOKU_NNUE_WEIGHT` 指向本地权重，即可启用 NNUE 回归测试。

权重测试路径也可通过 `-DMOMOKU_NNUE_TEST_WEIGHT=/path/to/weight` 指定。留空允许无权重构建；显式指定不存在的路径或目录会在配置阶段报错。重新配置已有构建目录时，可传 `-DMOMOKU_NNUE_TEST_WEIGHT=` 清除缓存中的权重路径。

每个构建目录独占其 `bin/<configuration>/` 产物，避免不同预设、编译器或 native/LTO 设置互相覆盖。脚本应读取该目录的 `engine-path-Release.txt`（Debug 对应 `engine-path-Debug.txt`）定位引擎；旧的 `build/nnue/` 产物不会更新，不应再用于发布或测试。

### 可选的 256 位 VNNI 构建

支持 AVX-VNNI 的 CPU 可以选择 `AVX2VNNI`；还支持 AVX-VNNI-INT8 的 CPU
可以选择 `AVX2VNNIINT8`，直接执行有符号 8 位点积。这两种构建也要求 AVX2 和 FMA，
不要求 AVX512。普通 AVX2 CPU 不能运行这些专用版本，默认 AVX2 预设保持原有要求。
它们使用 GCC/Clang 的 GNU 命令行，编译器必须支持对应的 `-mavxvnni` /
`-mavxvnniint8` 选项。Windows 使用 MinGW-w64 GCC 和 Ninja。

Linux：

```bash
# 先确认目标 CPU 支持 AVX-VNNI-INT8；也可把后缀改为 avx2vnni。
cmake --preset linux-nnue-avx2vnniint8
cmake --build --preset linux-nnue-avx2vnniint8-build --parallel 2
ctest --test-dir build/cmake/linux-nnue-avx2vnniint8 --parallel 1 --output-on-failure
```

从对应预设的路径文件读取可执行文件，避免使用旧构建产物：

```bash
"$(cat build/cmake/linux-nnue-avx2vnniint8/engine-path-Release.txt)"
```

Windows PowerShell（与专项 CI 使用同一预设，保留 GCC 运行库静态链接）：

```powershell
# 只编译，不执行 INT8 指令。
cmake --preset native -B build/cmake/mingw-int8 -DMOMOKU_NNUE_ISA=AVX2VNNIINT8
cmake --build build/cmake/mingw-int8 --parallel 2

# 仅在目标 CPU 支持 AVX-VNNI-INT8 时运行：
ctest --test-dir build/cmake/mingw-int8 --parallel 1 --output-on-failure
& (Get-Content build/cmake/mingw-int8/engine-path-Release.txt).Trim()
```

普通 AVX-VNNI 使用 `-DMOMOKU_NNUE_ISA=AVX2VNNI`，并将以上各处目录统一改为
`build/cmake/mingw-vnni`。Windows 不应使用 `linux-*` 预设，它们不包含 Windows 的静态运行库设置。

`uci` 的 `nnue_isa` 和 benchmark 输出会明确显示采用的指令集。
跨指令集的性能 PR 检查需显式传入 `--isa-comparison AVX2 AVX2VNNIINT8`。
固定节点数/搜索签名应一致；速度提升对应的 Elo 变化要另外用相同计时规则的换色对弈测量。

### 本机自动选择架构

本机使用推荐 `linux-native`（Linux GCC/Clang + Ninja）或 `native`（Windows MinGW-w64 GCC）预设：

```bash
cmake --preset linux-native
cmake --build --preset linux-native-build --parallel 4
ctest --test-dir build/cmake/linux-native --output-on-failure
"$(cat build/cmake/linux-native/engine-path-Release.txt)"
```

Windows 对应 `cmake --preset native`、`cmake --build --preset native-build`，
测试使用 `ctest --test-dir build/cmake/native --output-on-failure`。

采用 [Stockfish 的构建时架构选择方式](https://github.com/official-stockfish/Stockfish/blob/master/scripts/get_native_properties.sh)：
按优先表选择 CPU、操作系统和编译器共同支持的第一个档位：

- x86-64：`AVX512VNNI → AVX512 → AVX2VNNIINT8 → AVX2VNNI → AVX2 → SSE`
- ARM64：`NEON_I8MM → NEON_DOTPROD → NEON`

表位于 `cmake/NNUEArchitectures.cmake`，统一维护各档位的 CPU 要求、内核宏和编译选项。
配置时的特征探测程序在 x86-64 上检查 CPUID/XCR0，在 ARM64 上检查 Linux `getauxval(AT_HWCAP/AT_HWCAP2)` 或 macOS `sysctlbyname("hw.optional.arm.FEAT_*")`，确保操作系统与硬件同时支持；编译器探测实际编译 SIMD 内建函数，
不支持某档位时向下选择。此顺序沿用 Stockfish 对现有档位的优先关系，并插入本项目的 INT8/ARM64 档位；
不是启动时测速，也不保证每台机器上绝对最快。

裸 CMake 新构建目录默认 `MOMOKU_NNUE_ISA=native`。已有 `release` / `linux-release` 等固定预设
继续显式选择 SSE4.1，适合按声明的 CPU 要求分发。自动构建仅适用于本机或具有相同指令支持的机器，
不生成多架构通用二进制。运行期间没有新增 ISA 分派开销。
`MOMOKU_ENABLE_NATIVE` 仍独立控制搜索核心的编译优化；选择 NNUE 的 `native` 不会自动打开它。
benchmark 的 native 预设使用 `-march=native` 优化搜索核心，仅供本机使用。

手动覆盖使用 `-DMOMOKU_NNUE_ISA=AVX2` 等已有档位，交叉编译必须显式指定。
配置输出显示请求与实际档位；`CMakeCache.txt` 中 `MOMOKU_NNUE_ISA` 保留请求，
`MOMOKU_NNUE_RESOLVED_ISA` 记录实际选择，验证脚本和带权重 CTest 使用实际档位。

## 启动引擎

在仓库根目录运行编译出的引擎。例如，Linux 的 AVX2 Release 构建可用以下命令启动。输入 `uci` 并回车，引擎会列出支持的选项并返回 `uciok`。

```bash
"$(cat build/cmake/linux-nnue-avx2/engine-path-Release.txt)"
```

加载 NNUE 权重、摆局和搜索的命令见[引擎协议](PROTOCOL.md)。
