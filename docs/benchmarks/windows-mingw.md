# Windows 原生 MinGW-w64 GCC 与 MSVC 对比

同一提交：`a287e455d28084db9933a14e26a111ff3f0cc1df`。全部编译、测试和测速均使用本机 Windows，无 WSL。

- CPU：AMD Ryzen AI 9 H 365，10 核 / 20 线程，接电，保持 Windows 平衡电源方案。
- MSVC 19.44.35221.0：Release `/O2 /Ob2 /DNDEBUG`，LTO 开启。
- MinGW-w64 GCC 15.2.0：MinGW-Builds win32/seh/ucrt rt_v13 rev0，Release `-O3 -DNDEBUG`，LTO 开启，`-static` 链接运行库。
- 两边均关闭搜索核心 native 优化；每组使用相同 NNUE ISA。native 在两边均选择 AVX512VNNI。未使用 PGO。
- Windows API 绑定逻辑 CPU 4，逐一验证子进程亲和性为 `0x10`。不独占该核；仍有普通桌面活动。
- 内置 8 局面，深度 22，Threads=1，Hash=16 MiB，每组 9 对交替运行，各引擎先预热一次。
- 六种编译器/ISA 组合的带权重 CTest 均为 8/8 通过。GCC 三种构建的 exe 导入表均已检查：无 GCC/第三方运行库 DLL，仅 Windows 系统 DLL。

| ISA | MSVC NPS 中位数 | GCC NPS 中位数 | 配对提升中位数 | 配对范围 |
|---|---:|---:|---:|---:|
| AVX512VNNI (native) | 460,440 | 616,605 | +34.22% | +23.09% ～ +43.47% |
| AVX2 | 405,955 | 427,246 | +2.69% | -9.03% ～ +10.51% |
| SSE4.1 | 247,833 | 245,393 | -1.36% | -6.22% ～ +13.93% |

所有正式样本均为 **1,303,639 节点 / `0x5f5dc2c8ce78d907`**。这里衡量的是各编译器 Release 构建的实际搜索速度，不是棋力/Elo，也不把不同时间的 WSL 数据混入比较。

## 原始配对样本

| ISA | 轮次 | 顺序 | MSVC NPS | GCC NPS | 提升 |
|---|---:|---|---:|---:|---:|
| native | 1 | MSVC → GCC | 462621 | 620909 | +34.22% |
| native | 2 | GCC → MSVC | 460031 | 619619 | +34.69% |
| native | 3 | MSVC → GCC | 456435 | 592234 | +29.75% |
| native | 4 | GCC → MSVC | 462044 | 616605 | +33.45% |
| native | 5 | MSVC → GCC | 461855 | 630864 | +36.59% |
| native | 6 | GCC → MSVC | 460440 | 631844 | +37.23% |
| native | 7 | MSVC → GCC | 460630 | 601180 | +30.51% |
| native | 8 | GCC → MSVC | 412392 | 507631 | +23.09% |
| native | 9 | MSVC → GCC | 403305 | 578620 | +43.47% |
| avx2 | 1 | MSVC → GCC | 436705 | 448466 | +2.69% |
| avx2 | 2 | GCC → MSVC | 405955 | 403283 | -0.66% |
| avx2 | 3 | MSVC → GCC | 392840 | 427246 | +8.76% |
| avx2 | 4 | GCC → MSVC | 461080 | 446932 | -3.07% |
| avx2 | 5 | MSVC → GCC | 440253 | 442301 | +0.47% |
| avx2 | 6 | GCC → MSVC | 368070 | 396696 | +7.78% |
| avx2 | 7 | MSVC → GCC | 425829 | 387356 | -9.03% |
| avx2 | 8 | GCC → MSVC | 398769 | 419350 | +5.16% |
| avx2 | 9 | MSVC → GCC | 395017 | 436550 | +10.51% |
| sse | 1 | MSVC → GCC | 227678 | 231395 | +1.63% |
| sse | 2 | GCC → MSVC | 215261 | 245248 | +13.93% |
| sse | 3 | MSVC → GCC | 233954 | 245393 | +4.89% |
| sse | 4 | GCC → MSVC | 247973 | 236912 | -4.46% |
| sse | 5 | MSVC → GCC | 276020 | 258957 | -6.18% |
| sse | 6 | GCC → MSVC | 259004 | 252901 | -2.36% |
| sse | 7 | MSVC → GCC | 244666 | 268337 | +9.67% |
| sse | 8 | GCC → MSVC | 276964 | 273206 | -1.36% |
| sse | 9 | MSVC → GCC | 247833 | 232414 | -6.22% |

## 产物身份

权重 SHA256：`6bc0d1b0ff8e1d857f7f412923cd458f38f1a435087c91ae71fec3676c23ef62`。

| ISA | MSVC exe SHA256 | GCC exe SHA256 |
|---|---|---|
| native | `abb36b3d95e170354525b0a68cf9b708c82af0abe99677432957ae229a37af42` | `322967b2a735c45d20421e327eebe67d19cfef25442ea3c5590b81d27fd57127` |
| avx2 | `2cca61e7411e8ad4abfecfb34ee57f4740ed43d10c015117446bbd56562f461c` | `cb222b2453cea432e88d191ba6b3710e4825547d46cb961102ba04d61e666ad3` |
| sse | `3f73cacb99b3f3bbb9488722e8f64393d93388b75e5990072abaa836671878a6` | `29180e91d54bbedf3060545abf38b0c09c326bce74d4502f6848130d9df3b09a` |

## 复现口径

用同一源码分别构建 MSVC 与 MinGW Release：`MOMOKU_ENABLE_IPO=ON`、`MOMOKU_ENABLE_NATIVE=OFF`、`MOMOKU_NNUE_ISA=SSE/AVX2/native`，MinGW 添加 `CMAKE_EXE_LINKER_FLAGS=-static`。

Windows 中先通过 `SetProcessAffinityMask` 将 Python 驱动固定到逻辑 CPU 4，再执行 `scripts/momoku_tune.py bench-ab --base <MSVC.exe> --cand <GCC.exe> --depth 22 --rounds 9 --nnue <本地权重> --output <报告.json>`。必须检查子进程继承的亲和性；当前仓库 `--cpu` 参数只在 Linux 生效。

原始 JSON、亲和性记录、编译/CTest 日志、`run_pinned.py` 保存在本地工作区的 `.tmp/native-exp/mingw-msvc/` 实验目录。不同主机/编译器版本需要重新验证。

