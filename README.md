# Momoku

NNUE 剪枝参数实验增加三个 UCI 百分比选项（默认 100，范围 50–250）：
`NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`。
它们分别缩放现有 razoring 余量、反向 futility 余量、主搜索着法数阈值；
数值越大，这项剪枝越保守。普通评估不受影响，评分尺度仍由
`NNUEValueScale` 独立控制。调整参数会清空搜索缓存。
2026-11-08 的 Swap1 实验由 `momolab/scripts/nnue-tournament.py` 驱动，
结果保存在 `datasets/nnue-swap1-tune-v3`。实验候选不自动改变默认值。

Momoku 是一个无界面的五子棋搜索引擎。它只通过标准输入和标准输出提供
UCI-like 协议；GUI、调优框架和比赛管理器均应作为独立进程连接引擎。

当前目标为 15×15、无禁手、面向 Swap1 规则的强棋力；开局策略暂不在引擎
范围内。

## 构建

在仓库根目录运行：

```powershell
cmake --preset release
cmake --build --preset release-build
```

Release 产物位于：

```text
build/release/momok_<MAJOR>.<MINOR>.<PATCH>_alpha_release.exe
```

调试版本：

```powershell
cmake --preset debug
cmake --build --preset debug-build
```

```text
build/debug/momok_<MAJOR>.<MINOR>.<PATCH>_alpha_debug.exe
```

版本由 `VERSION` 文件提供。

正式 Release、Debug、回归测试和基准统一使用 Visual Studio 2022 的 MSVC
工具链；脚本会自动定位随 Visual Studio 安装的 CMake。性能基准运行：

```powershell
.\scripts\run-bench.ps1 -Samples 9 -SearchTimeMs 1000
```

默认 Release 是 portable x64 + LTO；`-Native` 仅用于本机 `/arch:AVX2` 对比，
`-NoLto` 仅用于测量 LTO 的实际收益。

## 协议

常用输入命令：

```text
uci
isready
setoption name Threads value 4
setoption name Hash value 256
setoption name MultiPV value 2
setoption name BoardSize value 15
setoption name EvalFile value C:\models\momoku-eval.txt
setoption name PolicyFile value C:\models\momoku-policy.txt
ucinewgame
position startpos moves 7,7 7,8
go movetime 1000
go nodes 100000
stop
quit
```

输出使用 `info ...` 与 `bestmove x,y`。坐标固定为 0-based 的 `x,y`；标准输出
只写协议行，诊断信息写入标准错误。

`EvalFile` 与 `PolicyFile` 分别加载空点 value 权重和着法排序权重，二者互不覆盖；
把值设为 `<internal>` 或 `default` 可恢复内置表。路径允许包含空格。文本文件格式为：

```text
momoku-weight-table-v1 eval 3876
<CombIndex 0..3875 对应的 3876 个 int16 权重>
```

policy 表将头部的 `eval` 改成 `policy`，每个 CombIndex 依次保存两个 int16：`self`
表示行动方在该点形成自身棋型的排序分，`opponent` 表示抢占对方该棋型点的排序分。
加载采用完整校验后一次替换；错误类型、数量、越界权重或尾部数据不会改变当前表。
成功切换权重会清空 TT 和搜索历史。

## 代码结构

- `src/position.*`：棋盘状态、落子/悔棋、Zobrist key、候选点、单线模式及增量统计。
- `src/eval.*`：单线模式初始化、稠密 comb 索引、战术分类及独立 value/policy 权重表。
- `src/move.*`：强制手、候选点生成与历史启发排序。
- `src/search.*`：迭代加深、Alpha-Beta、qsearch/VCF、置换表和 MultiPV。
- `src/threads.*`：根节点并行搜索及线程生命周期。
- `src/tt.*`：共享置换表。
- `src/engine.*`：供协议层调用的门面，持有 Options、线程池与 TT。
- `src/uci.cpp`：唯一可执行入口，负责协议解析、输入验证和搜索回调输出。

引擎不包含窗口、棋盘绘制、EasyX 或 pisqpipe 依赖。规则、评估参数和 NNUE
文件应在协议或实验元数据中显式标识，以保证实验可复现。

## 手动开发检查

首次使用时安装依赖：

```powershell
python -m pip install -r requirements-dev.txt
```

提交前手动运行：

```powershell
python -m pre_commit run --all-files
```

这不是 Git 自动钩子；普通 `git commit` 不会触发它。`--all-files` 会处理整个
仓库中受管的 C/C++ 文件，而非仅处理暂存区。

检查会全量格式化 C/C++ 代码，运行 position/search 回归测试与协议入口语法检查，
随后递增 `VERSION` 的补丁号，构建并冒烟测试 Release 产物，最后构建 Debug 产物。
格式化修改文件或测试失败时，版本不会递增；若首次运行只产生格式化改动，确认改动
后再运行一次即可完成其余检查。

提交标题按改动性质使用以下可叠加前缀：

- `[perf]`：性能、内存布局或热路径改动；
- `[feature]`：新增能力或接口；
- `[bugfix]`：正确性、稳定性或工具链修复；
- `[tune]`：评估、搜索等参数调优。

例如：`[feature][perf] eval: add loadable policy tables (v0.0.7-alpha)`。版本号应使用
本次手动检查递增后的 `VERSION`，便于后续按提交和版本复现实验、统计 Elo。

## Rapfi NNUE 第一版与固定节点自对弈

这一版复用相邻 `third_party/rapfi/Rapfi` 的 Mix9SVQ 推理器和 freestyle 权重，
仍由 Momoku 做搜索、战术判断和 policy 排序。通过独立 DLL 隔离两套引擎中同名的
C++ 类型。当前实现使用 SSE4.1，面向 x64；不是旧 CPU 的 portable 发布版。
Rapfi 源码保留其 GPL 声明，Networks 权重的声明见该仓库 LICENSE。

在 Momoku 仓库内构建（CMake 不在 PATH 时可使用 scripts/momoku-build.psm1）：

```powershell
cmake -S . -B build/cmake/nnue -G "Visual Studio 17 2022" -A x64 -DMOMOKU_RAPFI_NNUE=ON
cmake --build build/cmake/nnue --config Release --parallel 8
ctest --test-dir build/cmake/nnue -C Release --output-on-failure
```

输出为 `build/nnue/release/momok_0.0.9_nnue_release.exe` 和同目录
`momoku_rapfi.dll`，运行时两者必须在一起。构建选项默认关闭，普通构建保持独立。

```text
setoption name Threads value 1
setoption name NNUEFile value C:\models\mix9svqfreestyle_bsmix.bin.lz4
position startpos moves 7,7 8,8 6,7
go nodes 10000
```

只支持 15×15 freestyle 的 Mix9SVQ 权重。加载时验证架构、规则、棋盘尺寸，失败
保留旧模型；成功时清空 TT 和历史。`NNUEFile=<internal>` 恢复 classical 评估。
NNUE 开启后 `EvalFile` 不决定静态 value，`PolicyFile` 继续用于着法排序。
评估返回行动方视角，使用 Rapfi 原始分数标度，并限制在 Momoku 的非杀棋分数区间；
尚未重新标定搜索剪枝阈值，也未证明比 classical 强。

从本工作区根目录（包含 momoku、third_party 的目录）运行：

```powershell
python momoku/scripts/node-selfplay.py `
  --engine momoku/build/nnue/release/momok_0.0.9_nnue_release.exe `
  --nnue third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4 `
  --nodes 10000 --games 100 --seed 20261107 --output datasets/nnue-selfplay-v1
```

脚本固定单线程、默认 Hash=64 MiB；每局清空 TT，每步仅发送 `go nodes N`。
预算是展开上限，包括 qsearch；终局/强制着法可能提前结束。严格上限仅保证单线程，
多线程仍有并发竞争。终止前输出的 `info nodes N` 是总实际节点数。
300 秒 watchdog 用于发现挂死，可调整；触发则整次运行标为 failed，未完成棋局
不生成胜负样本。它不是棋力时间控制。

输出 manifest.json（程序、DLL、权重 SHA-256 与实验参数）、games.jsonl（完整
棋谱、开局、每步节点数和搜索分、胜负）和 stderr.log。输出目录必须不存在。
默认开局是天元加中央 5×5 内两个不重复随机点，固定种子便于复现，但并非已验证
的平衡开局库。搜索分允许缺失；不要把极小预算未完成深度的分数当可靠训练标签。

推理一致性检查：

```powershell
python momoku/tests/nnue_bridge_test.py `
  --dll momoku/build/nnue/release/momoku_rapfi.dll `
  --weights third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4
```

RSI 若指自对弈驱动的迭代训练，本项目可以在此基础上继续做：按整局划分数据，
训练候选网络，冻结旧版与开局做换色固定节点对战，通过统计门槛再晋级，失败回滚。
目前完成的是推理和产数基础；JSONL 还没有接入 momotune 的训练数据格式，NNUE
训练、自动晋级和回滚闭环尚未实现。固定节点控制搜索工作量，不能保证棋力持续
上涨；最终还应补充等时间比赛评估实际速度收益。

### 按一秒算力标定的 NNUE / classical 初筛

`node-match.py` 对两个可执行文件分别执行同一组开局/中盘局面的 `go movetime 1000`，
每个局面两遍，剔除不足 0.8 秒便提前结束的样本，以实际节点数中位数（取整到千）
作为各自整场固定预算。每步只发 `go nodes N`，不再用时间决定正常落子。
默认单线程、Hash 64 MiB，在 Windows 将两个轮流运行的引擎固定到逻辑 CPU 4
（`--cpu-mask 16`）。在其他机器上应重新标定并选择可用 CPU。

```powershell
python momoku/scripts/node-match.py `
  --classical momoku/build/release/momok_0.0.9_alpha_release.exe `
  --nnue momoku/build/nnue/release/momok_0.0.9_nnue_release.exe `
  --weights third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4 `
  --openings momolab/src/momolab/opening_sets/classic-balanced.json `
  --output datasets/arena-nnue-vs-classical-1s-v1
```

以上路径相对于工作区根目录；输出目录必须不存在。双方应使用一致的 Release/LTO
设置。输出 manifest.json 保存二进制、权重、脚本哈希和逐次标定结果；games.jsonl
保存换色对战棋谱、逐步预算实际消耗和用时；summary.json 保存汇总。每局使用新进程。
120 秒 watchdog 失败则中止实验，不算负局。固定节点是等效一秒预算，不保证每种
局面实际耗时恰好一秒。三个开局六局只适合初筛，不能视为可靠 Elo 排名。

### NNUE 评分与剪枝对照实验

新增两个实验选项，默认仍为原接入配置；改变选项会先等待搜索结束，并清空 TT/历史：

```text
setoption name NNUEValueScale value 100
setoption name NNUEPruning value 0
```

- `NNUEValueScale`：25..400 的百分比。100 保持 Rapfi `200 × logit(预期得分)`
  分数，192 对应约 384 标度。缩放只是搜索分数单位，不改变网络输出的 W/D/L，
  也不是已经校准的真实胜率。
- `NNUEPruning=0`：旧搜索策略。
- `NNUEPruning=1`：实验保守策略。razoring 需 qsearch 验证失败才返回；静态剪枝
  避开威胁/PV，降低深度上限并放宽 margin；增加 move-count 额度，遇到 trivial
  着法跳过该手而不是直接结束整个列表。这是一组待验证的改动，不保证更强。
- `NNUEPruning=2`：诊断参考，关闭上述 razoring、反向 futility、IIR、主搜索
  浅层前向剪枝和 qsearch 的数量裁剪。候选生成和 VCF 静态搜索仍存在，因此不是
  穷举真值，也不应直接用作棋力上限。

这些选项仅改变 NNUE 搜索，classical 不使用。固定节点实验应记录选项、程序/DLL/
权重哈希、开局快照和实际节点数；不同标度不能直接比较原始 cp 差。

工作区根目录可执行以下步骤（每步输出目录必须不存在）：

```powershell
python momoku/scripts/nnue-screen.py --output datasets/nnue-calibration-v2-screen
python momoku/scripts/nnue-ablation.py --dataset datasets/nnue-calibration-v2-screen --phase tune
python momoku/scripts/nnue-ablation.py --dataset datasets/nnue-calibration-v2-screen --phase validate
```

筛选使用固定种子的六手候选，排除 D4 对称重复；要求静态 NNUE 和 classical、旧
NNUE、关闭所选前向剪枝的 NNUE 搜索都接近均势，再冻结调参/验证分组。只称为
“引擎筛选的平衡候选”，不保证理论或实战完全平衡。验证集不得用来反复挑参数；
后续迭代应保留其结果并另建未见过的验证集。当前实验脚本的四开局/组适合初筛。

调参阶段三个配置各与旧 NNUE 换色对战，每步 3,000 节点；按预先规则选得分最高
且超过 50% 的候选，否则保留旧版。验证阶段使用未参与选择的四个开局，恢复
NNUE 12,000 / classical 1,377,000 节点预算，分别比较旧 NNUE 和普通版。预算继承
前一轮约一秒的测量，不代表每个配置、每个局面实际恰好一秒。脚本只记录候选，
不会把小样本赢家自动改成默认值。

额外回归覆盖 3 种剪枝 × 2 种标度的节点上限、PV 合法性、必胜/必防：

```powershell
momoku/build/cmake/nnue/Release/momoku_search_tests.exe third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4
```

`nnue-teacher-audit.py` 对当前工作区已有 KataGomo 数据抽取不同棋局的合法局面，
记录与 TD1 软标签的一致性；它是教师对照诊断，不是可靠真实胜率或棋力估计。

### NNUE 指令集与性能修复（2026-11-08）

早期桥接构建只设置了 `USE_SSE`，遗漏 Rapfi 上游为 MSVC/SIMDe 配套设置的
`__SSE3__`、`__SSSE3__`、`__SSE4_1__`，导致部分 SIMD 运算静默退回软件实现。
现已修复，并增加编译期检查：要求所选 Rapfi 内核对应的 `SIMDE_*_NATIVE` 宏存在，
否则直接构建失败。DLL 的 `momoku_nnue_isa()` 可查询真实编译配置。

通过 `MOMOKU_NNUE_ISA=SSE|AVX2|AVX512` 显式选择。默认 SSE（要求 SSE4.1），
`MOMOKU_ENABLE_NATIVE` 只控制 Momoku 核心，不能代替此 NNUE 选项。
AVX2 同时启用原生 FMA；AVX512 启用 F/BW/DQ，本轮均未启用 VNNI。
这些是编译期目标，没有自动运行时指令集分派。

```powershell
cmake -S momoku -B momoku/build/cmake/nnue-avx2 -G "Visual Studio 17 2022" -A x64 `
  -DMOMOKU_RAPFI_NNUE=ON -DMOMOKU_ENABLE_IPO=ON -DMOMOKU_NNUE_ISA=AVX2
cmake --build momoku/build/cmake/nnue-avx2 --config Release --parallel 4
ctest --test-dir momoku/build/cmake/nnue-avx2 -C Release --output-on-failure
```

AVX2 产物在 `momoku/build/nnue/AVX2/release/`，AVX512 在对应 `AVX512/release/`。
本机 CPU/OS 支持 AVX512/VNNI，但本轮已测的非 VNNI 配置中 AVX2 更适合作为本机
工作版本。指令集名称不是性能排序，其他 CPU 必须重新测量。

旧的 12,000 节点/步约一秒预算只适用于未修复库。使用原先的六个标定局面重新测量，
修复后 AVX2 的一秒预算为约 215,000 节点/步。已有固定节点实验仍可复现，但不能
继续把旧预算当作优化后引擎的一秒算力。详细数据在工作区 `datasets/nnue-perf-v1/`。
