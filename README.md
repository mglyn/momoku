# Momoku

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
