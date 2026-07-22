# Momoku 架构

Momoku 是一个无界面的五子棋搜索引擎。它只通过标准输入和标准输出提供 UCI-like 协议；任何 GUI、调优框架或比赛管理器都必须作为独立进程连接引擎。

```text
协议客户端 / 独立 UI / 实验框架
              │ stdin / stdout
              ▼
        src/interface/uci/uci.cpp
              │
              ▼
          Engine facade
              │
 ┌────────────┼──────────────────────────┐
 Position    Search / Threads / TT       Eval / MovePicker
```

## 模块

- `src/position.*`：棋盘状态、落子/悔棋、Zobrist key、候选点及增量评估缓存。
- `src/eval.*`：四方向局部模式识别与威胁组合评估。
- `src/move.*`：强制手、候选点生成与历史启发排序。
- `src/search.*`：迭代加深、Alpha-Beta、qsearch/VCF、置换表和 MultiPV。
- `src/threads.*`：根节点并行搜索及线程生命周期。
- `src/tt.*`：共享置换表。
- `src/engine.*`：供协议层调用的门面，持有 Options、线程池与 TT。
- `src/interface/uci/uci.cpp`：唯一可执行入口，负责协议解析、输入验证和搜索回调输出。

## 协议

输入命令：

```text
uci
isready
setoption name Threads value 4
setoption name Hash value 256
setoption name MultiPV value 2
setoption name BoardSize value 15
ucinewgame
position startpos moves 7,7 7,8
go movetime 1000
go nodes 100000
stop
quit
```

输出使用 `info ...` 和 `bestmove x,y`。坐标固定为 0-based `x,y`；stdout 不用于调试日志。

## 边界

- 引擎不包含窗口、棋盘绘制或平台 GUI 依赖。
- 引擎不再支持 EasyX 或 pisqpipe。
- 新的可视化程序应位于独立项目，通过此协议启动并控制 `momoku.exe`。
- 规则、评估参数和 NNUE 文件需要在协议/实验元数据中显式标识，避免不可复现实验。
