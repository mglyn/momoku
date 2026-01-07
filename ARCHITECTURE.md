# Momoku 架构概览（2026-01-06）

> 本文基于当前仓库源码快速审视得到，目标是：让新同学能在 10 分钟内理解“引擎如何被驱动”“核心数据结构是什么”“线程/TT/走子/评估之间如何协作”，并指出主要扩展点。

## 1. 项目定位

- **类型**：五子棋/连珠类（Gomoku/Renju）搜索引擎 + 多种前端接口（GUI、自我对弈数据生成、Pisqpipe 协议）。
- **核心能力**：增量局面评估 + 迭代加深 Alpha-Beta 搜索 + 置换表（TT）+ 多线程搜索。
- **主要运行形态**：
  - `miniGUI::selfPlayParallel()`：启动大量自对弈线程并写盘生成数据（当前 `main.cpp` 默认走这条）。
  - `Client`：本地 GUI 交互式对局/分析。
  - `Piskvork::pisqpipe()`：兼容 Gomoku Manager / Piskvork 的管道协议。

## 2. 目录与模块边界

### 2.1 核心引擎层（src/）

- `common.h`
  - 棋子/威胁类型（`Piece`, `FType`）、评分常量（`VALUE_*`）、棋盘坐标（`Square`）、棋盘尺寸常量等。
  - 采用 **32×32 带边界的“扩展棋盘”**（`BOARD_LENGTH=32`, `BOARD_BOUNDARY=5`）来减少边界检查。

- `position.{h,cpp}`
  - **Position = 局面状态机**：落子/悔棋、Zobrist key、候选点与增量评估缓存。
  - `StateInfo` 保存当前局面关键统计：威胁计数 `cntT`、`valueP1`（从 P1 视角的评估）、`key`、搜索范围 `range` 等。

- `eval.{h,cpp}`
  - **Eval = 线型识别 + 组合威胁映射**。
  - 使用 AC 自动机（`Eval::ACautomation`）对长度 9 的线（中心点为落点/空点）进行模式匹配，得到 line id；再将四方向 line id 合成 `CombPattern{type,value}`。

- `move.{h,cpp}`
  - **MovePicker / 走子生成与排序**。
  - 根节点走子 `genRootMove()` 与搜索中的 `MovePicker` 共享同一套“威胁优先/候选范围/估值加权”的生成逻辑。
  - 历史启发：`MainHistory`、`CounterMoveHistory`（见 `history.h`）。

- `search.{h,cpp}`
  - **Worker = 搜索主体**：迭代加深、aspiration window、Alpha-Beta/剪枝、qsearch、TT 读写、PV 维护、多 PV。
  - **SearchManager = 主线程控制器**：时间管理/停止条件、向前端推送 info（depth/score/pv…）。

- `threads.{h,cpp}`
  - **ThreadPool/Thread**：线程生命周期、唤醒/等待、将 root position 广播到各线程 `Worker`。

- `tt.{h,cpp}`
  - **TranspositionTable**：全局 TT，允许 racy 读写；以 Cluster 组织（`ClusterSize=3`）并支持 large pages 分配。

- `engine.{h,cpp}`
  - **Engine = 对外门面（Facade）**：封装 options、线程池、TT；提供 `go/stop/wait_for_search_finished` 与回调注册。

### 2.2 接口层（src/interface/）

- `interface/pisqpipe/*`
  - `pisqpipe.{h,cpp}`：Piskvork/Gomoku Manager 协议解析与 STDIN/STDOUT 通信（文件头部注明“不要修改”）。
  - `example.cpp`：实现 `brain_*` 回调，将协议事件转换为 `Engine::go()`，并在 bestmove 回调里 `do_mymove()`。

- `interface/GUI/*`
  - `client.{h,cpp}`：本地 GUI（EasyX + GDI+），通过 Engine 回调接收搜索信息并渲染（PV/当前搜索点/分数等）。
  - `selfplay.{h,cpp}`：自我对弈数据生成 + miniGUI 多盘并行展示。
  - `pipe.h`：线程安全消息队列（GUI 与搜索线程之间传文本/状态）。
  - `widget.h`：绘制组件。

## 3. 总体调用链（文本“模块图”）

典型的“开始搜索”路径：

1. 前端（GUI / pisqpipe / selfplay）准备一个落子序列 `std::vector<Square> seq`
2. 调用 `Engine::go(gameSize, seq)`
3. `Engine::go()` 内部：
   - 构造 `Position pos(gameSize)`
   - 依次 `pos.make_move()` 复盘 seq
   - 构造 `LimitsType limits`（如 `movetime`, `nodes`, `startTime`）
   - `threads.start_thinking(pos, limits)`
4. `ThreadPool::start_thinking()`：
   - 生成根走子 `genRootMove(pos)`
   - 给每个线程的 `Worker` 下发 rootPos / limits / rootMoves
   - 唤醒主线程开始搜索，主线程再唤醒其它线程
5. `Worker::start_searching()`：
   - 主线程初始化 time management、`tt.new_search()`
   - 进入 `iterative_deepening()` 循环（多 PV + aspiration window）
6. 搜索过程中 `SearchManager::pv()` / `onIter()` 持续通过回调把 info 推给前端
7. 搜索结束：`onBestmove(rootMoves)` 触发，前端拿到 PV[0] 作为落点

## 4. 核心数据结构

### 4.1 Square 与棋盘表示

- `Square` 用一个 int 编码（低 5 位 y，高位 x），对应 32×32 扩展棋盘。
- `Square(x,y)` 输入的是“真实棋盘坐标（0..gameSize-1）”，内部会加上 `BOARD_BOUNDARY` 做偏移。
- `Position::content[BOARD_SIZE]` 保存每格 `Piece`（Empty/Invalid/P1/P2）。

### 4.2 Position：增量状态与评估缓存

- `StateInfo`（按手数存储 `_st[cntMove]`）：
  - `cntT[FTYPE_NUM][SIDE_NUM]`：全局威胁计数（如 T5/TH4/TH3 等）
  - `valueP1`：从 P1 视角累计的静态评估
  - `key`：Zobrist hash
  - `range`：用于走子生成的“局部搜索区域”（随落子扩大）

- `units[sq]`：对每个空位维护 4 个方向的 `Eval::Line`，并组合成 `CombPattern`（type/value）。
- `unitsCache`：落子时对受影响空位的旧 `Unit` 做快照，悔棋时恢复，避免全盘重算。
- `Zobrist[SIDE_NUM][BOARD_LENGTH*BOARD_LENGTH]`：初始化在 `position.cpp`。

### 4.3 MovePicker：走子生成与排序

- 基本策略：
  - 首手下中心。
  - 若己方有 T5/TH4 直接生成对应点。
  - 若对方有 T5/TH4，优先防守/对杀点。
  - 否则在 `StateInfo::range` 范围内选 `pos.cand()` 的候选点，按 `pos.value(us)+pos.value(op)` 给分。
- `extraScore()` 加入历史启发：
  - `MainHistory`（threat/quiet 不同缩放）
  - `CounterMoveHistory`（上一手的自然应对）

### 4.4 Search：迭代加深 + TT + 剪枝

- `Worker::iterative_deepening()`
  - depth 从 1 往上增加（上限写死到 200）。
  - aspiration window：围绕 `averageScore` 用小窗口搜索，fail-high/low 时逐步扩大。
  - MultiPV：重复 root 搜索以得到前 N 条 PV。

- `Worker::search()` / `Worker::qsearch()`
  - TT probe：`tt.probe(pos.key()) -> (hit, data, writer)`
  - PV 更新：`updatePV(ss->pv, move, childPV)`
  - 典型剪枝/启发（代码中可见）：
    - mate distance pruning
    - futility pruning（child）
    - IIR（internal iterative reductions）
    - move count pruning / trivial move early stop
    - 以及基于威胁类型的深度调整（`newDepth = depth - ...`）

- 时间/停止：`SearchManager::check_time()` 周期检查，超时会置 `threads.stop=true`。

### 4.5 ThreadPool：多线程并行

- 线程模型：
  - 每个 `Thread` 维护一个 `Worker` 与一个 `std::thread`，通过条件变量在 `idle_loop()` 中“睡眠/被唤醒执行 job”。
  - 主线程（threadIdx==0）拥有 `SearchManager`，其它线程用 `NullSearchManager`（不推送 info、不做时间控制）。
  - `ThreadPool::get_best_thread()` 在多线程结束后投票选“最可信 PV”。

### 4.6 TT：置换表

- 全局 TT：所有线程共享；probe/write 允许竞态读写（性能优先）。
- entry 存储：key16/depth/gen/bound/move/value/eval 等打包字段。
- 内存：支持 large pages（Windows 下 VirtualAlloc + MEM_LARGE_PAGES）。

## 5. 对外 API（Engine 门面）

`Engine` 对外提供：

- `go(int gameSize, std::vector<Square> seq)`：非阻塞启动搜索
- `stop()`：请求停止
- `wait_for_search_finished()`：阻塞等待搜索结束
- `search_clear()`：清 TT/线程历史
- 回调注册：
  - `set_on_update_no_moves(std::function<void(const InfoShort&)>)`
  - `set_on_update_full(std::function<void(const InfoFull&)>)`
  - `set_on_iter(std::function<void(const InfoIteration&)>)`
  - `set_on_bestmove(std::function<void(const std::vector<RootMove>&)>)`
- 选项：`set_options(option,value)` / `get_options()`

默认 options（`engine.cpp`）：
- `timeout_turn`（每手毫秒）
- `max_memory`（TT 内存）
- `nodes_limit`（节点数限制）
- `Threads`
- `multipv`

## 6. 典型运行方式（从源码推断）

### 6.1 自对弈数据生成（当前 main）

- 入口：`src/main.cpp` 里默认调用 `miniGUI m; m.selfPlayParallel();`
- 行为：
  - 启动 24 个 self-play 线程（每线程一个 Engine）
  - 每步 search 设置 `multipv` 与 `nodes_limit`，并对次优 PV 做一定随机采样
  - 将 `(board, side_to_move, eval, bestMove, gameResult)` 写入 `data/states_*.bin`

### 6.2 Pisqpipe（对接 Gomoku Manager）

- 入口：`Piskvork::pisqpipe()`（目前在 `main.cpp` 注释掉）
- `example.cpp` 实现了 `brain_*`：
  - `brain_turn()` 内调用 `engine.go(width, seq)`
  - `engine.set_on_bestmove()` 内 `do_mymove(x,y)` 回传给 manager

### 6.3 GUI Client

- 入口：`Client::Loop()`（目前在 `main.cpp` 注释掉）
- 通过 Engine 的回调把搜索进度编码成文本，写入 `Pipe<std::string>`，UI 主循环读取并更新部件。

## 7. 扩展点与改造建议（面向工程维护）

- **评估**：`eval.cpp` 的 pattern/value/type 映射是核心可调参区域；`Position` 的增量更新逻辑决定了评估性能上限。
- **走子生成**：`MovePicker::genMove/genVCFMove/extraScore` 是最直接影响分支因子的模块。
- **搜索策略**：`search.cpp` 中剪枝阈值、深度策略、MultiPV/投票策略是主要“强度/稳定性”调优区。
- **接口隔离**：GUI 与 pisqpipe 已经通过 `Engine` 门面隔离，新增接口（比如 UCI 风格文本协议）也建议复用同样回调模式。

## 8. 依赖与平台假设

- 多处包含 `windows.h`，GUI 依赖 `graphics.h`（EasyX）与 `gdiplus`，因此当前工程**强依赖 Windows**。
- TT large pages 在 Windows 下会尝试申请 `SeLockMemoryPrivilege`，失败会回落到普通页。

## 9. 代码健康提示（观察到的风险点）

这部分不是功能需求，只是“审视项目”时容易踩坑的点：
- `TimeManagement::init()` 目前只设置了 `maximumTime`，`optimumTime` 等看起来未完善；不过当前主要停止条件仍依赖 `movetime`/`maximum()`。

