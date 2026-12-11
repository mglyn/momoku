<p align="center">
  <img src="docs/assets/momoku.png" width="144" height="144" alt="Momoku 灰白小猫图标">
</p>

<h1 align="center">Momoku</h1>

<p align="center">15×15 无禁手五子棋搜索引擎</p>

Momoku 使用 C++20 编写，通过标准输入输出与棋盘界面或对局程序通信。搜索支持经典棋型评估和 Rapfi Mix9SVQ NNUE，可以分析指定局面的最佳着法和后续变化。

[在线分析 (Web Calculator)](https://mglyn.github.io/momoku/) · [构建与运行](docs/BUILD.md) · [架构与优化历史](docs/ARCHITECTURE.md) · [NNUE 使用与优化](docs/NNUE.md) · [引擎协议](docs/PROTOCOL.md) · [调优指南](docs/TUNING_GUIDE.md) · [对局与验证](docs/TESTING.md) · [开发说明](docs/DEVELOPMENT.md)

Momoku 以 [GPL-3.0-only](LICENSE) 发布。搜索与调优借鉴了 [Stockfish](https://github.com/official-stockfish/Stockfish)，NNUE 推理移植自 [Rapfi](https://github.com/dhbloo/rapfi)。
