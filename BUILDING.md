# 构建指南

Momoku 只构建一个无界面的 UCI-like 协议引擎；不依赖 EasyX、GDI+ 或 pisqpipe。

## Release

在本仓库根目录执行：

```powershell
cmake --preset release
cmake --build --preset release-build
```

Release 产物固定输出到仓库根目录：

```text
momok_0.0.1_alpha_release.exe
```

该文件是 Momoku UI 开发期自动发现的默认引擎文件。它是构建产物，已被 Git 忽略。

## Debug

```powershell
cmake --preset debug
cmake --build --preset debug-build
```

Debug 产物保留在对应的构建目录中，避免覆盖 Release 引擎。

## 协议冒烟测试

```text
uci
isready
position startpos moves 7,7 7,8
go nodes 10000
stop
quit
```

协议使用 0-based 的 `x,y` 坐标。标准输出只包含 UCI-like 协议行；诊断信息应写入标准错误。
