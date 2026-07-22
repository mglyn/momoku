# 构建指南

Momoku 只构建一个无界面的协议引擎：`momoku.exe`。它不依赖 EasyX、GDI+ 或 pisqpipe。


## CMake Preset 构建

在本仓库根目录执行：

```powershell
cmake --preset debug
cmake --build --preset debug-build
```

Release 构建：

```powershell
cmake --preset release
cmake --build --preset release-build
```

产物路径：

- Debug：`out/build/debug/Debug/momoku.exe`
- Release：`out/build/release/Release/momoku.exe`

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
