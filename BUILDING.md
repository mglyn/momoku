# 构建指南

Momoku 只构建一个无界面的 UCI-like 协议引擎；不依赖 EasyX、GDI+ 或 pisqpipe。

## Release

In the repository root, run:

```powershell
cmake --preset release
cmake --build --preset release-build
```

Release artifact:

```text
build/release/momok_<MAJOR>.<MINOR>.<PATCH>_alpha_release.exe
```

The version is read from `VERSION`. It is incremented by a successful manual
development validation run.

## Debug

```powershell
cmake --preset debug
cmake --build --preset debug-build
```

Debug artifact:

```text
build/debug/momok_<MAJOR>.<MINOR>.<PATCH>_alpha_debug.exe
```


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


# Development checks

Install the development-check dependency once after cloning:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the following command manually before a commit. It formats and validates all
tracked C/C++ files in the repository, rather than only the staged files; then it
runs position and search regression tests and a syntax check of the protocol
entry, increments `VERSION`'s patch component, builds and smoke-tests the
versioned Release artifact, and builds the Debug artifact. The generated
`VERSION` change is staged automatically. Formatting or test failures stop before
a version bump:

```powershell
python -m pre_commit run --all-files --hook-stage manual
```
