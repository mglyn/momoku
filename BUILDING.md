# 构建指南（CMake/MSVC）

本项目在 Windows 下开发；构建会生成 `momoku_pisqpipe`（管道协议）与 `momoku_app`（GUI 应用）。

## 1) 先决条件

- Windows
- Visual Studio 2022（安装“使用 C++ 的桌面开发”）
- CMake ≥ 3.21（VS 2022 通常自带）

## 2) 构建（Debug/Release）

在仓库根目录执行：

如果你的终端里找不到 `cmake`，可以用仓库提供的包装脚本（会优先用 PATH，其次尝试 VS 2022 自带 CMake）：

- `powershell -ExecutionPolicy Bypass -File scripts/cmake.ps1 --version`

- 配置：`powershell -ExecutionPolicy Bypass -File scripts/cmake.ps1 --preset msvc-debug`
- 编译：`powershell -ExecutionPolicy Bypass -File scripts/cmake.ps1 --build --preset msvc-debug`

产物（Debug）：
- `build/msvc-debug/Debug/momoku_pisqpipe.exe`
- `build/msvc-debug/Debug/momoku_app.exe`

产物（Release）：
- `build/msvc-release/Release/momoku_pisqpipe.exe`
- `build/msvc-release/Release/momoku_app.exe`

## 3) EasyX 依赖（用于 momoku_app）

`momoku_app` 依赖 EasyX（`graphics.h` + 对应 `.lib`），并会额外链接 `gdiplus`。

你需要让 CMake 找到 EasyX：

- 设置环境变量：
  - `EASYX_INCLUDE_DIR` 指向包含 `graphics.h` 的目录
  - `EASYX_LIBRARY_DIR` 指向包含 EasyX `.lib` 的目录

如果 EasyX 未配置正确，CMake 配置阶段会直接报错并提示当前检测到的路径。
