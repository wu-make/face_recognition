# 新版 EXE 预览与导出冒烟测试（2026-12-30）

## 运行文件

- `dist/FaceMosaicStudio.exe`
- `dist/FaceMosaicStudio-windows-x64.zip`
- ZIP SHA-256 `0d4f7a45a70870ec44ed30ae20da1cf6bef296639d3223466e73b3eb7ab2e378`
- EXE SHA-256 `763e8629a2b23ea539f8230bdd73f463907782e69958f91ea89bdd4cbd263eaf`

## 无界面预览

命令加载双臂活体视频并请求 0、120 帧。EXE 返回码为 0，收到帧序列为 `[0, 120]`，报告中的 `drag_followed` 为 `true`。

## 无界面导出

使用眼部模式导出前 60 帧到 `docs/exe-drag-speed-smoke-2026-12-30.mp4`。返回码为 0，文件大小 925751 字节。`ffprobe` 检查到 60 帧 MPEG-4 视频和 AAC 音频，视频时长 2.000 秒，音频时长 2.020 秒。

这项冒烟测试验证的是 EXE 能启动、加载、按请求帧预览并导出带音频的 MP4。它不替代不同显卡、CPU 和编码器环境下的 GUI 物理刷新率测试。
