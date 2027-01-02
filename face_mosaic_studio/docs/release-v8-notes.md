# v2027.01.02-preview-pause-race

这版 Windows 包包含两个稳定性修复。

- 暂停后丢弃已经过期的 seek 包，避免画面在空格暂停后继续跳帧。
- 初始化侧脸候选的身体上下文，避免某一帧导出线程中止。
- 播放时钟继续按源视频 FPS 计算，30 FPS 视频的 1x/2x/3x 目标为 30/60/90 FPS。
- 打包脚本现在会检查 PyInstaller 退出码，失败会立即终止发布流程。

## 下载

- `FaceMosaicStudio-windows-x64.exe`
- `FaceMosaicStudio-windows-x64.zip`
- ZIP SHA-256: `cf8aef8140339fa9863cbfdd5ccee81057bddc37efabda6acc75b43be1d4e114`
- ZIP size: `77,523,759` bytes
- ZIP parts: `78`
- EXE SHA-256: `3a43183bca720847700dbfcb72b7958db2b8ab6996d3194b173904a63ed91198`

## 验收

前台双臂活体视频验证了正向拖动、反向拖动、1x/2x/3x 和空格暂停。EXE 级短片段导出覆盖 MP4、AVI、MKV，以及双臂活体、腔镜展示、腔镜投稿和系统清洗四类真实素材。所有输出均有 AAC 音频、无黑帧，音视频时长差不超过 21 ms。无窗口拖动冒烟命令也逐个收到 `0,30,60` 帧。详细数据见 `docs/foreground-v8-exports/foreground-v8-validation-2027-01-02.md`。
