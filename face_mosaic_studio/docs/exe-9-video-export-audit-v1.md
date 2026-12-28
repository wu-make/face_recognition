# 新版 EXE 九段视频导出审计

新版 EXE 后台导出每段视频 60 帧 MP4，并重新用 OpenCV 读取导出文件的首帧和末帧。另用同一 EXE 对 `crosswalk_red_car` 验证 MP4、AVI、MKV 三种容器。

- 9 / 9 段 MP4 导出完成，均为 60 帧，首尾帧可读取
- MP4、AVI、MKV 均成功创建并可读取 60 帧
- 导出线程没有返回错误

完整数据见 [exe-9-video-export-audit-v1.json](exe-9-video-export-audit-v1.json)。
