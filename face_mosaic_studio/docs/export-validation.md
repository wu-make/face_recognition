# MP4、AVI、MKV 导出验证

- 输入样例：`crosswalk_red_car.mp4`，取前 60 帧。
- 输入参数：1280×720，30.0 FPS。
- 每种格式都使用桌面程序同一条 ExportWorker 路径，输出后用 OpenCV 和 ffprobe 重新打开。

| 格式 | 文件大小 | 容器 | 编码 | 帧数 | 分辨率 | FPS | 时长 | 首帧/末帧 |
|---|---:|---|---|---:|---|---:|---:|---|
| MP4 | 2,062,900 | `mov,mp4,m4a,3gp,3g2,mj2` | `mpeg4` | 60 | 1280×720 | 30.0 | 2.000000 s | 通过 |
| AVI | 2,069,140 | `avi` | `mpeg4` | 60 | 1280×720 | 30.0 | 2.000000 s | 通过 |
| MKV | 2,062,949 | `matroska,webm` | `mpeg4` | 60 | 1280×720 | 30.0 | 2.000000 s | 通过 |

## 结果

- 三种格式都成功完成后台导出，进度终态为完成，没有错误信息。
- 三种文件都能被 OpenCV 重新打开，首帧和末帧均可读取，帧数保持 60，分辨率保持 1280×720，帧率保持 30 FPS。
- ffprobe 识别到 MP4、AVI 和 MKV 的容器分别为 `mov,mp4,m4a,3gp,3g2,mj2`、`avi` 和 `matroska,webm`，编码均为 MPEG-4 Part 2。
- 桌面保存对话框支持用户选择保存地址和扩展名。没有扩展名时程序会按当前格式补上 `.mp4`、`.avi` 或 `.mkv`。
- 编码器优先使用 `mp4v`、`XVID` 等常见组合，并在本机编码器不可用时自动尝试后备编码器。

## 复现

```powershell
python face_mosaic_studio/evaluation/run_export_validation.py --input .tmp/yolo-stream/videos/crosswalk_red_car.mp4 --frames 60
```
