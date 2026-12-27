# 四段视频可编辑草稿回归

这轮回归使用四段真实样例的完整源视频逐帧生成草稿包，并额外使用一份带 AAC 音频的副本验证音频复用。每个案例都检查原视频、处理预览、黑底白色遮罩、逐帧 tracks、FCPXML、人工修改后重新渲染，以及首帧和末帧读取。

| 视频 | 完整帧数 | 时长 | 遮罩同步 | 修改后重渲染 | 源音频 | 音频结果 |
|---|---:|---:|---|---|---|---|
| `crosswalk_red_car.mp4` | 600 | 20.0 秒 | 通过 | 通过 | 无音频流 | 原视频无音频 |
| `pedestrians_summer_street.mp4` | 600 | 20.0 秒 | 通过 | 通过 | 无音频流 | 原视频无音频 |
| `street_person_in_red.mp4` | 474 | 15.8 秒 | 通过 | 通过 | 无音频流 | 原视频无音频 |
| `yoga_warrior_pose.mp4` | 374 | 12.47 秒 | 通过 | 通过 | 无音频流 | 原视频无音频 |
| `crosswalk_with_audio.mp4` | 600 | 20.0 秒 | 通过 | 通过 | AAC | 预览和重渲染均保留 AAC |

## 检查结果

- 每个草稿包都包含原视频、处理预览、黑底白色遮罩、逐帧 `tracks.jsonl`、`draft.json` 和 FCPXML。
- `tracks.jsonl`、预览视频和遮罩视频的帧数完全一致。五个案例的首帧和末帧都可以读取。
- 给第一帧添加人工白条区域后，重新渲染结果出现预期像素变化，且输出仍覆盖完整帧数。
- 四段原始样例没有音频流，因此无法从它们本身证明音频复用。带 AAC 的副本中，原视频、草稿预览和修改后的视频都保留 AAC。
- 音频封装已移除 `-shortest`。AAC 尾部时长略短时不会再截掉最后一帧，避免预览与遮罩错位。
- `privacy_mask.mp4` 只包含视频，这是为了作为剪辑软件的遮罩轨道使用。

## 剪映实测

在 Windows 剪映专业版 11.5.5.14461 中实际打开导入窗口，并从同一个草稿目录导入以下三个素材

- `media/original.mp4`
- `media/mosaic_preview.mp4`
- `media/privacy_mask.mp4`

素材区同时显示三个缩略图。原视频显示 00:20，预览和遮罩显示可读的时长信息，遮罩素材预览为黑底白色区域。这样可以把原视频、预览和遮罩继续放到时间线中进行二次编辑。剪映私有工程格式没有被伪造，草稿包使用公开媒体文件、逐帧轨道和 FCPXML。

## 复现命令

```powershell
python face_mosaic_studio\evaluation\run_four_video_draft_validation.py `
  --frames 0 `
  --audio-fixture .tmp\yolo-stream\videos\crosswalk_with_audio.mp4 `
  --output-dir .tmp\draft_regression_full `
  --report face_mosaic_studio\docs\four-video-draft-validation.json
```

`--frames 0` 表示使用源视频的全部帧。四段真实样例和带音频副本全部通过。

## 剪映时间线叠加导出

已在 Windows 剪映专业版 11.5.5.14461 中完成真实时间线测试。三个素材从 0 秒同时开始，9.08 秒处拖动播放头时马赛克和黑白遮罩都能跟随。播放时观察到 AAC 音频电平，导出 MP4 已完整解码 600 帧并保留 AAC。详细截图、文件哈希和导出结果见 [`jianying-timeline-validation.md`](jianying-timeline-validation.md)。

## 独立遮挡块

新版草稿包会在 `media/editable_overlays/` 生成每个跟踪目标的透明 MOV。每个文件可以在剪映内单独删除、移动、缩放或调整透明度。完整 600 帧的带音频样例生成了 29 个独立遮挡块，透明通道和帧数检查全部通过。操作说明见 [`editable-overlays.md`](editable-overlays.md)，机器记录见 [`editable-overlays-validation.json`](editable-overlays-validation.json)。
