# 剪映时间线叠加实测

本次测试在 Windows 剪映专业版 11.5.5.14461 中完成，使用带 AAC 音频的 `crosswalk_with_audio_draft.zip`。三个公开媒体文件被放到同一时间线的三个视频轨道，起点和时长都保持一致。

## 时间线布局

| 轨道 | 素材 | 起点 | 时长 | 用途 |
|---|---|---:|---:|---|
| 1 | `media/mosaic_preview.mp4` | 0 秒 | 20 秒 | 马赛克预览 |
| 2 | `media/original.mp4` | 0 秒 | 20 秒 | 原视频和 AAC 音频 |
| 3 | `media/privacy_mask.mp4` | 0 秒 | 20 秒 | 黑底白色遮罩，便于继续做抠像、混合或自定义合成 |

![三轨道同起点对齐](assets/jianying/jianying_timeline_realign_original.png)

## 拖动和遮罩检查

- 播放头拖到 9.08 秒后，预览仍显示对应时刻的马赛克画面。
- 暂时隐藏上层马赛克轨道后，原视频画面随播放头变化。
- 再隐藏原视频轨道后，黑底白色遮罩在 9.08 秒仍显示对应位置，说明遮罩素材与时间线同步。
- 播放过程中观察到音频电平，播放头继续前进，没有出现画面停在最后一帧的情况。

![9.08 秒处三轨道同步](assets/jianying/jianying_timeline_midpoint.png)

![9.08 秒处只显示黑白遮罩](assets/jianying/jianying_mask_only_midpoint.png)

![播放中画面和音频电平](assets/jianying/jianying_playback_overlay.png)

## 导出和文件校验

剪映导出面板使用 MP4、30 fps、1080P。导出文件已经用 OpenCV 完整读取，并用 FFmpeg 解码到空输出进行二次检查。

- 文件 `docs/assets/jianying/jianying_timeline_export.mp4`
- 视频编码 H.264，1920×1080，30 fps
- 视频帧数 600，视频时长 20.000 秒
- 音频编码 AAC，音频时长 20.015011 秒
- 容器时长 20.015011 秒
- 实际解码帧数 600，FFmpeg 没有报错
- SHA-256 `b844cfa71ba0477bb1f993efe350f0af2b222489c35951999590c1a3eb193e4a`

源素材是 1280×720，剪映的 1080P 预设会把导出画面提升到 1920×1080。导出的中间帧可以看到多人脸部马赛克，音频流仍然存在。

![导出成功提示](assets/jianying/jianying_export_started.png)

![导出文件中间帧](assets/jianying/jianying_export_mid.png)

完整机器可读记录见 [`jianying-timeline-validation.json`](jianying-timeline-validation.json)。

## 复现方式

1. 导入草稿包中的三个媒体文件。
2. 把马赛克预览放到上层轨道，把原视频放到中间轨道，把黑白遮罩放到底层轨道。
3. 将三个片段的左边缘拖到时间线 0 秒位置。
4. 在 0 秒、9 秒和 19 秒附近拖动播放头检查三轨道是否仍然重合。
5. 隐藏上层轨道，再隐藏中间轨道检查遮罩的对应帧。
6. 保持马赛克预览和原视频可见，选择 MP4 导出。

剪映私有工程文件没有被伪造。项目继续提供公开媒体、逐帧轨道和 FCPXML，方便在剪映、Premiere、DaVinci Resolve 等软件中二次编辑。
