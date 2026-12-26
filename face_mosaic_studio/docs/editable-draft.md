# 可编辑草稿包验证报告

- 输入样例：`crosswalk_red_car.mp4`，本次取前 60 帧。
- 输入参数：1280×720，30.0 FPS，时长 2.000 秒。
- 验证内容：草稿 ZIP、逐帧标注、处理预览、黑白遮罩、FCPXML 和人工修改后重新渲染。

## 文件检查

| 项目 | 结果 |
|---|---|
| 草稿包生成 | 通过 |
| `draft.json`、`tracks.jsonl`、`README.txt` | 通过 |
| 原视频 | 通过 |
| 处理预览 | 60 帧，1280×720，可读取 |
| 隐私遮罩 | 60 帧，1280×720，可读取 |
| 逐帧标注 | 60 行，与视频帧数一致 |
| FCPXML | 通过 XML 解析 |
| 根据标注重新渲染 | 60 帧，可读取 |

## 用法

解压草稿包后，编辑 `tracks.jsonl` 中的 `regions`，然后运行

```powershell
python render_from_draft.py --draft draft.json --output corrected.mp4
```

`pixelate` 区域会生成马赛克，`white_bar` 区域会生成眼部白条。剪辑软件可以直接使用原视频、处理预览和 `privacy_mask.mp4`。安装 ffmpeg 时，预览视频和重新渲染的视频会复用原视频音频。FCPXML 是否直接接受取决于具体软件版本。
