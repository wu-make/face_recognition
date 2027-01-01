# 带标注评估

`evaluate_annotations.py` 读取逐帧标注，计算人脸召回率、precision、匹配框 IoU、脸部区域覆盖率和眼部白条覆盖率。

标注文件使用像素坐标，格式如下

```json
{
  "video": "crowd.mp4",
  "frames": [
    {
      "frame": 0,
      "faces": [[120, 80, 64, 72]],
      "eyes": [[130, 100, 20, 12], [158, 100, 20, 12]]
    }
  ]
}
```

运行现有标注评估

```bash
python evaluate_annotations.py crowd.mp4 annotations.json --mode face
python evaluate_annotations.py crowd.mp4 annotations.json --mode eyes
```

建立或补充人工逐帧数据时，可以使用鼠标拖框工具

```bash
python manual_annotation_tool.py input.mp4 output.json
```

当前仓库的 24 帧审校集可以直接复现三种模式的结果

```bash
python evaluate_manual_annotations.py manual_annotations_v1.json \
  --output ../docs/manual-evaluation-v1.json
```

四个压力变体可以运行 CPU 回归

```bash
python run_stress_regression.py --max-frames 30 \
  --output ../docs/stress-regression-v1.json
```

没有逐帧人工标注时，不要把检测数量当成准确率。只有人工标注或合成场景的已知真值，才适合报告 95% 召回率或遮挡覆盖率。

## 四段真实视频人工复核集

`manual_annotations_four_videos_v3.json` 是四段真实视频的分层逐帧人工复核集。它包含双臂活体、内窥镜/显示器、海报幻灯片和清洁场景，负样本明确记录了显示器、海报、内窥镜画面以及机器人部件，避免把画面里的“脸形纹理”当作人脸。每个抽样帧都经过人工检查，检测框只作为初始提议，漏掉的可见人脸由人工补入。

```bash
python evaluate_manual_annotations.py manual_annotations_four_videos_v3.json \
  --output manual-evaluation-four-videos-v3.json
python run_screen_content_regression.py \
  --output screen-content-regression.json
```

该评估可以设置 `evaluation.sequential=true`，让处理器从视频开头连续读取到每个抽样帧，纳入光流和短时跟踪状态。报告中的召回率和遮挡覆盖率只对这组人工复核帧负责，不能外推到“任何视频”。

## v4 人工复核集

manual_annotations_four_videos_v4.json 增加了 12 个显示器、海报和内窥镜负样本。运行方式如下。

```bash
python evaluate_manual_annotations.py manual_annotations_four_videos_v4.json --output manual-evaluation-four-videos-v4.json
```

## v5 极小脸、侧脸和重遮挡复核集

`manual_annotations_four_videos_v5.json` 在 v4 基础上增加了 8 个困难正样本帧，覆盖双臂活体和清洁视频中的极小人脸、侧脸、边缘部分脸和器械遮挡。四段视频共 54 个人工审校帧。

```powershell
python D:\\Temp\\manual_parallel_eval_v5.py
```

本轮代码还提供局部放大 YuNet 确认、短时低分候选保留、边缘人脸补救和强 SCRFD 关键点通道。当前抽样集结果记录在 `manual-evaluation-four-videos-v5.json`，召回率和遮挡覆盖率均超过 95%。精确率仍单独报告，不能把这组抽样结果外推为任何视频的保证。

## v6 精确率和边缘误检复核

`manual_annotations_four_videos_v6.json` 在人工审核中修正了 3 处标注，并继续覆盖极小脸、侧脸、重遮挡、海报人脸和后脑勺误检。当前 54 帧、45 个真值框的独立抽样结果为召回率 100%、精确率 100%、遮挡覆盖率 96.67%。

```powershell
python D:\\Temp\\manual_parallel_eval_v6.py
```

v6 还增加了弱身体上下文的局部脸部证据、边缘候选的可见肤色证据和开放海报边框检测。指标只对这组人工抽样负责，不能外推为任意视频保证。
