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
