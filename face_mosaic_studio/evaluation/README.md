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

运行

```bash
python evaluate_annotations.py crowd.mp4 annotations.json --mode face
python evaluate_annotations.py crowd.mp4 annotations.json --mode eyes
```

没有逐帧人工标注时，不要把 `benchmark.py` 的检测数量当成准确率。只有人工标注或合成场景的已知真值，才适合报告 95% 召回率或遮挡覆盖率。
