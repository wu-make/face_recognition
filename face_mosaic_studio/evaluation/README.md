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

真实多人视频的参考框审计可运行 `annotate_real_video.py`。它使用调用者提供的 SCRFD ONNX 模型逐帧生成参考框，并输出带框视频。当前项目生产检测器也使用 SCRFD，因此结果用于回归检查和遮挡覆盖检查，人工验收仍应修订参考框。
