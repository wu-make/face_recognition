# 带标注视频评估

仓库提供了一个可复现的逐帧评估器。它会统计人脸召回率、precision、匹配框 IoU、隐私区域覆盖率和眼部白条覆盖率。

## 本次回归结果

测试视频由 `evaluation/create_synthetic_fixture.py` 根据调用者提供的单张人脸图片生成。画面中有 12 张人脸贴图，连续 6 帧共 64 个真值人脸框。这个夹具用于检查多人、尺度变化和轻微运动，不能替代真实遮挡数据集。

| 模式 | 人脸召回率 | 人脸 precision | 隐私区域覆盖率 | 眼部白条覆盖率 | 平均匹配 IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 整脸 | 100.00% | 100.00% | 100.00% | — | 0.6964 |
| 眼部 | 100.00% | 100.00% | — | 100.00% | 0.6964 |

结果文件在 [annotated-evaluation-face.json](annotated-evaluation-face.json) 和 [annotated-evaluation-eyes.json](annotated-evaluation-eyes.json)。整脸模式会在检测框外扩展 30% 的隐私边界，并使用矩形马赛克，目的是在运动和检测框轻微偏移时减少边缘泄露。眼部模式优先使用 YuNet 五点关键点，关键点不可用时退回 Haar 眼睛检测和人脸相对位置。

## 复现

```bash
python evaluation/create_synthetic_fixture.py \
  --source path/to/face.jpg \
  --output-video ../.tmp/synthetic_faces.mp4 \
  --output-json ../.tmp/synthetic_faces.json

python evaluate_annotations.py ../.tmp/synthetic_faces.mp4 ../.tmp/synthetic_faces.json --mode face
python evaluate_annotations.py ../.tmp/synthetic_faces.mp4 ../.tmp/synthetic_faces.json --mode eyes
```

不要把这个合成夹具的 100% 结果写成所有真实视频都能达到的保证。真实项目应在自己的目标视频上逐帧标注，尤其要覆盖侧脸、小脸、背光、口罩和严重遮挡。

