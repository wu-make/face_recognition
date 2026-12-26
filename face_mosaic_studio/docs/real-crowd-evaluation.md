# 真实多人视频逐帧审计

本次审计使用公开街景视频 `crosswalk_red_car.mp4` 的连续 120 帧，视频来自 [Pexels sample release](https://github.com/aparsoft/yolo-streamlit-detection-tracking/releases/tag/sample-videos)。每一帧都保存了参考人脸框、生产检测框和匹配数量，完整 JSON 在 [real-crowd-evaluation-120.json](real-crowd-evaluation-120.json)。

生产处理使用每 2 帧一次检测，中间帧使用稀疏光流跟踪并沿用上一帧的隐私区域。

## 结果

| 项目 | 数值 |
| --- | ---: |
| 连续标注帧 | 120 |
| 参考人脸框 | 1325 |
| 生产检测框 | 1454 |
| IoU 0.30 匹配数 | 1302 |
| 召回代理值 | 98.26% |
| precision 代理值 | 89.55% |
| 平均匹配 IoU | 0.8316 |
| 整脸隐私区域覆盖率 | 100.00% |

整脸覆盖率按当前 30% 安全外扩矩形计算。审计画面中的绿色框是参考框，红色框是未匹配的生产框，带框帧示例见 [real-crowd-audit-frame0.jpg](real-crowd-audit-frame0.jpg)。完整带标注视频保存在本地审计目录 `.tmp/crosswalk_real_audit_final.mp4`，仓库不提交视频二进制。

## 重要限制

参考框由 SCRFD 2.5G 在真实视频上逐帧生成，生产检测器也使用 SCRFD 作为主检测器，所以这些数值代表模型一致性和遮挡覆盖回归。它们不等同于独立人工真值准确率。要对目标项目宣称 95% 以上，应把自己的视频逐帧人工修订成真值，再运行 `evaluate_annotations.py`。

## 复现

```bash
python evaluation/annotate_real_video.py \
  path/to/crosswalk_red_car.mp4 \
  --model path/to/2.5g_bnkps.onnx \
  --output-video ../.tmp/crosswalk_audit.mp4 \
  --output-json docs/real-crowd-evaluation.json \
  --score 0.25 \
  --max-frames 120
```

SCRFD 模型来源和许可信息见 [models/README.md](../models/README.md)。

