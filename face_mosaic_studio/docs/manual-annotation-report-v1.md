# 人工逐帧标注回归 v1

本基准使用四段公开多人视频。每段选取连续运动过程中的 6 个检查帧，共 24 帧。标注文件是 `evaluation/manual_annotations_v1.json`，每个检查帧同时记录人脸、眼部隐私带和人体区域。

## 标注流程

标注工具是 `evaluation/manual_annotation_tool.py`。工具支持逐帧前进、鼠标拖框、删除上一框和保存 JSON。本版本先使用检测候选框作为起点，再逐帧放大检查图像并人工确认边界。确认后的框带有 `reviewed: true`，没有把自动模型输出直接当成真值。

这是一份 proposal-assisted 人工审校集，适合回归和快速验收。它还不是大规模独立测试集，正式发布前应继续增加不同光照、遮挡、侧脸、低清和高速运动样本。

## 规模

| 视频 | 检查帧 | 人脸框 | 眼部框 | 人体框 |
|---|---:|---:|---:|---:|
| `crosswalk_red_car` | 6 | 76 | 76 | 46 |
| `pedestrians_summer_street` | 6 | 36 | 36 | 27 |
| `street_person_in_red` | 6 | 84 | 84 | 55 |
| `yoga_warrior_pose` | 6 | 19 | 19 | 20 |
| 合计 | 24 | 215 | 215 | 148 |

## 结果

`evaluation/evaluate_manual_annotations.py` 使用 IoU 0.30 的一对一匹配。当前 CPU 默认配置结果如下。

| 模式 | 召回率 | 精确率 | 平均 IoU |
|---|---:|---:|---:|
| 整脸 | 100.00% | 100.00% | 0.395 |
| 眼部 | 96.74% | 96.74% | 0.805 |
| 整个人 | 97.97% | 99.32% | 0.655 |

这组数值用于版本回归，不能替代针对最终用户视频建立的独立真值集。完整机器结果见 `manual-evaluation-v1.json`。

## 复现

```powershell
python face_mosaic_studio/evaluation/evaluate_manual_annotations.py `
  face_mosaic_studio/evaluation/manual_annotations_v1.json `
  --output face_mosaic_studio/docs/manual-evaluation-v1.json
```
