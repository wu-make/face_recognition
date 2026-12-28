# 扩展真实视频逐帧复核 v2

本轮增加了四段公开多人视频和一段用户本地双臂活体视频。每段选择 6 个时间点，共 30 个逐帧检查点。绿色候选框逐帧放大复核，交通高架视频被作为负样本检查反光误检。

公开片段来自 Pexels，原始链接和许可说明见 [Pexels sample attribution](https://github.com/aparsoft/yolo-streamlit-detection-tracking/blob/main/videos/ATTRIBUTION.md)。本仓库只提交标注和评估结果，不提交视频文件。用户本地视频只在本机读取。

| 场景 | 检查帧 | 人脸真值框 | 说明 |
|---|---:|---:|---|
| `busy_intersection` | 6 | 44 | 远距离行人、交叉遮挡 |
| `city_traffic_dense` | 6 | 0 | 车辆、挡风玻璃和强反光负样本 |
| `street_dogs_bikes` | 6 | 95 | 小脸、行人和自行车混杂 |
| `stretching_from_above` | 6 | 59 | 俯视角、姿态变化、侧脸 |
| `double_arm_live` | 6 | 13 | 医疗设备、人体模型、口罩和遮挡 |

## 结果

| 指标 | 结果 |
|---|---:|
| 人脸标注框 | 211 |
| 生产预测框 | 210 |
| IoU 0.30 匹配 | 210 |
| proposal-assisted 召回率 | 99.53% |
| proposal-assisted 精确率 | 100.00% |
| 平均匹配 IoU | 0.3937 |
| 车辆反光负样本误检 | 0 / 6 帧（抽查） |

完整结果见 [manual-evaluation-v2.json](manual-evaluation-v2.json)，原始标注见 [manual_annotations_v2.json](../evaluation/manual_annotations_v2.json)。

## 解释和边界

这套 v2 标注采用检测候选框辅助后逐帧放大复核，适合回归测试和发现误检。它不能替代独立人工从空白画框的金标准，因此不能单独作为通用准确率承诺。眼部模式仍使用现有独立人工集和双臂视频全片审计，新增视频的 face 模式结果主要用于检测器和反光过滤回归。

本轮发现的汽车挡风玻璃误检来自模型不可用时的 Haar 备用路径。模型可用时现在保留 SCRFD 和 YuNet 的负判定，不再回落到 Haar，负样本六个检查点均恢复为零框。

随后又对 `city_traffic_dense.mp4` 做了 600 帧全片负样本审计，眼部和整脸模式均为 0 个输出区域，结果见 [city-traffic-negative-audit-v1.md](city-traffic-negative-audit-v1.md)。
