# 测试素材

仓库不直接提交视频文件，避免把几十 MB 的素材塞进 Git。下面这组短片来自一个公开的 Pexels 样例发布页，适合复现拥挤街景测试。

样例下载页

<https://github.com/aparsoft/yolo-streamlit-detection-tracking/releases/tag/sample-videos>

其中使用过的文件如下。

| 视频 | 抽样帧数 | 最大检测人脸 | 抽样平均人脸 |
| --- | ---: | ---: | ---: |
| `crosswalk_red_car.mp4` | 60 | 18 | 12.65 |
| `pedestrians_summer_street.mp4` | 60 | 20 | 12.93 |
| `street_person_in_red.mp4` | 48 | 16 | 11.23 |
| `yoga_warrior_pose.mp4` | 38 | 10 | 5.95 |

这些数字是“每 10 帧取一帧的人脸数量”统计，用来确认十几人同框时检测器没有退化。当前版本启用 YuNet 的 1280 像素主检测和 640 像素补检，并对短暂漏检保留最近安全区域。它们不是带标注数据集上的 precision 或 recall，因此不能直接等同于“准确率 95%”。逐帧标注评估请看 [annotated-evaluation.md](annotated-evaluation.md)。

运行方式

```bash
python benchmark.py path/to/crosswalk_red_car.mp4 path/to/pedestrians_summer_street.mp4
```
