# 四段多人视频连续审计

本次使用仓库已有的四段公开样例视频，每段连续处理 60 帧。生产配置使用 SCRFD 主检测、YuNet 高置信度补检、检测间隔 1 和 EMA 框平滑。参考框同样由 SCRFD 2.5G 逐帧生成，因此这些数值用于回归与覆盖检查，不是人工真值。

| 视频 | 参考框 | 生产框 | 匹配 | 召回代理 | precision 代理 | 平均 IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| crosswalk_red_car.mp4 | 796 | 794 | 794 | 99.75% | 100.00% | 0.8647 |
| pedestrians_summer_street.mp4 | 434 | 432 | 432 | 99.54% | 100.00% | 0.8431 |
| street_person_in_red.mp4 | 771 | 771 | 771 | 100.00% | 100.00% | 0.8284 |
| yoga_warrior_pose.mp4 | 203 | 203 | 203 | 100.00% | 100.00% | 0.9341 |

四段视频的召回代理值都在 99.54% 以上，precision 代理值均为 100%。这说明默认间隔 1 的检测和去重策略在这些样例上没有出现旧框叠加。

## 计数回归

快速抽帧计数还覆盖了完整视频长度，抽样间隔 5 帧。

| 视频 | 总帧数 | 最大检测人数 | 平均检测人数 | CPU 用时 |
| --- | ---: | ---: | ---: | ---: |
| crosswalk_red_car.mp4 | 600 | 31 | 15.78 | 20.4 秒 |
| pedestrians_summer_street.mp4 | 600 | 30 | 18.45 | 20.63 秒 |
| street_person_in_red.mp4 | 474 | 20 | 13.95 | 13.4 秒 |
| yoga_warrior_pose.mp4 | 374 | 12 | 8.48 | 11.07 秒 |

## 复现

```bash
python benchmark.py path/to/video1.mp4 path/to/video2.mp4 --sample-every 5 --json docs/multi-video-benchmark.json
python evaluation/annotate_real_video.py path/to/video.mp4 --model models/scrfd_2.5g_bnkps.onnx --output-video audit.mp4 --output-json audit.json --score 0.25 --max-frames 60 --detection-interval 1
```

最终验收仍建议把目标视频逐帧人工修订为真值，再运行 `evaluate_annotations.py`。
