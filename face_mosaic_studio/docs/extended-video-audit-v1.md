# 九段真实视频 CPU 回归

本轮加入四段新的公开 Pexels 视频，并保留四段原始多人视频和用户本地双臂活体视频。每段均匀抽取 30 帧，眼部和整脸模式分别处理，共 540 个模式样本。

| 视频 | 眼部 FPS | 整脸 FPS | 眼部有人脸但无区域 | 整脸有人脸但无区域 | 异常 |
|---|---:|---:|---:|---:|---:|
| `crosswalk_red_car` | 5.36 | 6.12 | 0 | 0 | 0 |
| `pedestrians_summer_street` | 5.18 | 5.69 | 0 | 0 | 0 |
| `street_person_in_red` | 5.37 | 6.18 | 0 | 0 | 0 |
| `yoga_warrior_pose` | 6.34 | 6.54 | 0 | 0 | 0 |
| `busy_intersection` | 5.57 | 5.53 | 0 | 0 | 0 |
| `city_traffic_dense` | 5.44 | 5.28 | 0 | 0 | 0 |
| `street_dogs_bikes` | 6.21 | 6.43 | 0 | 0 | 0 |
| `stretching_from_above` | 7.38 | 7.39 | 0 | 0 | 0 |
| `double_arm_live` | 6.39 | 5.19 | 0 | 0 | 0 |

交通高架视频是反光负样本，30 个抽样帧的眼部和整脸输出都是 0 个区域。新版本禁用了模型可用时的 Haar 兜底，并对低置信度候选增加了 YuNet、人体上下文和场景先验联合确认。人体上下文验证默认开启，只对低置信度候选执行。低配机器可设置 `FACE_MOSAIC_VERIFY_LOW_FACES=0` 关闭它以换取更低延迟。

这张表统计的是处理稳定性和空区域行为。抽样帧不能代替全视频人工精确率，完整机器数据见 [extended-video-audit-v1.json](extended-video-audit-v1.json)。
