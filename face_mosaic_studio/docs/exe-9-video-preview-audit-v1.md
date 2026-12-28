# 新版 EXE 九段视频拖动预览审计

测试通过新版 `FaceMosaicStudio.exe` 的后台 `--headless-preview` 入口完成。每段视频按真实帧数选择 5 个有效位置，逐个请求并检查返回帧序列。测试没有显示桌面窗口。

| 视频 | 请求位置是否全部返回 |
|---|---:|
| `crosswalk_red_car` | 通过 |
| `pedestrians_summer_street` | 通过 |
| `street_person_in_red` | 通过 |
| `yoga_warrior_pose` | 通过 |
| `busy_intersection` | 通过 |
| `city_traffic_dense` | 通过 |
| `street_dogs_bikes` | 通过 |
| `stretching_from_above` | 通过 |
| `double_arm_live` | 通过 |

拖动请求不再只保留最后一帧，队列按顺序返回有效帧。完整数据见 [exe-9-video-preview-audit-v1.json](exe-9-video-preview-audit-v1.json)。
