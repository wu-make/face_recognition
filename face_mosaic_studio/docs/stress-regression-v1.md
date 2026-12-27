# CPU 压力回归 v1

本轮使用 4 个变体视频，每个模式连续处理 30 帧。默认路径为 CPU，不依赖显卡。

| 视频 | 模式 | 处理 FPS | 有效遮挡帧比例 | 平均区域数 | 最大区域数 | 异常 |
|---|---|---:|---:|---:|---:|---:|
| `crosswalk_lowres_blur` | eyes | 8.54 | 100.00% | 11.97 | 13 | 0 |
| `crosswalk_lowres_blur` | face | 8.59 | 100.00% | 11.97 | 13 | 0 |
| `crosswalk_lowres_blur` | person | 5.99 | 100.00% | 7.87 | 9 | 0 |
| `pedestrians_vfr_like` | eyes | 6.99 | 100.00% | 7.40 | 12 | 0 |
| `pedestrians_vfr_like` | face | 7.86 | 100.00% | 7.40 | 12 | 0 |
| `pedestrians_vfr_like` | person | 5.87 | 100.00% | 5.67 | 8 | 0 |
| `street_jumpcut` | eyes | 5.66 | 100.00% | 13.93 | 17 | 0 |
| `street_jumpcut` | face | 6.33 | 100.00% | 13.93 | 17 | 0 |
| `street_jumpcut` | person | 5.10 | 100.00% | 10.47 | 13 | 0 |
| `yoga_dark_flip` | eyes | 6.17 | 100.00% | 2.37 | 4 | 0 |
| `yoga_dark_flip` | face | 6.50 | 100.00% | 2.37 | 4 | 0 |
| `yoga_dark_flip` | person | 5.20 | 100.00% | 3.63 | 6 | 0 |

## 变体说明

- `crosswalk_lowres_blur` 检查低分辨率和模糊。
- `pedestrians_vfr_like` 检查 15 FPS 素材。
- `street_jumpcut` 检查删除片段后的时间跳变。
- `yoga_dark_flip` 检查暗部和水平翻转。

所有案例均无异常，遮挡区域在每个检查帧都非空。CPU 处理速度约为 4.18～8.61 FPS，属于后台处理和逐帧预览能力，不能承诺在无 GPU 的机器上以 30 FPS 全速播放。
