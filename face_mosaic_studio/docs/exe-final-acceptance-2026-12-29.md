# Windows EXE and ZIP final acceptance

验收日期为 2026-12-29。测试从 GitHub 主分支下载并重组 78 个 ZIP 分片，随后运行重组包中的 EXE。整个验收使用无窗口 headless smoke 路径，避免占用用户桌面。

## 包校验
- EXE SHA-256 `232a7d6bd9b9652a125e4fa796dddc5afe87371ea5b794a554aeb680e41c1330`
- ZIP SHA-256 `462cd7d318feeed2eea25a918720182458d6cba146c64bae4a461463f0b95746`
- ZIP 大小 `77,186,873` 字节
- GitHub 远端重组哈希与本地包一致

## 连续预览和拖动

| 视频 | 模式 | 返回帧 | 结果 |
| --- | --- | --- | --- |
| pig_face | face | [0, 30, 60] | 通过 |
| eyes_eyes | eyes | [0, 30, 60] | 通过 |
| dual_eyes | eyes | [0, 30, 60] | 通过 |
| lap_face | face | [0, 30, 60] | 通过 |
| system_person | person | [0, 30, 60] | 通过 |

## MP4 导出

| 视频 | 写入帧数 | 解码帧数 | 音频 | 黑帧 | 结果 |
| --- | ---: | ---: | --- | ---: | --- |
| pig | 60 | 60 | 有 | 0 | 通过 |
| eyes | 60 | 60 | 有 | 0 | 通过 |
| dual_user | 60 | 60 | 有 | 0 | 通过 |
| lap | 60 | 60 | 有 | 0 | 通过 |
| system | 60 | 60 | 有 | 0 | 通过 |

## 结论

最新 EXE 能启动、加载这些视频、连续返回拖动目标帧并完成带音频的 MP4 导出。CPU 机器上检测耗时会随分辨率和模型候选数量变化，1 倍速保持源帧顺序，检测间隔之间使用跟踪补帧。对 OpenCV 无法直接解码的编码，程序会尝试用随包 ffmpeg 创建临时 H.264 解码代理，原视频仍用于保留音频和生成可编辑草稿。

## Sequential detector audit

- Eye video processed sequentially for 341 frames and retained one eye region on every frame.
- Pig/endoscopic video sampled for 120 frames and produced zero privacy regions.
- The 1x playback queue test returned consecutive source indices with unique difference `[1]`.
