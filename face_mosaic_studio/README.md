# Face Mosaic Studio

把视频拖进来，选择要遮的区域，点一下预览就能看到结果。所有处理都在本机完成，适合短视频匿名化、课堂录像整理和实验演示。

![整脸马赛克预览](docs/preview-ui.png)

![只遮眼睛](docs/preview-eyes.png)

## 现在能做什么

- 只遮眼睛，使用人脸关键点生成会跟随头部角度变化的白色隐私条。
- 整脸马赛克，会在检测框外扩展安全边界，优先保证脸部边缘不漏遮挡。
- 整个人马赛克，优先使用行人检测，检测不到完整人体时根据人脸位置生成保守的身体区域。
- 预览画面单击某个人脸即可跳过，再单击一次恢复。这个选择会跟随到导出视频。
- 视频读取、检测、预览、导出分线程执行，窗口不会因为视频较长而失去响应。
- 播放位置滑块就是预览进度条。点击或拖动都会立即跳到对应时间，整次拖动会使用一个有序的轻量预览会话，画面会持续跟随中间位置，不会只在松开后显示最后一帧。松开时再做一次准确检测，空格暂停会使正在返回的旧帧失效。拖动期间使用轻量轨迹渲染，完整检测在后台刷新，不会因为 DNN 检测固定间隔而卡住播放。
- 播放速度支持 0.25x 到 3x，并按源视频帧率计算目标速度，例如 30 fps 视频选择 2x 时显示目标 60 fps。1x 会按源帧顺序连续显示，检测间隔之间使用光流补帧。CPU 检测较慢时，2x 以上会按源时钟跳过无法及时处理的帧，不会把检测耗时误算成慢速播放。导出对话框支持 MP4、AVI 和 MKV。
- 默认使用 SCRFD 2.5G，并用 YuNet 做补检和大框二次确认，过滤汽车外观、背景纹理等明显误检。

## 使用

1. 点击“选择视频”。
2. 选择只遮眼睛、整脸或整个人。
3. 想保留某个人时，在预览中的脸上单击。黄色圆点是跳过锚点。
4. 拖动播放位置滑块查看任意位置，拖动过程中画面会持续刷新。普通 CPU 建议保留默认的 15 帧检测间隔，移动很快或需要更密集检测时再调低。
5. 需要直接成片时，点击“导出处理后视频”。
6. 需要人工检查或二次创作时，点击“导出可编辑草稿”。草稿包说明见 [docs/editable-draft.md](docs/editable-draft.md)。三个导出按钮固定在左侧底部，侧栏内容较长时可以独立滚动，不会遮住按钮。

## 可编辑草稿

草稿 ZIP 里包含原视频、当前处理预览、黑底白色隐私遮罩、逐帧 `tracks.jsonl`、`timeline.fcpxml` 和 `media/editable_overlays/`。`editable_overlays` 里的每个 MOV 都只包含一个跟踪目标，是与原视频像素对齐的实心源画面补丁。导入剪映后可以单独选中某个人的遮挡块，直接鼠标拖拽、删除、移动、缩放、调整透明度或撤销，不需要重新添加新的遮挡素材。补丁不依赖透明通道，能避免黑底和画布命中不稳定。具体操作见 [docs/editable-overlays.md](docs/editable-overlays.md)。仓库同时提供 120 帧轻量包 `releases/FaceMosaicStudio-editable-overlays-sample.zip` 和完整 600 帧包 `releases/FaceMosaicStudio-editable-overlays-600f.zip`。安装 ffmpeg 时，预览视频和重新渲染的视频会复用原视频音频。你也可以手工修改逐帧区域后运行 `render_from_draft.py` 重新输出。这样检测漏掉的人可以补上，误检区域也可以删掉。剪映真实三轨道叠加、拖动、音频和 MP4 导出记录见 [docs/jianying-timeline-validation.md](docs/jianying-timeline-validation.md)。独立遮挡块验证见 [docs/editable-overlays-patches-validation.json](docs/editable-overlays-patches-validation.json)。 剪映原生前台鼠标审计见 [docs/jianying-native-ui-validation-2026-12-28.md](docs/jianying-native-ui-validation-2026-12-28.md)。编辑前先锁定 `original.mp4` 轨道，再从时间线选中遮罩块，可以避免画布边角误选底层视频。

## 安装

Python 3.10 或更新版本均可。Windows 可以直接双击 `run.bat`，也可以手动执行

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

## Windows 打包版

在项目目录运行 `build_windows.bat`，会生成 `dist/FaceMosaicStudio.exe` 和 `dist/FaceMosaicStudio-windows-x64.zip`。最新的时间线修正版压缩包作为 [GitHub release asset](https://github.com/wu-make/face_recognition/releases/tag/v2027.01.02-preview-pause-race) 提供，校验值写在发布说明中。仓库内的 ZIP 保留历史版本。

2026-12-29 版本已重新构建。完整的 EXE、预览、导出、可编辑草稿和剪映原生核验记录见 [Windows release validation](docs/windows-release-validation-2026-12-29.md)。最新 EXE、ZIP 下载、连续预览和 MP4 端到端验收见 [exe-final-acceptance-2026-12-29.md](docs/exe-final-acceptance-2026-12-29.md)。
Windows 压缩包内含 `ffmpeg.exe`，直接导出 MP4、AVI 或 MKV 时会复用源视频音频。AVI 会固定视频帧率，避免部分播放器出现帧数异常。
如果下载完整 ZIP 不稳定，仓库的 `releases/FaceMosaicStudio-windows-x64-latest.json` 记录了分片数量和 SHA-256。把分片放在同一目录后运行 `reassemble_latest_package.ps1` 可重新生成完整 ZIP。
三种格式的实际播放、音画同步、黑帧和完整解码检查见 [windows-playback-validation-2026-12-29.md](docs/windows-playback-validation-2026-12-29.md)。

四段真实视频的 1x/2x/3x 连续播放、拖动目标跟随和 CPU 压力结果见 [real-four-playback-stress-2026-12-30.md](docs/real-four-playback-stress-2026-12-30.md)。

剩余三段视频的前台 UI 实测见 [ui-foreground-three-video-test-2026-12-30.md](docs/ui-foreground-three-video-test-2026-12-30.md)，记录了中间帧拖动、反向拖动、速度目标和暂停保持。

## 稳定遮挡说明

检测短暂漏掉一帧时，程序会保留上一帧的人脸框并继续遮挡。完整检测帧暂时失效时，光流会在短时间内接管位置，连续失联后会自动清除轨迹，避免人已经离开画面却留下马赛克。大框会经过 YuNet 二次确认，汽车误检过滤的前后对比见 [docs/false-positive-filter-audit.jpg](docs/false-positive-filter-audit.jpg)。

默认后端是 CPU。若本地 OpenCV 编译了 CUDA 或 OpenVINO，可以通过 `FACE_MOSAIC_BACKEND=cuda` 或 `FACE_MOSAIC_BACKEND=openvino` 选择后端。没有 GPU 时保持默认即可。GPU 后端是加速选项，不是运行前提。时间线拖动会使用有限 LRU 帧缓存，缓存按数量限制，不会把整段视频载入内存。

如果 Windows OpenCV 无法直接解码某些 HEVC 或特殊编码，程序会优先调用压缩包内的 `ffmpeg.exe` 生成临时 H.264 解码代理。原始视频路径仍用于音频复用和可编辑草稿，代理只用于帧读取，不会覆盖原文件。

播放连续性和猪体误检的本轮修复记录见 [playback-smoothness-false-positive-fix-2026-12-29.md](docs/playback-smoothness-false-positive-fix-2026-12-29.md)。

时间线、侧脸补检、空格暂停和最终 Windows EXE 的回归记录见 [playback-seek-sideface-regression-2026-12-30.md](docs/playback-seek-sideface-regression-2026-12-30.md)。

异步检测与连续播放的实测记录也收录在上述报告中，包含连续帧率和拖动响应延迟。

## 测试与评估

样例视频包含 `crosswalk_red_car.mp4`、`pedestrians_summer_street.mp4`、`street_person_in_red.mp4`、`yoga_warrior_pose.mp4`、`busy_intersection.mp4`、`city_traffic_dense.mp4`、`street_dogs_bikes.mp4` 和 `stretching_from_above.mp4`，另有一段不入库的双臂活体视频。连续 60 帧的检测、覆盖和拖动回归见 [docs/multi-video-effect-regression.md](docs/multi-video-effect-regression.md)，重新构建的 Windows EXE 实际窗口测试见 [docs/windows-ui-test-2026-12-26.md](docs/windows-ui-test-2026-12-26.md)。导出格式验证见 [docs/export-validation.md](docs/export-validation.md)。

最新 EXE 四段 MP4 音频、黑帧、连续解码复测见 [ui-export-four-video-audio-rerun-2026-12-30.md](docs/ui-export-four-video-audio-rerun-2026-12-30.md)。复现命令是

最新 EXE 的四段真实视频全片导出报告见 [full-export-four-video-validation-2026-12-31.md](docs/full-export-four-video-validation-2026-12-31.md)。报告覆盖 20,556 帧，包含完整音频、黑屏、时间戳和 FFmpeg 解码检查。导出线程还会保护正常结束时的全黑尾帧，避免成片出现意外黑屏。
对应的 Windows ZIP 发布在 [v2026.12.31-full-export](https://github.com/wu-make/face_recognition/releases/tag/v2026.12.31-full-export)，无法直接下载大文件时可按 `releases/FaceMosaicStudio-windows-x64-latest.json` 的分片清单重组。

```powershell
python evaluation/run_effect_regression.py
```

可编辑草稿的四段视频回归见 [docs/four-video-draft-validation.md](docs/four-video-draft-validation.md)。回归报告中的参考框用于模型一致性对比，不等同于人工逐帧真值。真实项目如果要对外承诺 95% 以上，仍应使用自己的目标视频逐帧标注，再计算 recall、precision 和漏遮挡率。

当前仓库新增了 24 帧的人工审校基准，包含 215 个人脸框、215 个眼部框和 148 个人体框。结果和标注流程见 [docs/manual-annotation-report-v1.md](docs/manual-annotation-report-v1.md)。低清、模糊、15 FPS、跳剪和暗部翻转压力回归见 [docs/stress-regression-v1.md](docs/stress-regression-v1.md)。

## 许可与模型

代码使用 MIT License。检测模型来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，具体文件和校验值见 [models/README.md](models/README.md)。请不要把没有授权的私人视频提交到仓库或测试目录。
## 剪映黑屏尾段修复包

仓库附带一个严格 20 秒的清理工程，解决旧测试工程残留空白时间线导致的黑屏尾段。导入 `releases/Jianying-clean-20s-direct-export-2026-12-27.zip` 后，可以直接打开 `12月27日_clean` 继续编辑。压缩包同时包含剪映原生导出的 MP4。这个 MP4 已在剪映 11.5.5.14461 中直接导出，视频为 600 帧，最后一帧有完整画面，不需要再用 ffmpeg 裁剪。校验详情见 `docs/jianying-solid-patch-ui-validation-2026-12-27.md`。


本轮完整结果汇总见 [docs/multi-video-effect-regression-v2.md](docs/multi-video-effect-regression-v2.md)，Windows 构建脚本会生成 `dist/FaceMosaicStudio-windows-x64.zip`，发布包和 SHA-256 文件放在 `releases/`。

本地双臂活体视频的眼部全长压力回归见 [docs/double-arm-eye-audit-v2.md](docs/double-arm-eye-audit-v2.md)。

扩展真实视频逐帧复核见 [docs/manual-annotation-v2.md](docs/manual-annotation-v2.md)，其中包含远距离小脸、俯视侧脸、多人遮挡和车辆反光负样本。

默认路径保持 CPU 运行，并会对低置信度候选自动做一次人体上下文验证，用来压低车辆玻璃、招牌和反光造成的误检。低配机器如果更看重预览速度，可以设置 `FACE_MOSAIC_VERIFY_LOW_FACES=0` 关闭这一步，代价是复杂反光场景的误检风险会上升。

九段真实视频的 540 个模式样本回归见 [docs/extended-video-audit-v1.md](docs/extended-video-audit-v1.md)。

车辆和建筑反光的 600 帧全片负样本回归见 [docs/city-traffic-negative-audit-v1.md](docs/city-traffic-negative-audit-v1.md)。

新版 EXE 的后台九段视频拖动、导出和草稿审计见 [docs/exe-9-video-preview-audit-v1.md](docs/exe-9-video-preview-audit-v1.md)、[docs/exe-9-video-export-audit-v1.md](docs/exe-9-video-export-audit-v1.md) 和 [docs/exe-9-video-draft-audit-v1.md](docs/exe-9-video-draft-audit-v1.md)。无需打开主窗口即可做基本检查，例如

```powershell
FaceMosaicStudio.exe --headless-preview input.mp4 --seek-frames 0,120,240
FaceMosaicStudio.exe --headless-export input.mp4 output.mp4 --frames 60
FaceMosaicStudio.exe --headless-draft input.mp4 editable.zip --frames 30
```

草稿预览的音频会跟随实际导出的视频时长裁剪。导出完整视频时保留原始音频时钟，导出前缀测试包时不会再留下超出画面的音频尾段。

剪映九段草稿的后台工程审计见 [docs/jianying-9-draft-background-audit-v2.md](docs/jianying-9-draft-background-audit-v2.md)。
带音频视频的草稿同步回归见 [docs/audio-sync-regression-v2.md](docs/audio-sync-regression-v2.md)。



最新 EXE 四段视频 UI 实测见 [docs/windows-ui-four-video-validation-2026-12-29.md](docs/windows-ui-four-video-validation-2026-12-29.md)。

2026-12-30 针对双臂活体视频的口罩、反光和器械遮挡补丁见 [docs/dual-arm-eye-regression-2026-12-30.md](docs/dual-arm-eye-regression-2026-12-30.md)。SCRFD 低分框只有在 YuNet 强确认或已经建立的人脸轨迹上才会进入遮挡，轨迹短暂失去检测时由光流继续跟随。截图对应的第 528 帧现在能覆盖中间手术人员和右侧人员，猪体与机械臂没有生成隐私区域。新的 Windows 包校验值记录在 `releases/FaceMosaicStudio-windows-x64-latest.json`。

2027-01-02 的预览修正版把拖动会话、暂停失效代次和源帧时钟一起回归，报告见 [docs/preview-drag-clock-regression-2027-01-02.md](docs/preview-drag-clock-regression-2027-01-02.md)。CPU-only 机器建议先用默认检测间隔预览，导出时可将检测间隔设为 2 到 5，让光流在检测帧之间保持人脸框。检测间隔只影响预览和导出速度，不会改变可编辑草稿里的逐帧轨迹格式。
v8 EXE 的双臂活体前台时间线、倍速、空格暂停和 MP4/AVI/MKV 导出验收见 [docs/foreground-v8-validation-2027-01-02.md](docs/foreground-v8-exports/foreground-v8-validation-2027-01-02.md)。
双臂视频 1185 帧连续处理结果见 [docs/dual-arm-eye-sequential-2026-12-30.json](docs/dual-arm-eye-sequential-2026-12-30.json)。

更多动物、遮挡和极小人脸真实视频回归见 [more-video-animal-occlusion-audit-2026-12-29.md](docs/more-video-animal-occlusion-audit-2026-12-29.md)。本轮增加了人体框上半部和面积约束，并在固定光流点失败时使用 Shi-Tomasi 特征点补偿。


