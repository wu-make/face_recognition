# Face Recognition

这里放一些人脸识别和机器视觉实验。现在最完整、最容易直接运行的是 `face_mosaic_studio`，它是一个本地视频隐私处理工具。

![只遮眼睛的实时预览](face_mosaic_studio/docs/preview-eyes.png)

## Face Mosaic Studio

把视频导入桌面窗口，选择只遮眼睛、整脸马赛克或整个人马赛克。预览里单击某个人脸可以暂时跳过处理，再单击一次恢复。导出时仍然使用同一组选择。

检测器默认使用 SCRFD 2.5G，并用 YuNet 补充高置信度空间缺口。模型已经放在项目目录中，Windows 安装完依赖就能运行。读取、检测和导出分线程处理，十几个人同框也可以同时处理。

```bash
cd face_mosaic_studio
python -m venv .venv
# Windows
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Windows 用户也可以直接双击 `face_mosaic_studio/run.bat`。

如果希望完全不安装 Python，可以在 `face_mosaic_studio` 目录运行 `build_windows.bat`，得到 `dist/FaceMosaicStudio-windows-x64.zip`。解压后直接双击 `FaceMosaicStudio.exe`。

也可以下载最新的 [Windows 修正版发布包](https://github.com/wu-make/face_recognition/releases/tag/v2027.01.02-preview-pause-race)，校验值见发布说明。仓库内仍保留历史压缩包。

2026-12-29 重新构建的 EXE、CPU 无窗口预览、导出和可编辑草稿检查见 [Windows release validation](face_mosaic_studio/docs/windows-release-validation-2026-12-29.md)。
发布包内含 `ffmpeg.exe`，直接导出 MP4、AVI 和 MKV 时会保留源视频音频。 最新包也提供了 16 个分片和校验合并脚本，详见 `face_mosaic_studio/releases/FaceMosaicStudio-windows-x64-latest.json` 和 `face_mosaic_studio/reassemble_latest_package.ps1`。
三种格式的实际播放、音画同步、黑帧和完整解码检查见 [播放验证报告](face_mosaic_studio/docs/windows-playback-validation-2026-12-29.md)。

默认开启高覆盖检测。它会用 SCRFD 2.5G 主检测、YuNet 补检与大框二次确认，再配合短时光流跟踪，减少远处小脸漏检、汽车误检与框抖动。整脸模式还会扩大隐私边界，眼部模式优先使用五点关键点生成白条。

播放位置滑块和预览进度合并为一个控件，拖动过程中会逐个刷新对应的处理画面。播放速度按源视频帧率计算目标速度，例如 30 fps 视频选择 2x 时显示目标 60 fps。CPU 检测较慢时会以可达到的实时速度运行，不会人为重复等待。左侧三个导出按钮固定在底部，侧栏内容可以独立滚动。导出对话框支持 MP4、AVI 和 MKV。

公开样例抽帧结果是 `crosswalk_red_car` 最多 31 张脸，`pedestrians_summer_street` 最多 30 张脸，`street_person_in_red` 最多 20 张脸，`yoga_warrior_pose` 最多 12 张脸。带真值的合成回归结果是整脸召回率 100%、整脸隐私区域覆盖率 100%、眼部白条覆盖率 100%。这些是对应测试素材的结果，不代表所有真实视频都能达到同样数值。

更多说明、截图、测试视频来源和带标注评估在 [face_mosaic_studio/README.md](face_mosaic_studio/README.md)、[docs/test-videos.md](face_mosaic_studio/docs/test-videos.md) 和 [docs/annotated-evaluation.md](face_mosaic_studio/docs/annotated-evaluation.md)。

真实多人视频逐帧审计在 [docs/real-crowd-evaluation.md](face_mosaic_studio/docs/real-crowd-evaluation.md)。该报告使用 SCRFD 参考框进行模型一致性和遮挡覆盖回归，最终项目验收仍应使用人工修订的目标视频真值。

四段样例视频的连续 60 帧对照结果见 [docs/multi-video-audit-60.md](face_mosaic_studio/docs/multi-video-audit-60.md)。默认检测间隔为 1，逐帧检测和 EMA 平滑同时保留实时性与稳定性。

最新的眼部和整脸实时拖动回归见 [docs/multi-video-effect-regression.md](face_mosaic_studio/docs/multi-video-effect-regression.md)。

剩余三段视频的最新前台 UI 回归见 [docs/ui-foreground-three-video-test-2026-12-30.md](face_mosaic_studio/docs/ui-foreground-three-video-test-2026-12-30.md)，包含中间帧拖动、反向拖动、1x/2x/3x 速度和空格暂停。

重新构建的 Windows EXE 已在四段样例视频上做过实际窗口测试，记录见 [docs/windows-ui-test-2026-12-26.md](face_mosaic_studio/docs/windows-ui-test-2026-12-26.md)。报告同时记录误检、漏检、覆盖率、处理延迟和拖动路径是否按序到达。预览拖动时使用有限队列逐个显示中间位置，松开滑块后优先处理最终请求。仓库内的压缩包对应这份回归后的源码。
MP4、AVI 和 MKV 的保存地址、编码和重新打开结果见 [导出验证报告](face_mosaic_studio/docs/export-validation.md)。

最新 EXE 四段真实视频的 MP4 音频、黑帧、连续解码复测见 [四段导出复测报告](face_mosaic_studio/docs/ui-export-four-video-audio-rerun-2026-12-30.md)。

最新 CPU-only EXE 的四段真实视频全片导出验收见 [2026-12-31 全片导出报告](face_mosaic_studio/docs/full-export-four-video-validation-2026-12-31.md)。本次共处理 20,556 帧，四个输出均保留 AAC 音频，帧数一致、黑屏帧为 0、时间戳连续并通过 FFmpeg 全片解码。
新 ZIP 发布地址为 [v2026.12.31-full-export](https://github.com/wu-make/face_recognition/releases/tag/v2026.12.31-full-export)，仓库也保留分片和 SHA-256 清单。

检测短暂漏掉一帧时，程序会沿用上一帧位置继续遮挡。完整检测帧短时失效时，光流跟踪接管，连续失联后自动清除，避免人物离开后残留马赛克。汽车误检过滤的前后对比见 [docs/false-positive-filter-audit.jpg](face_mosaic_studio/docs/false-positive-filter-audit.jpg)。

## 旧实验

根目录和 `机器视觉实验/`、`utils/` 里保留了之前的人脸识别脚本。它们需要的依赖和新工具分开，互不覆盖。

## 许可

新工具代码使用 MIT License。检测模型的来源和校验值见 [face_mosaic_studio/models/README.md](face_mosaic_studio/models/README.md)。测试视频不随仓库提交，请使用有授权的素材。

需要人工补遮或继续剪辑时，点击“导出可编辑草稿”。草稿包说明和逐帧修订方法见 [可编辑草稿说明](face_mosaic_studio/docs/editable-draft.md)，验证报告见 [草稿验证报告](face_mosaic_studio/docs/editable-draft-validation.json)。独立遮挡块现在使用可直接命中的实心源画面补丁，剪映中可单独拖拽、缩放、删除和撤销，说明见 [独立遮挡块说明](face_mosaic_studio/docs/editable-overlays.md)，600 帧多人回归见 [补丁验证报告](face_mosaic_studio/docs/editable-overlays-patches-validation.json)。

四段样例视频的可编辑草稿回归见 [docs/four-video-draft-validation.md](face_mosaic_studio/docs/four-video-draft-validation.md)，包含遮罩同步、逐帧修订和音频复用验证。

这份草稿回归使用四段真实样例的完整帧数，另加一份 AAC 音频副本。预览、黑白遮罩和 `tracks.jsonl` 在五个案例中逐帧一致，剪映专业版 11.5.5.14461 已实测导入原视频、预览和遮罩三个素材。带音频案例的预览与手工修订输出保留 AAC，报告还记录了去除 `-shortest` 后的尾帧同步修复。


最新 EXE 四段视频的时间线、倍速和草稿按钮实测见 [windows-ui-four-video-validation-2026-12-29.md](face_mosaic_studio/docs/windows-ui-four-video-validation-2026-12-29.md)。

最新 v8 EXE 的双臂活体前台拖动、1x/2x/3x、空格暂停以及 MP4/AVI/MKV 实际导出见 [foreground-v8-validation-2027-01-02.md](face_mosaic_studio/docs/foreground-v8-exports/foreground-v8-validation-2027-01-02.md)。本轮同时修复了暂停后旧 seek 包覆盖画面，以及侧脸候选身体上下文未初始化导致导出中止的问题。


