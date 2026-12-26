# Face Mosaic Studio

把视频拖进来，选择要遮的区域，点一下预览就能看到结果。所有处理都在本机完成，适合做短视频匿名化、课堂录像整理和实验演示。

![整脸马赛克预览](docs/preview-ui.png)

![只遮眼睛](docs/preview-eyes.png)

## 现在能做什么

- 只遮眼睛，使用 YuNet 的眼睛关键点生成会跟随头部角度变化的白色隐私条。
- 整脸马赛克，会在检测框外扩展安全边界，优先保证脸部边缘不漏遮挡。
- 整个人马赛克，优先使用 HOG 行人检测，检测不到完整人体时根据人脸位置生成保守的身体区域。
- 预览画面单击某个人脸即可跳过，再单击一次恢复。这个选择会跟随到导出视频。
- 视频读取、检测、预览、导出分线程执行，窗口不会因为视频较长而失去响应。
- 播放位置滑块就是预览进度条，拖动过程中会持续刷新对应的处理画面，播放速度支持 0.25x 到 3x。
- 导出对话框支持 MP4、AVI 和 MKV，保存地址由用户选择。
- 默认使用 SCRFD 2.5G，并用 YuNet 做补检和大框二次确认。大框只有在两个检测器都支持时才保留，能过滤汽车外观这类明显误检。两个 ONNX 模型都放在 `models/`，首次运行不依赖下载。

## 截图

![整个人马赛克](docs/preview-person.png)

## 安装

Python 3.10 或更新版本均可。Windows 可以直接双击 `run.bat`，也可以手动执行

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

## 使用

1. 点击“选择视频”。
2. 选择只遮眼睛、整脸或整个人。
3. 想保留某个人时，在预览中的脸上单击。黄色圆点是跳过锚点。
4. 拖动播放位置滑块查看任意位置，拖动过程中画面会持续刷新。再调整播放速度和马赛克颗粒。人多或移动快时建议保持检测间隔为 1。
5. 选择导出格式和保存地址，再点击“导出处理后视频”。检测间隔默认是 1，机器较慢时可以改为 2。

## Windows 打包版

安装 Python 和依赖后，在项目目录运行 `build_windows.bat`。脚本会生成 `dist/FaceMosaicStudio.exe` 和 `dist/FaceMosaicStudio-windows-x64.zip`。解压后双击 exe 即可使用，模型已经打包进单文件程序。

仓库也附带了已经验证过的压缩包，可直接下载 [FaceMosaicStudio-windows-x64.zip](releases/FaceMosaicStudio-windows-x64.zip)。SHA-256 校验值在同目录的 `.sha256` 文件中。

## 多人测试

我们用公开的 Pexels 样例短片做了抽样测试。`crosswalk_red_car.mp4`、`pedestrians_summer_street.mp4`、`street_person_in_red.mp4` 和 `yoga_warrior_pose.mp4` 的抽样帧中，最大检测人数分别为 31、30、20 和 12。复现方法和素材来源在 [docs/test-videos.md](docs/test-videos.md)，运行脚本是

```bash
python benchmark.py path/to/video.mp4
```

这组数字用于确认多人场景没有明显退化，不是带标注数据集上的准确率。带真值的合成回归结果和运行方式见 [docs/annotated-evaluation.md](docs/annotated-evaluation.md)。OpenCV Zoo 公布的 YuNet WIDER Face AP 是 easy 0.884、medium 0.866、hard 0.750，因此这里不会把模型宣传成“任何视频都能达到 95%”。真实项目如果要对外承诺 95% 以上，需要用自己的目标视频逐帧标注，再计算 recall、precision 和漏遮挡率。正面、近正面和中等尺寸人脸是当前版本的强项，极小脸、重度遮挡、背对镜头和极暗画面仍然可能漏检。模型指标和测试说明见 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)。

真实多人视频的连续 120 帧跟踪审计见 [docs/real-crowd-evaluation.md](docs/real-crowd-evaluation.md)，四段样例视频的 60 帧逐帧审计见 [docs/multi-video-audit-60.md](docs/multi-video-audit-60.md)。

本次发布还增加了眼部和整脸模式的实时回归报告 [docs/multi-video-effect-regression.md](docs/multi-video-effect-regression.md)。四段视频各抽取 60 帧，并在 0%、25%、50%、75%、90% 位置测试拖动预览。YuNet 确认后的参考子集召回代理为 0.9951 至 1.0000，马赛克覆盖均值为 0.9995 至 1.0000，拖动目标的 P95 延迟约 233 至 312 ms。参考标签用于回归对比，不等同于人工真值。

## 许可与模型

代码使用 MIT License。YuNet 模型来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，具体文件和校验值见 [models/README.md](models/README.md)。请不要把没有授权的私人视频提交到仓库或测试目录。



## 稳定遮挡说明

检测短暂漏掉一帧时，程序会保留上一帧的人脸框并继续遮挡。完整检测帧暂时失效时，光流会在短时间内接管位置，连续失联后会自动清除轨迹，避免人已经离开画面却留下马赛克。`docs/false-positive-filter-audit.jpg` 展示了汽车误检在二次确认前后的对比。
