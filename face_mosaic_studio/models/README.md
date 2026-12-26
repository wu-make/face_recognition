# 检测模型

`face_detection_yunet_2023mar.onnx` 来自 OpenCV Zoo 的 YuNet 人脸检测模型。

`scrfd_2.5g_bnkps.onnx` 是高覆盖模式使用的 SCRFD 2.5G 五点关键点模型，文件约 3.3 MB。模型文件来自 [RuteNL/SCRFD-face-detection-ONNX](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX)，模型卡标注 Apache-2.0，原始模型和指标见 [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)。

- 来源
  <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
- 下载地址
  <https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx>
- SHA-256
  `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`

项目代码在没有该文件时会自动回退到 OpenCV 自带的 Haar cascade。仓库保留模型文件，是为了让首次运行不依赖网络。

高覆盖模式优先运行 SCRFD 640 输入，再用 YuNet 1280 像素宽度补检高置信度空间缺口，并合并非重叠结果。检测器阈值和补检策略在 `processor.py` 中维护，便于根据目标素材重新评估 precision 与 recall。
