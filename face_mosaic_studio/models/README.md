# 检测模型

`face_detection_yunet_2023mar.onnx` 来自 OpenCV Zoo 的 YuNet 人脸检测模型。

- 来源
  <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
- 下载地址
  <https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx>
- SHA-256
  `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`

项目代码在没有该文件时会自动回退到 OpenCV 自带的 Haar cascade。仓库保留模型文件，是为了让首次运行不依赖网络。

高覆盖模式会先在最多 1280 像素宽度上检测，再用 640 像素宽度补检远处小脸，并合并非重叠结果。检测器阈值和补检策略在 `processor.py` 中维护，便于根据目标素材重新评估 precision 与 recall。
