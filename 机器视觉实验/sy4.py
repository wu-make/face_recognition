import cv2
import numpy as np
from matplotlib import pyplot as plt
# 捕捉一张机械臂拍摄图片
cap = cv2.VideoCapture(0)
while 1:
    # 获得图片
    ret, frame = cap.read()
    # 展示图片
    cv2.imshow("capture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        # 存储图片q
        cv2.imwrite("wu2.jpg", frame)
        break
cap.release()
cv2.destroyAllWindows()
# 读取拍摄的图片
img = cv2.imread('wu2.jpg')
# 显示图片
img1 = img[..., ::-1]
plt.subplot(3, 2, 1)
plt.imshow(img1)
plt.title('picture-1')

# 按照指定的宽度、高度缩放图片
img2 = cv2.resize(img, (200, 200))
img2 = img2[..., ::-1]
plt.subplot(3, 2, 2)
plt.imshow(img2)
plt.title('picture-2')

# 按照比例缩放，如 x,y 轴均放大一倍
res2 = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
res2 = res2[:, :, ::-1]
plt.subplot(3, 2, 3)
plt.imshow(res2)
plt.title('picture-3')

# 翻转图片
dst = cv2.flip(img, 1)
dst = dst[:, :, ::-1]
plt.subplot(3, 2, 4)
plt.imshow(dst)
plt.title('picture-4')

rows, cols = img.shape[:2]
# 定义平移矩阵，需要是 numpy 的 float32 类型
# x 轴平移 100，y 轴平移 50
M = np.float32([[1, 0, 100], [0, 1, 50]])
# 用仿射变换实现平移
dst = cv2.warpAffine(img, M, (cols, rows))
dst = dst[:, :, ::-1]
plt.subplot(3, 2, 5)
plt.imshow(dst)
plt.title('picture-5')

# 60°旋转图片并缩小一半
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), 60, 0.5)
dst1 = cv2.warpAffine(img, M, (cols, rows))
dst1 = dst1[:, :, ::-1]
plt.subplot(3, 2, 6)
plt.imshow(dst1)
plt.title('picture-6')
plt.show()
