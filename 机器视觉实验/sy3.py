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
plt.subplot(2, 2, 1)
plt.imshow(img1)
plt.title('picture-1')

# 图像的灰度化
plt.subplot(2, 2, 2)
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
plt.imshow(img_gray, cmap='gray')
plt.title('picture-2')

# 将图像拆分为RGB通道
b, g, r = cv2.split(img)
# 将绿色和蓝色通道设置为零
b = np.zeros_like(b)
g = np.zeros_like(g)
# 合并三个通道
red_image = cv2.merge((b, g, r))
red_image = red_image[..., ::-1]
# 显示只含有红色通道的图像
plt.subplot(2, 2, 3)
plt.imshow(red_image)
plt.title('picture-3')

# 将图像拆分为RGB通道
b1, g1, r1 = cv2.split(img)
# 将绿色和蓝色通道设置为零
r1 = np.zeros_like(r1)
g1 = np.zeros_like(g1)
# 合并三个通道
bule_image = cv2.merge((b1, g1, r1))
bule_image = bule_image[..., ::-1]
# 显示只含有红色通道的图像
plt.subplot(2, 2, 4)
plt.imshow(bule_image)
plt.title('picture-4')
plt.show()
