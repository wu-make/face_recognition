import cv2
from matplotlib import pyplot as plt
# 读取带有椒盐噪声的的图片
img = cv2.imread('wu2.jpg')
plt.subplot(2, 2, 1)
plt.imshow(img)
# 中值滤波
img2 = cv2.medianBlur(img, 5)
plt.subplot(2, 2, 2)
plt.imshow(img2)
# 均值滤波
plt.subplot(2, 2, 3)
img3 = cv2.blur(img, (3, 3))
plt.imshow(img3)
plt.show()
