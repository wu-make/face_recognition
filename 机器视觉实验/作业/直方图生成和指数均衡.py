import cv2
from matplotlib import pyplot as plt
# 读取需要均衡化的图片
img = cv2.imread('wu3.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 显示图片
plt.subplot(3, 2, 1)
plt.xticks([])
plt.imshow(img, 'gray')
plt.title('picture-1')

plt.subplot(3, 2, 2)
plt.hist(img.ravel(), 256, [0, 256])
plt.xticks([])
plt.title('picture-2')
# 指数均衡
plt.subplot(3, 2, 3)
plt.xticks([])
img1 = cv2.equalizeHist(img)
plt.title('picture-3')
plt.imshow(img1, 'gray')

plt.subplot(3, 2, 4)
plt.hist(img1.ravel(), 256, [0, 256])
plt.xticks([])
plt.title('picture-4')
plt.show()
