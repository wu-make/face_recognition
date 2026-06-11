import cv2
from matplotlib import pyplot as plt
# 读取需要均衡化的图片
img = cv2.imread('sy7.jpg')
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
# 直方图均衡化
plt.subplot(3, 2, 3)
plt.xticks([])
img1 = cv2.equalizeHist(img)
plt.title('picture-3')
plt.imshow(img1, 'gray')

plt.subplot(3, 2, 4)
plt.hist(img1.ravel(), 256, [0, 256])
plt.xticks([])
plt.title('picture-4')

# 自适应均衡化
plt.subplot(3, 2, 5)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
cl1 = clahe.apply(img)
plt.imshow(cl1, 'gray')
plt.title('picture-5')

plt.subplot(3, 2, 6)
plt.hist(cl1.ravel(), 256, [0, 256])
plt.title('picture-6')
plt.show()
