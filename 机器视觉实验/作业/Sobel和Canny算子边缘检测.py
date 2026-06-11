import cv2
import numpy as np
from matplotlib import pyplot as plt
img = cv2.imread('wu1.jpg')
img = img[:, :, ::-1]
# Sobel算子
plt.subplot(2, 2, 1)
plt.imshow(img)
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1)
sobelx = cv2.convertScaleAbs(sobelx)  # 转回uint8
sobely = cv2.convertScaleAbs(sobely)
sobelxy = cv2.addWeighted(sobelx, 0.5, sobely, 0.5, 0)
plt.subplot(2, 2, 2)
plt.imshow(sobelxy)
edges = cv2.Canny(img, 100, 150) # canny 边缘检测
plt.subplot(2, 2, 3)
plt.imshow(edges, 'gray')
plt.show()
