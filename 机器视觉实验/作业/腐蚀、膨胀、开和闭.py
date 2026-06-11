import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('wu1.jpg')

kernel = np.ones((5, 5), np.uint8)
wu_1 = cv2.erode(img, kernel)

kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)) # 矩形结构
wu_2 = cv2.dilate(img, kernel2)
img1 = cv2.imread('wu2.jpg')
kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
wu_3 = cv2.morphologyEx(img1, cv2.MORPH_OPEN, kernel1)
wu_4 = cv2.morphologyEx(img1, cv2.MORPH_CLOSE, kernel1)
a = [img, wu_1, wu_2, img1, wu_3, wu_4]
for i in range(0, 6):
    plt.subplot(2, 3, i+1)
    plt.imshow(a[i])
plt.show()
