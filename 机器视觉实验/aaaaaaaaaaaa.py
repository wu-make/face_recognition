import cv2
from matplotlib import pyplot as plt
img = cv2.imread('wu2.jpg')
img = img[:, :, ::-1]
plt.imshow(img)
plt.show()
