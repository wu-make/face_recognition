import cv2
from matplotlib import pyplot as plt
import random
# 捕捉一张机械臂拍摄图片
# cap = cv2.VideoCapture(0)
# while 1:
#     # 获得图片
#     ret, frame = cap.read()
#     # 展示图片
#     cv2.imshow("capture", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         # 存储图片q
#         cv2.imwrite("wu2.jpg", frame)
#         break
# cap.release()
# cv2.destroyAllWindows()
# 读取拍摄的图片
image = cv2.imread('wu2.jpg')
image = image[..., ::-1]
# 定义椒盐噪声函数
def pepper_and_salt(img, percentage):
    num = int(percentage * img.shape[0] * img.shape[1])  # 椒盐噪声点数量
    random.randint(0, img.shape[0])
    img2 = img.copy()
    for i in range(num):
        X = random.randint(0, img2.shape[0] - 1)  # 从0到图像长度之间的一个随机整数,因为是闭区间所以-1
        Y = random.randint(0, img2.shape[1] - 1)
        if random.randint(0, 1) == 0:  # 黑白色概率55开
            img2[X, Y] = (255, 255, 255)  # 白色
        else:
            img2[X, Y] = (0, 0, 0)  # 黑色
    return img2
# 添加椒盐噪声图像
img = pepper_and_salt(image, 0.02)
plt.subplot(3, 2, 1)
plt.imshow(img)
plt.title('picture-1')
cv2.imwrite('wu1.jpg', img)
# 均值滤波
plt.subplot(3, 2, 2)
img2 = cv2.blur(img, (5, 5))
plt.imshow(img2)
plt.title('picture-2')
# 方框滤波
img3 = cv2.boxFilter(img, -1, (3, 3), normalize=1)
plt.subplot(3, 2, 3)
plt.imshow(img3)
plt.title('picture-3')
# 高斯滤波
img4 = cv2.GaussianBlur(img, (3, 3), 1)
plt.subplot(3, 2, 4)
plt.imshow(img4)
plt.title('picture-4')
# 中值滤波
img5 = cv2.medianBlur(img, 5)
plt.subplot(3, 2, 5)
plt.imshow(img5)
plt.title('picture-5')
# 双边滤波
img6 = cv2.bilateralFilter(img, 9, 150, 150)
plt.subplot(3, 2, 6)
plt.imshow(img6)
plt.title('picture-6')
plt.show()
