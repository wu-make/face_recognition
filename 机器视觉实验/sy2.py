import cv2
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
plt.subplot(2, 1, 1)
plt.imshow(img1)
plt.title('picture-1')
# 图片的基本操作
print('图像的行数、列数、通道数：', img.shape)
print('图像的总像素点：', img.size)
# 传入坐标的元组
print('获取某个像素点的颜色值：', img[100, 100])
# 获取图像数据类型：
print(img.dtype)
# 获取图像总像素数：
print(img.size)
# 截取图片 ROI
wu_img = img[100:300, 200:400]
wu_img = wu_img[:, :, ::-1]
plt.subplot(2, 1, 2)
plt.imshow(wu_img)
plt.title('picture-1')
plt.show()
