import cv2
from matplotlib import pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei'] #用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False #用来正常显示负号
# 捕捉一张机械臂拍摄图片
cap = cv2.VideoCapture(0)
while 1:
    # 获得图片d
    ret, frame = cap.read()
    # 展示图片0000
    cv2.imshow("capture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        # 存储图片q
        cv2.imwrite("wu2.jpg", frame)
        break
cap.release()
cv2.destroyAllWindows()
# 读取拍摄的图片
cap = cv2.VideoCapture('wu2.jpg')
flag, img = cap.read()
img = img[..., ::-1]
frame1 = cv2.resize(img, (600, 500))
# 读取人脸识别xml文件 人脸检测器
bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# 将彩色图像转换为灰度图像，因为人脸检测通常在灰度图像上进行
gray_frame = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
# 使用预训练的Haar级联分类器检测图像中的脸部 ，搜索窗口的比例系数，构成检测目标的相邻矩形的最小个数
num_faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
# 循环遍历检测到的每一张脸
# (x, y)为检测到的人脸的左上角坐标，(w, h)为检测到的人脸的宽度和高度
img1 = img.copy()
for (x, y, w, h) in num_faces:
    # 在检测到的脸部周围绘制矩形框
    cv2.rectangle(img1, (x+10, y-70), (x+w+20, y+h), (255, 0, 0), 2)
    # 裁剪出脸部区域，只保留这个区域的像素，并将其尺寸调整为48x48像素
    roi_gray_frame = gray_frame[y:y + h, x:x + w]

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title('原图')

plt.subplot(1, 2, 2)
plt.imshow(img1)
plt.title('人脸检测图')
plt.show()
