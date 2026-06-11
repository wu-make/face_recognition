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
img = img[..., ::-1]
plt.imshow(img)
plt.show()
