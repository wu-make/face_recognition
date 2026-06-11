import cv2
import matplotlib.pyplot as plt
import numpy as np
# cap = cv2.VideoCapture(0)
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#     bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#     gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     num_faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
#     for (x, y, w, h) in num_faces:
#         cv2.rectangle(frame, (x, y-50), (x+w, y+h+30), (255, 0, 0), 2)
#         # roi_gray_frame = gray_frame[y-60:y+h+30, x:x + w]
#         roi_gray_frame = gray_frame[y-30:y+h+10, x:x + w]
#     cv2.imshow('Video', cv2.resize(frame, (800, 600), interpolation=cv2.INTER_CUBIC))
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
# cap.release()
# cv2.destroyAllWindows()

# import os
# import cv2
#
# def convert2gray(filename):                                     # 将彩色图转灰度图的函数
#     img = cv2.imread(file_path+'/'+filename, 1)                 # 1是以彩色图方式去读
#     gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     gray_img = cv2.resize(gray_img, dsize=(48, 48))
#     cv2.imwrite(out_path + '/' + filename, gray_img)        # 保存在新文件夹下，且图名中加GRAY
#
# # file_path = r"D:\program_wu\py_projects\face_recognization\wu_train\angry"               # 输入文件夹
# # out_path = r"D:\program_wu\py_projects\face_recognization\train\angry"            # 设置为新目录为输出文件夹
# file_path = r"D:\program_wu\py_projects\face_recognization\wu_train\fear"               # 输入文件夹
# out_path = r"D:\program_wu\py_projects\face_recognization\test\fear"            # 设置为新目录为输出文件夹
#
# i = 0
# for filename in os.listdir(file_path):                          # 遍历输入路径，得到图片名
#     if i <= 2:
#         print(filename)
#         convert2gray(filename)
#     i += 1

# import os
#
# a=['angry','disgust','fear','happy','neutral','sad','surprise']
# path = r"D:\program_wu\py_projects\face_recognization\train"  #文件夹路径
# count = 0
# for i in range(7):
#     for file in os.listdir(path+'/'+a[i]): #file 表示的是文件名
#             count = count+1
#     print(count)


a = np.array([[1,2,3],[4,5,6]])
print(a[0,1:3])