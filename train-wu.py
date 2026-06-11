import numpy as np
import cv2
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, MaxPooling2D
from keras.layers import Conv2D
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import matplotlib as mpl
train_dir = 'train'
val_dir = 'test'
# ImageDataGenerator 进行数a据增强处理。通过一系列随机变换对数据进行提升，这样有利于抑制过拟合，提升模型的泛化能力
# 对数据进行归一化处理
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)
# 建立训练集生成器
train_generator = train_datagen.flow_from_directory(
        train_dir,
        # 将图像变为指定尺寸
        target_size=(48, 48),
        batch_size=512,
        # 转换为灰度图
        color_mode="grayscale",
        # 采用one-hot编码标签
        class_mode='categorical')
# 建立验证集生成器
validation_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(48, 48),
        batch_size=512,
        color_mode="grayscale",
        class_mode='categorical')
# 建立神经网络框架 顺序模型
emotion_model = Sequential()

emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48,48,1)))
emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Dropout(0.25))

emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Dropout(0.25))
# 将输入的数据压成一维的数据
emotion_model.add(Flatten())
# 全连接
emotion_model.add(Dense(1024, activation='relu'))
emotion_model.add(Dropout(0.5))
emotion_model.add(Dense(7, activation='softmax'))
# 如果一个应用中同时使用cuda和opencl就有可能造成一点的错误。在使用cuda的前提下为避免产生未知错误最好禁用opencl。
cv2.ocl.setUseOpenCL(False)
# 生气 厌恶 恐惧 高兴 （自然）面无表情 悲伤 惊奇
emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}
# 采用多分类交叉熵损失函数，使用Adam优化器，学习率为0.0001
emotion_model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.0001), metrics=['accuracy'])
# 建立训练生成器进行训练
history = emotion_model.fit_generator(
        train_generator,
        # 64为一批
        steps_per_epoch=28709 // 512,
        epochs=40,
        validation_data=validation_generator,
        validation_steps=7178 // 512)
emotion_model.save_weights('emotion_model1.h5')
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(len(acc))
mpl.rcParams["font.family"] = "simHei"
mpl.rcParams["axes.unicode_minus"] = False
plt.figure(0)
plt.plot(epochs, acc, 'r')
plt.title('训练准确率')
plt.figure(1)
plt.plot(epochs, val_acc, 'r')
plt.title('验证准确率')

plt.figure(2)
plt.plot(epochs, loss, 'r')
plt.title('训练损失')
plt.figure(3)
plt.plot(epochs, val_loss, 'r')
plt.title('验证损失')
plt.show()

# # 启动网络摄像头
# cap = cv2.VideoCapture(0)
# # 无限循环，直至用户按下q退出
# while True:
#     # 从摄像头读取一帧图像。ret为布尔值，表示是否成功读取；frame为读取的图像。
#     ret, frame = cap.read()
#     if not ret:
#         break
#     # 读取人脸识别xml文件 人脸检测器
#     bounding_box = cv2.CascadeClassifier("D:\program_wu\python311\Lib\site-packages\cv2\data\haarcascade_frontalface_default.xml")
#     # 将彩色图像转换为灰度图像，因为人脸检测通常在灰度图像上进行
#     gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2gray_frame)
#     # 使用预训练的Haar级联分类器检测图像中的脸部 ，搜索窗口的比例系数，构成检测目标的相邻矩形的最小个数
#     num_faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=1)
#     # 循环遍历检测到的每一张脸
#     # (x, y)为检测到的人脸的左上角坐标，(w, h)为检测到的人脸的宽度和高度
#     for (x, y, w, h) in num_faces:
#         # 在检测到的脸部周围绘制矩形框
#         cv2.rectangle(frame, (x, y-50), (x+w, y+h+10), (255, 0, 0), 2)
#         # 裁剪出脸部区域，只保留这个区域的像素，并将其尺寸调整为48x48像素
#         roi_gray_frame = gray_frame[y:y + h, x:x + w]
#         # 使其变为1*48*48*1
#         cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray_frame, (48, 48)), -1), 0)
#         # 使用预先训练好的情感识别模型预测裁剪出的脸部图像的情感
#         emotion_prediction = emotion_model.predict(cropped_img)
#         # 获取概率最高的情感类别索引
#         maxindex = int(np.argmax(emotion_prediction))
#         # 在脸部上方显示预测的情感类别
#         cv2.putText(frame, emotion_dict[maxindex], (x+20, y-60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
#     # 显示处理后的视频帧，调整到指定的分辨率和插值方法以获得更好的显示效果
#     cv2.imshow('Video', cv2.resize(frame, (1200, 860), interpolation=cv2.INTER_CUBIC))
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
# # 释放资源 停止捕获视频
# cap.release()
# # 关闭显示窗口
# cv2.destroyAllWindows()
