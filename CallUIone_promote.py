import sys
import cv2
from PyQt5.QtGui import QPixmap, QImage, QTransform
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog
from UIone import Ui_MainWindow
from PyQt5.QtCore import Qt
import numpy as np
import cv2
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D
from keras.optimizers import Adam
from keras.layers import MaxPooling2D
from keras.preprocessing.image import ImageDataGenerator
import argparse
import os
import torch
from utils.utils import generate_bbox, py_nms, convert_to_square
from utils.utils import pad, calibrate_box, processed_image


class MyMainForm(QMainWindow, Ui_MainWindow):
    def __init__(self, parent=None):
        super(MyMainForm, self).__init__(parent)
        self.setupUi(self)

    def ImageInput(self):
        global Img_way
        if self.comboBox.currentText() == '打开文件':
            # 启用相关按钮
            self.pushButton.setEnabled(True)
            self.pushButton_2.setEnabled(True)
            self.pushButton_4.setEnabled(True)
            Img_way,_ = QFileDialog.getOpenFileName()
            self.textBrowser.append(Img_way)
            if Img_way:
                img = QPixmap(Img_way)
                self.label.setPixmap(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.textBrowser.append('导入图片成功')
        if self.comboBox.currentText() == '打开摄像头':
            # 禁用不相关按钮
            self.pushButton.setEnabled(False)
            self.pushButton_2.setEnabled(False)
            self.pushButton_4.setEnabled(False)
            emotion_model = Sequential()

            emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
            emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
            emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
            emotion_model.add(Dropout(0.25))

            emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
            emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
            emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
            emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
            emotion_model.add(Dropout(0.25))

            emotion_model.add(Flatten())
            emotion_model.add(Dense(1024, activation='relu'))
            emotion_model.add(Dropout(0.5))
            emotion_model.add(Dense(7, activation='softmax'))

            # 加载已经训练好的表情识别权重
            emotion_model.load_weights('emotion_model.h5')

            cv2.ocl.setUseOpenCL(False)

            # emotion_dict = {0: "愤怒", 1: "厌恶", 2: "恐惧", 3: "开心", 4: "自然", 5: "悲伤", 6: "惊讶"}
            emotion_dict = {0: "   Angry   ", 1: "Disgusted", 2: "  Fearful  ", 3: "   Happy   ", 4: "  Neutral  ",
                            5: "    Sad    ", 6: "Surprised"}
            # start the webcam feed
            cap = cv2.VideoCapture(0)
            self.textBrowser.append('打开摄像头成功')
            while True:
                # Find haar cascade to draw bounding box around face
                ret, frame = cap.read()

                if not ret:
                    break

                bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                num_faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

                for (x, y, w, h) in num_faces:
                    cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 30), (255, 0, 0), 2)
                    # roi_gray_frame = gray_frame[y - 60:y + h + 30, x:x + w]
                    roi_gray_frame = gray_frame[y - 30:y + h + 10, x:x + w]
                    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray_frame, (48, 48)), -1), 0)
                    emotion_prediction = emotion_model.predict(cropped_img)
                    maxindex = int(np.argmax(emotion_prediction))

                    cv2.putText(frame, emotion_dict[maxindex], (x + 15, y - 70), cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow('Video', cv2.resize(frame, (800, 600), interpolation=cv2.INTER_CUBIC))

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = QImage(image.data, image.shape[1], image.shape[0], QImage.Format_RGB888)
                self.label.setPixmap(QPixmap.fromImage(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))
                self.textBrowser.append('识别成功')
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break
            cap.release()
            cv2.destroyAllWindows()

    def ImageGray(self):
        try:
            image = self.label.pixmap().toImage()
            image.save('Image0.jpg')
            if image:
                Gray_img = image.convertToFormat(QImage.Format_Grayscale8)
                print(image)
                img = QPixmap.fromImage(Gray_img)
                self.label.setPixmap(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.pushButton_5.raise_()
                self.textBrowser.append('灰度化成功')
        except AttributeError:
            self.textBrowser.append('请先导入图片')
    def Recognition(self):
        global Img_way
        try:
            import numpy as np
            import cv2
            from keras.models import Sequential
            from keras.layers import Dense, Dropout, Flatten
            from keras.layers import Conv2D
            from keras.optimizers import Adam
            from keras.layers import MaxPooling2D
            from keras.preprocessing.image import ImageDataGenerator
            from PIL import Image, ImageTk


            """
            3. Build convolution network architecture 
            """
            emotion_model = Sequential()

            emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
            emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
            emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
            emotion_model.add(Dropout(0.25))

            emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
            emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
            emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
            emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
            emotion_model.add(Dropout(0.25))

            emotion_model.add(Flatten())
            emotion_model.add(Dense(1024, activation='relu'))
            emotion_model.add(Dropout(0.5))
            emotion_model.add(Dense(7, activation='softmax'))

            emotion_model.load_weights('emotion_model.h5', by_name=True)

            cv2.ocl.setUseOpenCL(False)
            emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}

            cap = cv2.VideoCapture(Img_way)
            while True:
                # Find haar cascade to draw bounding box around face
                ret, frame = cap.read()

                if not ret:
                    break

                bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                num_faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

                for (x, y, w, h) in num_faces:
                    cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 30), (255, 0, 0), 2)
                    roi_gray_frame = gray_frame[y:y + h, x:x + w]
                    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray_frame, (48, 48)), -1), 0)
                    emotion_prediction = emotion_model.predict(cropped_img)
                    maxindex = int(np.argmax(emotion_prediction))

                    cv2.putText(frame, emotion_dict[maxindex], (x + 15, y - 70), cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0, 0, 255), 2, cv2.LINE_AA)

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = QImage(image.data, image.shape[1], image.shape[0], QImage.Format_RGB888)
                self.label.setPixmap(QPixmap.fromImage(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))
                self.textBrowser.append('识别成功')
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break
            # cap.release()
            # cv2.destroyAllWindows()
        except AttributeError:
            self.textBrowser.append('请先导入图片')


    def UpDown(self):
        pixmap = self.label.pixmap()
        if pixmap:
            # 创建一个QTransform对象并设置垂直翻转
            transform = QTransform().scale(-1, 1)
            transform.translate(0, pixmap.height())
            transform.rotate(180)
            # 应用变换到图像
            flipped_pixmap = pixmap.transformed(transform)
            # 创建QLabel并设置pixmap
            self.label.setPixmap(flipped_pixmap)
            self.textBrowser.append('上下翻转成功')
        if not pixmap:
            self.textBrowser.append('请先导入图片')

    def ImageRGB(self):
        Img_way = QPixmap('Image0.jpg')
        if Img_way:
            img = QPixmap(Img_way)
            self.label.setPixmap(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.textBrowser.append('还原图像')
            self.pushButton.raise_()
    def Exit(self):
        sys.exit()

if __name__ == "__main__":
    #固定的，PyQt5程序都需要QApplication对象。sys.argv是命令行参数列表，确保程序可以双击运行
    app = QApplication(sys.argv)
    #初始化
    myWin = MyMainForm()
    #将窗口控件显示在屏幕上
    myWin.show()
    #程序运行，sys.exit方法确保程序完整退出。
    sys.exit(app.exec_())