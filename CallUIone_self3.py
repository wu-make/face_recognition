import sys
import cv2
from PyQt5.QtGui import QPixmap, QImage, QTransform
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog
from PyQt5.QtCore import Qt
import cv2
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D
from keras.optimizers import Adam
from keras.layers import MaxPooling2D
from keras.preprocessing.image import ImageDataGenerator
import argparse
import os
import numpy as np
import torch
from utils.utils import generate_bbox, py_nms, convert_to_square
from utils.utils import pad, calibrate_box, processed_image
from UIone_self3 import Ui_MainWindow

i = 0

maxindex = 0
class MyMainForm(QMainWindow, Ui_MainWindow):
    def __init__(self, parent=None):
        super(MyMainForm, self).__init__(parent)
        self.setupUi(self)



    # def resizeEvent(self, event):
    #     # 当窗口大小改变时，更新图像大小
    #     self.update_pixmap()
    #
    # def update_pixmap(self):
    #     # 将图像缩放到 QLabel 的大小，同时保持宽高比和平滑转换
    #     if i == 0:
    #         self.original_pixmap = QPixmap('D:\QLL\Pictures\ddd.jpg')
    #         pixmap = self.original_pixmap
    #     elif i == 1:
    #         pixmap = self.label.pixmap()
    #     scaled_pixmap = pixmap.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    #     self.label.setPixmap(scaled_pixmap)



    def ImageInput(self):
        if self.comboBox.currentText() == '打开文件':
            # # 启用相关按钮
            # self.pushButton.setEnabled(True)
            # self.pushButton_2.setEnabled(True)
            # self.pushButton_4.setEnabled(True)
            Img_way,_ = QFileDialog.getOpenFileName()
            if Img_way:
                global i
                img = QPixmap(Img_way)
                self.label.setPixmap(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.textBrowser.append('导入图片成功')
                i = 1

        if self.comboBox.currentText() == '打开摄像头':
            # 禁用不相关按钮
            # self.pushButton.setEnabled(False)
            # self.pushButton_2.setEnabled(False)
            # self.pushButton_4.setEnabled(False)
            train_dir = 'train'
            val_dir = '../test'
            train_datagen = ImageDataGenerator(rescale=1. / 255)
            val_datagen = ImageDataGenerator(rescale=1. / 255)

            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=(48, 48),
                batch_size=64,
                color_mode="grayscale",
                class_mode='categorical')

            validation_generator = val_datagen.flow_from_directory(
                val_dir,
                target_size=(48, 48),
                batch_size=64,
                color_mode="grayscale",
                class_mode='categorical')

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

            """
            4. Compile and train the model
            """
            # emotion_model.compile(loss='categorical_crossentropy',optimizer=Adam(lr=0.0001, decay=1e-6),metrics=['accuracy'])
            # emotion_model_info = emotion_model.fit_generator(
            #         train_generator,
            #         steps_per_epoch=28709 // 64,
            #         epochs=50,
            #         validation_data=validation_generator,
            #         validation_steps=7178 // 64)
            #
            # """
            # 5. Save the model weights
            # """
            # emotion_model.save_weights('emotion_model.h5')

            """
            6. Using openCV haarcascade xml detect the bounding boxes of face in the webcam and predict the emotions
            """

            # 加载已经训练好的表情识别权重
            emotion_model.load_weights('emotion_model.h5')

            cv2.ocl.setUseOpenCL(False)
            emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad",
                            6: "Surprised"}

            # start the webcam feed
            cap = cv2.VideoCapture(0)
            self.textBrowser.append('打开摄像头成功')
            while True:
                # Find haar cascade to draw bounding box around face
                ret, frame = cap.read()
                frame = cv2.resize(frame, (300, 300))

                if not ret:
                    break

                bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                num_faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

                for (x, y, w, h) in num_faces:
                    cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (255, 0, 0), 2)
                    roi_gray_frame = gray_frame[y:y + h, x:x + w]
                    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray_frame, (48, 48)), -1), 0)
                    emotion_prediction = emotion_model.predict(cropped_img)
                    maxindex = int(np.argmax(emotion_prediction))
                    cv2.putText(frame, emotion_dict[maxindex], (x + 20, y - 60), cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (255, 255, 255), 2, cv2.LINE_AA)

                # cv2.imshow('Video', cv2.resize(frame, (300, 300), interpolation=cv2.INTER_CUBIC))

                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = QImage(image.data, image.shape[1], image.shape[0], QImage.Format_RGB888)
                    self.label.setPixmap(QPixmap.fromImage(img.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))
                    self.textBrowser.append('识别成功')
                    self.textBrowser.append("当前表情为:{}".format(emotion_dict[maxindex]))
                    # print("当前表情为:｛｝".format(emotion_dict[maxindex]))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if self.comboBox.currentText() == '打开文件':
                    break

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
                # self.pushButton_5.raise_()
                self.textBrowser.append('灰度化成功')
        except AttributeError:
            self.textBrowser.append('请先导入图片')
    def Recognition(self):
        try:
            parser = argparse.ArgumentParser()
            parser.add_argument('--model_path', type=str, default='infer_models',
                                help='PNet、RNet、ONet三个模型文件存在的文件夹路径')
            image = self.label.pixmap().toImage()
            image.save('Image.jpg')
            parser.add_argument('--image_path', type=str, default='Image.jpg', help='需要预测图像的路径')
            args = parser.parse_args()
            #
            #
            # gpu/cpu
            device = torch.device("cpu")

            # 获取P模型
            pnet = torch.jit.load(os.path.join(args.model_path, 'PNet.pth'))
            pnet.to(device)
            softmax_p = torch.nn.Softmax(dim=0)
            pnet.eval()

            # 获取R模型
            rnet = torch.jit.load(os.path.join(args.model_path, 'RNet.pth'))
            rnet.to(device)
            softmax_r = torch.nn.Softmax(dim=-1)
            rnet.eval()

            # 获取R模型
            onet = torch.jit.load(os.path.join(args.model_path, 'ONet.pth'))
            onet.to(device)
            softmax_o = torch.nn.Softmax(dim=-1)
            onet.eval()

            # 使用PNet模型预测
            def predict_pnet(infer_data):
                # 添加待预测的图片
                infer_data = torch.tensor(infer_data, dtype=torch.float32, device=device)
                infer_data = torch.unsqueeze(infer_data, dim=0)
                # 执行预测
                cls_prob, bbox_pred, _ = pnet(infer_data)
                cls_prob = torch.squeeze(cls_prob)
                cls_prob = softmax_p(cls_prob)
                bbox_pred = torch.squeeze(bbox_pred)
                return cls_prob.detach().cpu().numpy(), bbox_pred.detach().cpu().numpy()

            # 使用RNet模型预测
            def predict_rnet(infer_data):
                # 添加待预测的图片
                infer_data = torch.tensor(infer_data, dtype=torch.float32, device=device)
                # 执行预测
                cls_prob, bbox_pred, _ = rnet(infer_data)
                cls_prob = softmax_r(cls_prob)
                return cls_prob.detach().cpu().numpy(), bbox_pred.detach().cpu().numpy()

            # 使用ONet模型预测
            def predict_onet(infer_data):
                # 添加待预测的图片
                infer_data = torch.tensor(infer_data, dtype=torch.float32, device=device)
                # 执行预测
                cls_prob, bbox_pred, landmark_pred = onet(infer_data)
                cls_prob = softmax_o(cls_prob)
                return cls_prob.detach().cpu().numpy(), bbox_pred.detach().cpu().numpy(), landmark_pred.detach().cpu().numpy()

            # 获取PNet网络输出结果
            def detect_pnet(im, min_face_size, scale_factor, thresh):
                """通过pnet筛选box和landmark
                参数：
                  im:输入图像[h,2,3]
                """
                net_size = 12
                # 人脸和输入图像的比率
                current_scale = float(net_size) / min_face_size
                im_resized = processed_image(im, current_scale)
                _, current_height, current_width = im_resized.shape
                all_boxes = list()
                # 图像金字塔
                while min(current_height, current_width) > net_size:
                    # 类别和box
                    cls_cls_map, reg = predict_pnet(im_resized)
                    boxes = generate_bbox(cls_cls_map[1, :, :], reg, current_scale, thresh)
                    current_scale *= scale_factor  # 继续缩小图像做金字塔
                    im_resized = processed_image(im, current_scale)
                    _, current_height, current_width = im_resized.shape

                    if boxes.size == 0:
                        continue
                    # 非极大值抑制留下重复低的box
                    keep = py_nms(boxes[:, :5], 0.5, mode='Union')
                    boxes = boxes[keep]
                    all_boxes.append(boxes)
                if len(all_boxes) == 0:
                    return None
                all_boxes = np.vstack(all_boxes)
                # 将金字塔之后的box也进行非极大值抑制
                keep = py_nms(all_boxes[:, 0:5], 0.7, mode='Union')
                all_boxes = all_boxes[keep]
                # box的长宽
                bbw = all_boxes[:, 2] - all_boxes[:, 0] + 1
                bbh = all_boxes[:, 3] - all_boxes[:, 1] + 1
                # 对应原图的box坐标和分数
                boxes_c = np.vstack([all_boxes[:, 0] + all_boxes[:, 5] * bbw,
                                     all_boxes[:, 1] + all_boxes[:, 6] * bbh,
                                     all_boxes[:, 2] + all_boxes[:, 7] * bbw,
                                     all_boxes[:, 3] + all_boxes[:, 8] * bbh,
                                     all_boxes[:, 4]])
                boxes_c = boxes_c.T

                return boxes_c

            # 获取RNet网络输出结果
            def detect_rnet(im, dets, thresh):
                """通过rent选择box
                    参数：
                      im：输入图像
                      dets:pnet选择的box，是相对原图的绝对坐标
                    返回值：
                      box绝对坐标
                """
                h, w, c = im.shape
                # 将pnet的box变成包含它的正方形，可以避免信息损失
                dets = convert_to_square(dets)
                dets[:, 0:4] = np.round(dets[:, 0:4])
                # 调整超出图像的box
                [dy, edy, dx, edx, y, ey, x, ex, tmpw, tmph] = pad(dets, w, h)
                delete_size = np.ones_like(tmpw) * 20
                ones = np.ones_like(tmpw)
                zeros = np.zeros_like(tmpw)
                num_boxes = np.sum(np.where((np.minimum(tmpw, tmph) >= delete_size), ones, zeros))
                cropped_ims = np.zeros((num_boxes, 3, 24, 24), dtype=np.float32)
                for i in range(int(num_boxes)):
                    # 将pnet生成的box相对与原图进行裁剪，超出部分用0补
                    if tmph[i] < 20 or tmpw[i] < 20:
                        continue
                    tmp = np.zeros((tmph[i], tmpw[i], 3), dtype=np.uint8)
                    try:
                        tmp[dy[i]:edy[i] + 1, dx[i]:edx[i] + 1, :] = im[y[i]:ey[i] + 1, x[i]:ex[i] + 1, :]
                        img = cv2.resize(tmp, (24, 24), interpolation=cv2.INTER_LINEAR)
                        img = img.transpose((2, 0, 1))
                        img = (img - 127.5) / 128
                        cropped_ims[i, :, :, :] = img
                    except:
                        continue
                cls_scores, reg = predict_rnet(cropped_ims)
                cls_scores = cls_scores[:, 1]
                keep_inds = np.where(cls_scores > thresh)[0]
                if len(keep_inds) > 0:
                    boxes = dets[keep_inds]
                    boxes[:, 4] = cls_scores[keep_inds]
                    reg = reg[keep_inds]
                else:
                    return None

                keep = py_nms(boxes, 0.4, mode='Union')
                boxes = boxes[keep]
                # 对pnet截取的图像的坐标进行校准，生成rnet的人脸框对于原图的绝对坐标
                boxes_c = calibrate_box(boxes, reg[keep])
                return boxes_c

            # 获取ONet模型预测结果
            def detect_onet(im, dets, thresh):
                """将onet的选框继续筛选基本和rnet差不多但多返回了landmark"""
                h, w, c = im.shape
                dets = convert_to_square(dets)
                dets[:, 0:4] = np.round(dets[:, 0:4])
                [dy, edy, dx, edx, y, ey, x, ex, tmpw, tmph] = pad(dets, w, h)
                num_boxes = dets.shape[0]
                cropped_ims = np.zeros((num_boxes, 3, 48, 48), dtype=np.float32)
                for i in range(num_boxes):
                    tmp = np.zeros((tmph[i], tmpw[i], 3), dtype=np.uint8)
                    tmp[dy[i]:edy[i] + 1, dx[i]:edx[i] + 1, :] = im[y[i]:ey[i] + 1, x[i]:ex[i] + 1, :]
                    img = cv2.resize(tmp, (48, 48), interpolation=cv2.INTER_LINEAR)
                    img = img.transpose((2, 0, 1))
                    img = (img - 127.5) / 128
                    cropped_ims[i, :, :, :] = img
                cls_scores, reg, landmark = predict_onet(cropped_ims)

                cls_scores = cls_scores[:, 1]
                keep_inds = np.where(cls_scores > thresh)[0]
                if len(keep_inds) > 0:
                    boxes = dets[keep_inds]
                    boxes[:, 4] = cls_scores[keep_inds]
                    reg = reg[keep_inds]
                    landmark = landmark[keep_inds]
                else:
                    return None, None

                w = boxes[:, 2] - boxes[:, 0] + 1

                h = boxes[:, 3] - boxes[:, 1] + 1
                landmark[:, 0::2] = (np.tile(w, (5, 1)) * landmark[:, 0::2].T + np.tile(boxes[:, 0], (5, 1)) - 1).T
                landmark[:, 1::2] = (np.tile(h, (5, 1)) * landmark[:, 1::2].T + np.tile(boxes[:, 1], (5, 1)) - 1).T
                boxes_c = calibrate_box(boxes, reg)

                keep = py_nms(boxes_c, 0.6, mode='Minimum')
                boxes_c = boxes_c[keep]
                landmark = landmark[keep]
                return boxes_c, landmark

            # 预测图片
            def infer_image(image_path):
                im = cv2.imread(image_path)
                # 调用第一个模型预测
                boxes_c = detect_pnet(im, 20, 0.79, 0.9)
                if boxes_c is None:
                    return None, None
                # 调用第二个模型预测
                boxes_c = detect_rnet(im, boxes_c, 0.6)
                if boxes_c is None:
                    return None, None
                # 调用第三个模型预测
                boxes_c, landmark = detect_onet(im, boxes_c, 0.7)
                if boxes_c is None:
                    return None, None

                return boxes_c, landmark

            # 画出人脸框和关键点
            def draw_face(image_path, boxes_c, landmarks):
                img = cv2.imread(image_path)
                print(type(img))
                for i in range(boxes_c.shape[0]):
                    bbox = boxes_c[i, :4]
                    score = boxes_c[i, 4]
                    corpbbox = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
                    # 画人脸框
                    cv2.rectangle(img, (corpbbox[0], corpbbox[1]),
                                  (corpbbox[2], corpbbox[3]), (255, 0, 0), 1)
                    # 判别为人脸的置信度
                    cv2.putText(img, '{:.2f}'.format(score),
                                (corpbbox[0], corpbbox[1] - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(bbox, (48, 48)), -1), 0)
                    emotion_prediction = emotion_model.predict(cropped_img)
                    maxindex = int(np.argmax(emotion_prediction))
                    cv2.putText(img, emotion_dict[maxindex], (corpbbox[0] - 2, corpbbox[1] + 40), cv2.FONT_HERSHEY_SIMPLEX,1,
                                (255, 255, 255), 2, cv2.LINE_AA)

                # 画关键点
                for i in range(landmarks.shape[0]):
                    for j in range(len(landmarks[i]) // 2):
                        cv2.circle(img, (int(landmarks[i][2 * j]), int(int(landmarks[i][2 * j + 1]))), 2, (0, 0, 255))

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pixmap = QPixmap.fromImage(QImage(img, img.shape[1], img.shape[0], img.shape[1] * img.shape[2],
                                                  QImage.Format_RGB888).scaled(self.label.size(), Qt.KeepAspectRatio,
                                                                               Qt.SmoothTransformation))
                self.label.setPixmap(pixmap)
                self.textBrowser.append('识别成功')
                self.textBrowser.append("当前表情为:{}".format(emotion_dict[maxindex]))

                cv2.waitKey(0)
                cv2.destroyAllWindows()

            """
            2. Initialize the training and validation generators
            """
            train_dir = 'train'
            val_dir = '../test'
            train_datagen = ImageDataGenerator(rescale=1. / 255)
            val_datagen = ImageDataGenerator(rescale=1. / 255)

            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=(48, 48),
                batch_size=64,
                color_mode="grayscale",
                class_mode='categorical')

            validation_generator = val_datagen.flow_from_directory(
                val_dir,
                target_size=(48, 48),
                batch_size=64,
                color_mode="grayscale",
                class_mode='categorical')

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

            """
            4. Compile and train the model
            """
            # emotion_model.compile(loss='categorical_crossentropy',optimizer=Adam(lr=0.0001, decay=1e-6),metrics=['accuracy'])
            # emotion_model_info = emotion_model.fit_generator(
            #         train_generator,
            #         steps_per_epoch=28709 // 64,
            #         epochs=50,
            #         validation_data=validation_generator,
            #         validation_steps=7178 // 64)
            #
            # """
            # 5. Save the model weights
            # """
            # emotion_model.save_weights('emotion_model.h5')

            """
            6. Using openCV haarcascade xml detect the bounding boxes of face in the webcam and predict the emotions
            """

            # 加载已经训练好的表情识别权重
            # emotion_model.load_weights('model_v6_23.hdf5',by_name=True)
            emotion_model.load_weights('emotion_model.h5', by_name=True)

            cv2.ocl.setUseOpenCL(False)
            emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}

            if __name__ == '__main__':
                # 预测图片获取人脸的box和关键点
                boxes_c, landmarks = infer_image(args.image_path)
                print(boxes_c)
                print(landmarks)
                # 把关键画出来
                if boxes_c is not None:
                    draw_face(image_path=args.image_path, boxes_c=boxes_c, landmarks=landmarks)
                else:
                    self.textBrowser.append('图中未检测到人脸')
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
        Img_way = QPixmap('photo.jpg')
        if Img_way:
            img = QPixmap(Img_way)
            self.label.setPixmap(img.scaled(self.label.size()))
            self.textBrowser.append('还原图像')
            # self.pushButton.raise_()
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