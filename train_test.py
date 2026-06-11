import numpy as np
import cv2
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, MaxPooling2D
from keras.layers import Conv2D
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import matplotlib as mpl
import tensorboard
import os
import warnings
warnings.filterwarnings('ignore')
from torch.utils.tensorboard import SummaryWriter
# from keras.utils import multi_gpu_model
train_dir = 'train'
val_dir = 'test'
# ImageDataGenerator 进行数据增强处理。通过一系列随机变换对数据进行提升，这样有利于抑制过拟合，提升模型的泛化能力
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
emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1), padding='same'))
emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))

emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# 24*24
emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# 12*12
emotion_model.add(Conv2D(256, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(Conv2D(256, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# 6*6
emotion_model.add(Conv2D(512, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(Conv2D(512, kernel_size=(3, 3), activation='relu', padding='same'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# 3*3
# 将输入的数据压成一维的数据
emotion_model.add(Flatten())
# 全连接
emotion_model.add(Dense(1024, activation='relu'))
emotion_model.add(Dropout(0.2))
emotion_model.add(Dense(256, activation='relu'))
emotion_model.add(Dropout(0.2))
emotion_model.add(Dense(7, activation='softmax'))
# 如果一个应用中同时使用cuda和opencl就有可能造成一点的错误。在使用cuda的前提下为避免产生未知错误最好禁用opencl。
cv2.ocl.setUseOpenCL(False)
# 生气 厌恶 恐惧 高兴 （自然）面无表情 悲伤 惊奇
emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}
# 采用多分类交叉熵损失函数，使用Adam优化器，学习率为0.0001
emotion_model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
# 建立训练生成器进行训练
history = emotion_model.fit(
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
if not os.path.exists('log'):
    os.mkdir('log')
writer = SummaryWriter('log')
writer.add_scalar('Train_loss', loss)
writer.add_scalar('Test_loss', val_loss)
writer.add_scalar('Train_acc', acc)
writer.add_scalar('Test_acc', val_acc)
writer.flush()
mpl.rcParams["font.family"] = "simHei"
mpl.rcParams["axes.unicode_minus"] = False
plt.plot(epochs, acc, 'b', label='训练准确率')
plt.plot(epochs, val_acc, 'r', label='验证准确率')
plt.title('训练和验证准确率')
plt.legend(loc='lower right')
plt.figure()

plt.plot(epochs, loss, 'r', label='训练损失')
plt.plot(epochs, val_loss, 'b', label='验证损失')
plt.title('训练和验证损失')
plt.legend()
plt.show()



# emotion_model = Sequential()
#
# emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', input_shape=(48,48,1), padding=1))
# emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# # 24*24
# emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# # 12*12
# emotion_model.add(Conv2D(256, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(Conv2D(256, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# # 6*6
# emotion_model.add(Conv2D(512, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(Conv2D(512, kernel_size=(3, 3), activation='relu', padding=1))
# emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
# # 3*3
# # 将输入的数据压成一维的数据
# emotion_model.add(Flatten())
# # 全连接
# emotion_model.add(Dense(1024, activation='relu'))
# emotion_model.add(Dropout(0.5))
# emotion_model.add(Dense(7, activation='softmax'))
