from idlelib import history

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from h5py._hl import dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
# from sklearn.metrics import classification_report
import keras
from keras.layers import Dense
from tensorflow.python.keras import Sequential

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

dataset = pd.read_csv('data.csv')
X = dataset.iloc[:, :-1]
#回归任务要对标签y进行归一化，但是MinMaxScaler只能对二维数组进行归一化
#iloc[:,-1:]这样写就是取出的二维数组
#分类任务是不需要对标签进行归一化的---只有采用多分类时要将标签转化为one-hot--所以分离时随便
y = dataset.iloc[:,-1:]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)


sc_x = MinMaxScaler(feature_range = (0,1))
sc_y = MinMaxScaler(feature_range = (0,1))

x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)
y_train = sc_y.fit_transform(y_train)
y_test = sc_y.transform(y_test)

model = Sequential()
model.add(Dense(20, input_dim = 6, activation = 'relu'))
model.add(Dense(20, activation = 'relu'))
#回归任务最后就是输出一个预测值结果，所以神经元数量1 并且不用激活函数得概率
model.add(Dense(1))

#mae平均绝对误差
#回归任务loss标配mse
model.compile(loss = 'mse', optimizer = 'adam', metrics = ['mae'])

#独热向量只针对多分类任务，之前全连接做乳腺癌分类采用softmax多分类，输出层2个神经元--用one-hot编码
history = model.fit(x_train, y_train, validation_data=(x_test,y_test), epochs = 150, verbose=2, batch_size = 32)
model.save('model.h5')

plt.plot(history.history['loss'],label = 'train_loss')
plt.plot(history.history['val_loss'],label = 'test_loss')
plt.title('全连接神经网络loss图')
plt.legend()
plt.show()

plt.plot(history.history['mae'],label = 'train_mae')
plt.plot(history.history['val_mae'],label = 'test_mae')
plt.title('全连接神经网络mae图')
plt.legend()
plt.show()








