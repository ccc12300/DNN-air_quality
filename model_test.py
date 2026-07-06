from cProfile import label
from idlelib import history

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from h5py._hl import dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
#这个是分类任务评价指标 对于回归任务不需要
from sklearn.metrics import classification_report

import keras
from keras.layers import Dense
from tensorflow.python.keras import Sequential
#导入模型
from keras.models import load_model
#开根号
from math import sqrt

from numpy import concatenate

#sklearn里面封装好的计算mse均方误差的函数
from sklearn.metrics import mean_squared_error

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

dataset = pd.read_csv('data.csv')
X = dataset.iloc[:, :-1]
y = dataset.iloc[:,-1:]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)


sc_x = MinMaxScaler(feature_range = (0,1))
sc_y = MinMaxScaler(feature_range = (0,1))

x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)
y_train = sc_y.fit_transform(y_train)
y_test = sc_y.transform(y_test)

model = load_model('model.h5')
predict = model.predict(x_test)
# print(predict)

#进行预测值的反归一化
y_pred_true = sc_y.inverse_transform(predict)
y_test_true = sc_y.inverse_transform(y_test)

# print(y_test_true)
#计算均方根误差rmse---平均绝对百分比误差mape
#np.mean():对一组数字求算术平均值
#np.abs():取绝对值  消除正负号
rmse = sqrt(mean_squared_error(y_test_true, y_pred_true))
mape = np.mean(np.abs((y_test_true - y_pred_true) / y_test_true)) * 100
print(f"测试集MAPE: {mape:.2f} %")
print(f"测试集RMSE：{rmse:.2f}")

plt.plot(y_pred_true,label='预测值')
plt.plot(y_test_true,label='真实值')
plt.title("全连接神经网络空气质量预测对比图")
plt.legend()
plt.show()
