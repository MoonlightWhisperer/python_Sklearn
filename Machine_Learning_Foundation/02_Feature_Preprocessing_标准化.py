"""
标准化:通过变换将数据转换为均值为 0、标准差为 1的标准正态分布，也称为 Z-Score 标准化
    公式:z = (x - μ) / σ(其中：μ 为特征均值，σ 为特征标准差)
"""
import numpy as np
from sklearn.preprocessing import StandardScaler

# 训练集特征数据（5个样本，3个特征）
x_train = np.array([[10, 200, 30],[20, 500, 10],[30, 100, 50],[40, 300, 20],[50, 400, 40]])

# 初始化标准化器
scaler = StandardScaler()

# 拟合数据 + 标准化转换
features_standardized = scaler.fit_transform(x_train)

# 打印结果（保留3位小数）
print("原始特征数据：")
print(x_train)
print("\n标准化后数据（均值=0，方差=1）：")
print(np.round(features_standardized, 3))