"""
归一化:通过线性变换将数据映射到固定数值区间（通常是 [0,1] 或 [-1,1]），也称为 Min-Max 缩放
    公式:x' = (x - x_min) / (x_max - x_min)
    扩展形式L:x'‘ = x' * (x_max - x_min) + x_min
"""
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. 准备特征数据（5个样本，3个特征，二维数组格式：行=样本，列=特征）
x_train = np.array([[10, 200, 30], [20, 500, 10], [30, 100, 50], [40, 300, 20], [50, 400, 40]])#np.array用于将 Python 序列（列表、元组等）转换为高性能的多维数组

# 2. 初始化归一化器 + 拟合数据 + 执行归一化（三步合一）
scaler = MinMaxScaler(feature_range=(0, 1))  # 设定归一化范围[0,1]
features_normalized = scaler.fit_transform(x_train)  # fit(学习规则)+transform(应用规则)

# 3. 结果处理与输出（保留3位小数，便于阅读）
features_rounded = np.round(features_normalized, 3)  # np.round四舍五入，保留3位小数

# 4. 打印对比结果
print("="*50)
print("原始特征数据：")
print(x_train)
print("\n归一化后 [0,1] 特征数据（保留3位小数）：")
print(features_rounded)
print("\n归一化关键参数（每列特征的min/max）：")
print(f"最小值：{scaler.data_min_}")  # 查看学习到的每列最小值
print(f"最大值：{scaler.data_max_}")  # 查看学习到的每列最大值
print("="*50)