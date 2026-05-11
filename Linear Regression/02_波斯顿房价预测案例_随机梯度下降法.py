# ==============================================
# 模块1：导入所有需要的工具库
# ==============================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
# 用 SGDRegressor 梯度下降替换 LinearRegression
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ==============================================
# 模块2：加载并读取波士顿房价数据集
# ==============================================
data_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=0, header=None)

# ==============================================
# 模块3：数据预处理
# ==============================================
data = np.hstack((raw_df.values[::2, :], raw_df.values[1::2, :2]))
target = raw_df.values[1::2, 2]

# ==============================================
# 模块4：划分训练集 和 测试集
# ==============================================
X_train, X_test, y_train, y_test = train_test_split(
    data, target, test_size=0.2, random_state=42
)

# ==============================================
# 模块5：特征标准化（梯度下降必须做）
# ==============================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SGDRegressor = 随机梯度下降（线性回归）
sgd = SGDRegressor(
    loss="squared_error",    # 损失函数：均方误差
    max_iter=10000,          # 最大迭代次数
    learning_rate="constant", # 学习率固定
    eta0=0.01,               # 学习率大小
    random_state=42
)
sgd.fit(X_train_scaled, y_train)

# 预测
y_pred_gd = sgd.predict(X_test_scaled)

# 评估指标
mse_gd = mean_squared_error(y_test, y_pred_gd)
rmse_gd = np.sqrt(mse_gd)
mae_gd = mean_absolute_error(y_test, y_pred_gd)

print("="*60)
print("【SGD梯度下降回归】测试集评估指标")
print(f"均方误差 (MSE)：{round(mse_gd, 4)}")
print(f"均方根误差 (RMSE)：{round(rmse_gd, 4)}")
print(f"平均绝对误差 (MAE)：{round(mae_gd, 4)}")
print("【SGD】模型权重:", np.round(sgd.coef_, 4))
print("="*60)

