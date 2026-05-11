# ==============================================
# 模块1：导入所有需要的工具库
# ==============================================
# 数值计算核心库，用于数组、矩阵运算
import numpy as np
# 数据处理核心库，用于读取、清洗表格数据
import pandas as pd
# train_test_split：划分训练集和测试集；GridSearchCV：网格搜索自动调参
from sklearn.model_selection import train_test_split, GridSearchCV
# LinearRegression：基础线性回归；Ridge：岭回归（带正则化，防止过拟合）
from sklearn.linear_model import LinearRegression, Ridge
# 回归模型三大评估指标：MSE(均方误差)、RMSE(均方根误差)、MAE(平均绝对误差)
from sklearn.metrics import mean_squared_error, mean_absolute_error
# StandardScaler：特征标准化，统一数据尺度
from sklearn.preprocessing import StandardScaler

# ==============================================
# 模块2：加载并读取波士顿房价数据集
# ==============================================
# 波士顿房价数据集的官方下载链接
data_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data"
# 读取数据集：空格分隔数据、无表头、不跳过任何行
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=0, header=None)

# ==============================================
# 模块3：数据预处理（拼接特征+提取标签）
# ==============================================
# np.hstack：水平拼接数组
# raw_df.values[::2, :] → 取所有【奇数行】的全部列
# raw_df.values[1::2, :2] → 取所有【偶数行】的前2列
# 拼接后得到完整的特征数据（影响房价的因素）
data = np.hstack((raw_df.values[::2, :], raw_df.values[1::2, :2]))
# 提取标签：房价（目标值）→ 取所有偶数行的第3列
target = raw_df.values[1::2, 2]

# ==============================================
# 模块4：划分训练集 和 测试集
# ==============================================
# test_size=0.2：测试集占20%，训练集占80%
# random_state=42：固定随机种子，保证每次运行结果完全一致（可复现）
X_train, X_test, y_train, y_test = train_test_split(
    data, target, test_size=0.2, random_state=42
)

# ==============================================
# 模块5：特征标准化（线性模型必须步骤）
# ==============================================
# 创建标准化器对象
scaler = StandardScaler()
# 训练集：拟合数据（计算均值/方差）+ 标准化数据
X_train_scaled = scaler.fit_transform(X_train)
# 测试集：只标准化（用训练集的均值/方差，避免数据泄露）
X_test_scaled = scaler.transform(X_test)

# ==============================================
# 方案1：基础线性回归模型（无超参数，最简模型）
# ==============================================
# 创建线性回归模型对象
lr = LinearRegression()
# 用训练集数据训练模型（让模型学习特征和房价的关系）
lr.fit(X_train_scaled, y_train)

# 用训练好的模型对测试集做预测
y_pred_lr = lr.predict(X_test_scaled)
# 1. 计算均方误差 MSE
mse_lr = mean_squared_error(y_test, y_pred_lr)
# 2. 计算均方根误差 RMSE（MSE开平方）
rmse_lr = np.sqrt(mse_lr)
# 3. 新增：计算平均绝对误差 MAE
mae_lr = mean_absolute_error(y_test, y_pred_lr)

# 打印线性回归所有评估结果
print("="*60)
print("【基础线性回归】测试集评估指标")
print(f"均方误差 (MSE)：{round(mse_lr, 4)}")
print(f"均方根误差 (RMSE)：{round(rmse_lr, 4)}")
print(f"平均绝对误差 (MAE)：{round(mae_lr, 4)}")
print("【基础线性回归】模型权重:", np.round(lr.coef_, 4))
print("="*60)

# ==============================================
# 方案2：岭回归 + 网格搜索自动调参（优化版）
# ==============================================
# 定义网格搜索的参数范围：尝试不同的正则化系数 alpha
param_grid = {'alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}

# 创建岭回归模型对象
ridge = Ridge()
# 初始化网格搜索：5折交叉验证，自动寻找最优参数
grid_search = GridSearchCV(estimator=ridge, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error')
# 训练网格搜索模型
grid_search.fit(X_train_scaled, y_train)

# 获取最优模型并预测
best_ridge = grid_search.best_estimator_
y_pred_ridge = best_ridge.predict(X_test_scaled)

# 计算岭回归三大评估指标
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
rmse_ridge = np.sqrt(mse_ridge)
# 新增：岭回归 MAE
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)

# 打印岭回归+网格搜索结果
print("\n【岭回归+网格搜索】最优超参数 alpha:", grid_search.best_params_['alpha'])
print("【岭回归】测试集评估指标")
print(f"均方误差 (MSE)：{round(mse_ridge, 4)}")
print(f"均方根误差 (RMSE)：{round(rmse_ridge, 4)}")
print(f"平均绝对误差 (MAE)：{round(mae_ridge, 4)}")
print("="*60)