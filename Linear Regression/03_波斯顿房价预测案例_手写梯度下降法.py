# ==============================================
# 模块1：导入所有需要的工具库
# ==============================================
# 数值计算核心库，用于数组、矩阵运算
import numpy as np
# 数据处理核心库，用于读取、清洗表格数据
import pandas as pd
# train_test_split：划分训练集和测试集；GridSearchCV：网格搜索自动调参
from sklearn.model_selection import train_test_split, GridSearchCV
# Ridge：岭回归（带正则化，防止过拟合）
from sklearn.linear_model import Ridge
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
# 模块5：特征标准化（线性模型+梯度下降必须步骤）
# ==============================================
# 创建标准化器对象
scaler = StandardScaler()
# 训练集：拟合数据（计算均值/方差）+ 标准化数据
X_train_scaled = scaler.fit_transform(X_train)
# 测试集：只标准化（用训练集的均值/方差，避免数据泄露）
X_test_scaled = scaler.transform(X_test)
# fit 是用训练集算出均值方差当统一标准，训练集顺便转换用 fit_transform，测试集只能套用这个标准做 transform、不能自己重新算标准，避免数据泄露和分布不一致。


def gradient_descent(X, y, learning_rate=0.01, n_iterations=10000):
    """
    批量梯度下降实现线性回归
    X: 标准化后的特征矩阵 (m, n)
    y: 标签向量 (m,)
    learning_rate: 学习率
    n_iterations: 迭代次数
    return: 权重w, 偏置b
    """
    m, n = X.shape  # m样本数，n特征数
    w = np.zeros(n)  # 初始化权重为0
    b = 0  # 初始化偏置为0

    # 梯度下降迭代
    for i in range(n_iterations):
        # 预测值
        y_pred = np.dot(X, w) + b
        # 计算误差
        error = y_pred - y
        # 计算梯度
        dw = (1 / m) * np.dot(X.T, error)  # 权重梯度，就是损失函数对W的偏导数
        db = (1 / m) * np.sum(error)  # 偏置梯度，就是损失函数对b的偏导数
        # 更新参数
        w = w - learning_rate * dw
        b = b - learning_rate * db

    return w, b


# 训练梯度下降模型
w_gd, b_gd = gradient_descent(X_train_scaled, y_train, learning_rate=0.01, n_iterations=10000)

# 测试集预测
y_pred_gd = np.dot(X_test_scaled, w_gd) + b_gd

# 计算梯度下降评估指标
mse_gd = mean_squared_error(y_test, y_pred_gd)
rmse_gd = np.sqrt(mse_gd)
mae_gd = mean_absolute_error(y_test, y_pred_gd)

# 打印梯度下降所有评估结果
print("=" * 60)
print("【梯度下降线性回归】测试集评估指标")
print(f"均方误差 (MSE)：{round(mse_gd, 4)}")
print(f"均方根误差 (RMSE)：{round(rmse_gd, 4)}")
print(f"平均绝对误差 (MAE)：{round(mae_gd, 4)}")
print("【梯度下降】模型权重:", np.round(w_gd, 4))
print("=" * 60)