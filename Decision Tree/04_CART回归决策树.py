"""
CART 决策树（Classification and Regression Tree）:
    处理回归问题：
        分裂准则：使用均方误差(MSE)作为划分依据，衡量数据集的离散程度，值越小代表数据越集中，划分效果越好
        计算逻辑：遍历所有特征与分裂点，选择使左右子数据集均方误差之和最小的划分方式生成严格二叉树
        处理过程：
        1. 选择一个特征，将该特征的值进行排序，取相邻点计算均值作为待划分点
        2. 根据所有划分点，将数据集分成两部分：R1、R2
        3. R1 和 R2 两部分的平方损失相加作为该切分点平方损失
        4. 取最小的平方损失的划分点，作为当前特征的划分点
        5. 以此计算其他特征的最优划分点、以及该划分点对应的损失值
        6. 在所有的特征的划分点中，选择出最小平方损失的划分点，作为当前树的分裂点
"""
# 导入必要库
import numpy as np
from sklearn.tree import DecisionTreeRegressor, plot_tree  # 新增 plot_tree
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


def dm01_回归分类():
    # ---------------------- #1 准备数据 ----------------------
    x = np.array(list(range(1, 11))).reshape(-1, 1)
    y = np.array([5.56, 5.70, 5.91, 6.40, 6.80, 7.05, 8.90, 8.70, 9.00, 9.05])
    print('x-->\n', x)
    print('y-->\n', y)

    # ---------------------- #2 实例化模型并训练 ----------------------
    # 回归决策树（深度1）
    model1 = DecisionTreeRegressor(max_depth=1)
    # 回归决策树（深度3）
    model2 = DecisionTreeRegressor(max_depth=3)
    # 线性回归
    model3 = LinearRegression()

    # 模型训练
    model1.fit(x, y)
    model2.fit(x, y)
    model3.fit(x, y)

    # ---------------------- #3 模型预测 ----------------------
    # 生成等差数组作为测试集，按0.01间隔
    x_test = np.arange(0.0, 10.0, 0.01).reshape(-1, 1)
    y_pre1 = model1.predict(x_test)
    y_pre2 = model2.predict(x_test)
    y_pre3 = model3.predict(x_test)
    print(y_pre1.shape, y_pre2.shape, y_pre3.shape)

    # ---------------------- #4 结果可视化 ----------------------
    plt.figure(figsize=(10, 6), dpi=100)
    # 原始数据散点图
    plt.scatter(x, y, label='data')

    # 不同模型的预测曲线
    plt.plot(x_test, y_pre1, label='max_depth=1')  # 深度1层的回归树
    plt.plot(x_test, y_pre2, label='max_depth=3')  # 深度3层的回归树
    plt.plot(x_test, y_pre3, label='linear')       # 线性回归

    # 图表配置
    plt.xlabel('data')
    plt.ylabel('target')
    plt.title('DecisionTreeRegressor vs LinearRegression')
    plt.legend()

    # ---------------------- #5 绘制决策树结构图（新增） ----------------------
    plt.figure(figsize=(12, 8), dpi=100)
    # 画深度为3的决策树（最能展示结构）
    plot_tree(
        model1,
        feature_names=['x'],  # 特征名
        filled=True,  # 填充颜色
        rounded=True,  # 圆角
        fontsize=10  # 字体大小
    )
    plt.title('决策树结构图 max_depth=1')

    plt.show()

    plt.figure(figsize=(12, 8), dpi=100)
    # 画深度为3的决策树（最能展示结构）
    plot_tree(
        model2,
        feature_names=['x'],        # 特征名
        filled=True,               # 填充颜色
        rounded=True,              # 圆角
        fontsize=10                # 字体大小
    )
    plt.title('决策树结构图 max_depth=3')

    plt.show()


if __name__ == '__main__':
    # 调用函数运行
    dm01_回归分类()