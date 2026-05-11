# -*- coding: utf-8 -*-
"""
Dimensionality Reduction 主成分分析 超详细讲解 + 代码实现
内容包括：
1. Dimensionality Reduction 是什么（通俗解释）
2. Dimensionality Reduction 解决什么问题
3. Dimensionality Reduction 核心数学原理
4. 手动实现 Dimensionality Reduction（帮助理解本质）
5. sklearn 快速使用 Dimensionality Reduction
6. Dimensionality Reduction 可视化降维效果
7. Dimensionality Reduction 总结 + 注意事项
"""

# ==============================================
# 一、Dimensionality Reduction 最通俗理解
# ==============================================
'''
Dimensionality Reduction = Principal Component Analysis 主成分分析
作用：把【高维数据】压缩成【低维数据】，同时保留最多信息。

大白话：
把一堆乱糟糟的点，找到一个最能“摊开数据”的方向，
把数据投影过去，丢掉不重要的方向，实现降维。

核心目标：保留最大方差 = 保留最多信息
'''

# ==============================================
# 二、Dimensionality Reduction 解决什么问题
# ==============================================
'''
1. 维度灾难：特征太多，模型慢、过拟合
2. 特征冗余：多个特征高度相关
3. 可视化：把高维数据降到2D/3D画图
4. 降噪：去掉噪声维度
'''

# ==============================================
# 三、Dimensionality Reduction 核心步骤（数学版，必须懂）
# ==============================================
'''
Dimensionality Reduction 一共 5 步：
1. 数据标准化（均值=0，方差=1）
2. 计算协方差矩阵
3. 计算协方差矩阵的 特征值 + 特征向量
4. 按特征值从大到小排序，选前 k 个主成分
5. 数据投影到新空间，得到降维结果
'''

# ==============================================
# 四、导入库
# ==============================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文：黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常
# ==============================================
# 五、手动实现 Dimensionality Reduction（最能理解原理）
# ==============================================
def my_pca(X, n_components):
    """
    手动实现 Dimensionality Reduction
    :param X: 原始数据 (样本数, 特征数)
    :param n_components: 降到几维
    :return: 降维后的数据
    """
    # 1. 标准化
    X = StandardScaler().fit_transform(X)

    # 2. 计算协方差矩阵
    cov_mat = np.cov(X.T)  # (特征数, 特征数)

    # 3. 计算特征值、特征向量
    eigenvalues, eigenvectors = np.linalg.eig(cov_mat)

    # 4. 排序 + 选前k个主成分
    sorted_idx = np.argsort(eigenvalues)[::-1]
    topk_eigenvec = eigenvectors[:, sorted_idx[:n_components]]

    # 5. 投影降维
    X_pca = np.dot(X, topk_eigenvec)
    return X_pca

# ==============================================
# 六、生成测试数据（2维 → 降到1维，方便可视化）
# ==============================================
X, y = make_blobs(n_samples=100, n_features=2, centers=2, random_state=42)

# 手动 Dimensionality Reduction 降维
X_pca_manual = my_pca(X, n_components=1)

# Sklearn Dimensionality Reduction 降维（官方版）
pca = PCA(n_components=1)
X_pca_sklearn = pca.fit_transform(X)

# ==============================================
# 七、查看 Dimensionality Reduction 关键信息
# ==============================================
print("=" * 50)
print("Dimensionality Reduction 主成分方向（投影方向）\n", pca.components_)
print("各主成分方差贡献（信息保留比例）\n", pca.explained_variance_ratio_)
print("总信息保留比例：", sum(pca.explained_variance_ratio_))
print("=" * 50)

# ==============================================
# 八、可视化：原始数据 vs 降维后
# ==============================================
plt.figure(figsize=(12, 4))

# 原始2D数据
plt.subplot(1, 3, 1)
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("原始数据 (2D)")
plt.xlabel("特征1")
plt.ylabel("特征2")

# 手动PCA降维
plt.subplot(1, 3, 2)
plt.scatter(X_pca_manual, np.zeros_like(X_pca_manual), c=y)
plt.title("手动 Dimensionality Reduction 降维 (1D)")

# Sklearn PCA降维
plt.subplot(1, 3, 3)
plt.scatter(X_pca_sklearn, np.zeros_like(X_pca_sklearn), c=y)
plt.title("Sklearn Dimensionality Reduction 降维 (1D)")

plt.tight_layout()
plt.show()

# ==============================================
# 九、Dimensionality Reduction 高维实战（比如 10维 → 2维）
# ==============================================
# 生成10维数据
X_high, _ = make_blobs(n_samples=200, n_features=10, centers=3, random_state=66)

# 降到2维
pca_high = PCA(n_components=2)
X_low = pca_high.fit_transform(X_high)

print(f"原始维度：{X_high.shape}")
print(f"降维后维度：{X_low.shape}")
print(f"总共保留信息：{sum(pca_high.explained_variance_ratio_):.2%}")

# 画图
plt.figure(figsize=(6,4))
plt.scatter(X_low[:,0], X_low[:,1])
plt.title("10维 → 2维 Dimensionality Reduction 降维")
plt.show()

# ==============================================
# 十、Dimensionality Reduction 最重要总结（面试必背）
# ==============================================
'''
1. Dimensionality Reduction 是无监督线性降维算法
2. 核心：保留最大方差方向 = 保留最多信息
3. 必须标准化！！！（否则量纲影响极大）
4. 降维后特征失去物理含义（不可解释）
5. 无法处理非线性结构
6. 主要用于：特征压缩、去冗余、可视化
'''

# ==============================================
# 十一、Dimensionality Reduction 使用口诀
# ==============================================
'''
特征太多跑不动 → 用PCA
特征相关冗余高 → 用PCA
想画高维分布图 → 用PCA
追求可解释性 → 不要用PCA
数据非线性强 → 不要用PCA
'''