# -*- coding: utf-8 -*-
"""
LDA 线性判别分析 完整版详细讲解
LDA = Linear Discriminant Analysis

专门用于：有标签数据 → 分类任务专用降维
"""

# ==========================================
# 一、LDA 是什么（最通俗解释）
# ==========================================
'''
LDA 是一种【有监督】的线性降维算法。
它必须知道每个样本的标签（类别）。

核心目标：
让 同一类的数据 尽可能聚在一起
让 不同类的数据 尽可能离得远

一句话：
LDA 降维就是为了【更好分类】而生的。
'''

# ==========================================
# 二、LDA 核心思想（原理大白话）
# ==========================================
'''
LDA 要找一个最佳投影方向，满足两个条件：
1. 类内距离最小（同类抱团）
2. 类间距离最大（异类分开）

投影后，分类最轻松、最准确！

对比 PCA：
PCA：无监督，只管整体方差最大（保信息）
LDA：有监督，只管类别分开（保分类）
'''

# ==========================================
# 三、LDA 最重要特点
# ==========================================
'''
1. 有监督：必须传入标签 y
2. 线性降维
3. 专为分类任务设计
4. 最多只能降到【类别数 - 1】维
   例：3分类 → 最多2维
   例：2分类 → 最多1维
5. 降维后类别区分度极高
'''

# ==========================================
# 四、LDA 适用场景
# ==========================================
'''
✅ 适合：
1. 数据有标签，要做分类
2. 高维特征需要降维
3. 希望类别分得更清楚
4. 图像识别、人脸识别、风控分类、文本分类

❌ 不适合：
1. 无标签数据
2. 非线性复杂数据
3. 回归任务（不是用来预测数值）
'''

# ==========================================
# 五、完整代码：LDA 降维 + 可视化 + PCA对比
# ==========================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA

# ----------------------
# 解决中文、负号显示问题
# ----------------------
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

# ----------------------
# 1. 加载数据
# ----------------------
data = load_iris()
X = data.data
y = data.target

# ----------------------
# 2. 标准化
# ----------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ----------------------
# 3. LDA 降维（必须传 y）
# ----------------------
lda = LDA(n_components=2)
X_lda = lda.fit_transform(X, y)

# ----------------------
# 4. PCA 降维（对比）
# ----------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# ----------------------
# 5. 画图对比
# ----------------------
plt.figure(figsize=(12, 5))

# PCA
plt.subplot(1, 2, 1)
for i in range(3):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=f"Class {i}")
plt.title("PCA (unsupervised, keep variance)")
plt.legend()

# LDA
plt.subplot(1, 2, 2)
for i in range(3):
    plt.scatter(X_lda[y == i, 0], X_lda[y == i, 1], label=f"Class {i}")
plt.title("LDA (supervised, best for classification)")
plt.legend()

plt.tight_layout()
plt.show()

# ==========================================
# 六、LDA 核心总结（面试必背）
# ==========================================
'''
1. LDA 是有监督降维，需要标签
2. 目标：同类近，异类远
3. 专为分类任务设计
4. 最大维度 = 类别数 - 1
5. 分类效果远强于 PCA
6. 线性模型，无法处理非线性数据
'''

# ==========================================
# 七、一句话记住 LDA
# ==========================================
'''
有标签、做分类、要分开 → 用 LDA
'''