# -*- coding: utf-8 -*-
"""
UMAP 降维 超详细完整版讲解
全称：Uniform Manifold Approximation and Projection
地位：目前工业界&科研界最火的降维 & 可视化算法
"""

# ==============================================
# 一、UMAP 是什么？（大白话终极解释）
# ==============================================
'''
UMAP 是一种【非线性、无监督】的顶级降维算法。

简单理解：
1. PCA 只会看“直线、平面”，遇到弯弯曲曲的数据就废了
2. UMAP 把数据看成“卷起来的纸、弯曲的流形”
3. 它能温柔地把数据“展开铺平”，**原来挨在一起的点，降维后还挨在一起**
4. 速度比 t-SNE 快 10~100 倍，还能保留全局结构

一句话总结：
专治【复杂、弯曲、非线性】数据，可视化效果封神，大数据也能跑！
'''

# ==============================================
# 二、UMAP 核心思想（3句话背会）
# ==============================================
'''
1. 保留拓扑结构：高维空间谁和谁近，低维必须保持
2. 局部+全局兼顾：既保住小圈子聚类，又保住大框架分布
3. 非线性强：能处理 PCA/LDA 搞不定的弯曲复杂数据
'''

# ==============================================
# 三、UMAP 最核心优势（为什么它最火？）
# ==============================================
'''
✅ 优势吊打传统算法：
1. 可视化效果极好（聚类分得清清楚楚）
2. 速度极快（比 t-SNE 快太多，支持万级/十万级数据）
3. 非线性能力强（弯曲数据、螺旋数据、复杂结构全能解）
4. 既能画图，又能做特征降维（给模型输入）
5. 无监督，不需要标签
'''

# ==============================================
# 四、UMAP 适用场景（什么时候必用 UMAP）
# ==============================================
'''
1. 高维数据可视化（首选！画出来最清晰、最好看）
2. 数据有非线性结构（弯曲、螺旋、不规则形状）
3. 数据量大（PCA 太简单，t-SNE 太慢）
4. 单细胞测序、图像特征、NLP 词向量、推荐系统特征
5. 既要降维，又要保留聚类结构
'''

# ==============================================
# 五、UMAP 不适用场景
# ==============================================
'''
1. 纯简单线性数据 → 用 PCA 更快
2. 带标签、专门做分类任务 → 优先 LDA
3. 极度追求极简、零参数 → 不适合
'''

# ==============================================
# 六、完整代码实战：UMAP 降维 + 可视化 + 对比 PCA/LDA
# ==============================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from umap import UMAP

# 解决绘图中文/负号显示问题
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['SimHei']

# ----------------------
# 1. 加载数据（鸢尾花 4维 → 2维）
# ----------------------
data = load_iris()
X = data.data
y = data.target
class_names = data.target_names

# 标准化（所有降维算法都建议做）
X = StandardScaler().fit_transform(X)

# ----------------------
# 2. 三大算法降维
# ----------------------
# PCA
X_pca = PCA(n_components=2).fit_transform(X)

# LDA（必须传标签）
X_lda = LDA(n_components=2).fit_transform(X, y)

# UMAP（核心！）
X_umap = UMAP(n_components=2, random_state=42,n_jobs=1).fit_transform(X)

# ----------------------
# 3. 绘图对比：UMAP 效果最强
# ----------------------
plt.figure(figsize=(18, 5))

# PCA
plt.subplot(1, 3, 1)
for i in range(3):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=class_names[i])
plt.title("PCA 降维\n(线性、无监督、保方差)")
plt.legend()

# LDA
plt.subplot(1, 3, 2)
for i in range(3):
    plt.scatter(X_lda[y == i, 0], X_lda[y == i, 1], label=class_names[i])
plt.title("LDA 降维\n(有监督、分类专用)")
plt.legend()

# UMAP
plt.subplot(1, 3, 3)
for i in range(3):
    plt.scatter(X_umap[y == i, 0], X_umap[y == i, 1], label=class_names[i])
plt.title("UMAP 降维\n(非线性、可视化最强、最火)")
plt.legend()

plt.tight_layout()
plt.show()

# ==============================================
# 七、UMAP 终极总结（面试/工作必背）
# ==============================================
'''
1. UMAP = 非线性无监督降维 + 可视化神器
2. 兼顾局部聚类 + 全局结构，效果远超 PCA/LDA
3. 速度快，支持大数据
4. 专门处理复杂非线性数据
5. 画图首选 UMAP，工业界标配
'''

# ==============================================
# 八、一句话记住 UMAP
# ==============================================
'''
数据复杂、要画好看的图、要最好效果 → 直接用 UMAP
'''