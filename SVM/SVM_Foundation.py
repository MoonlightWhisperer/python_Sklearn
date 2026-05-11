# -*- coding: utf-8 -*-
"""
支持向量机 SVM 完整原理详解 + 理论讲解 + 代码实现 + 可视化
【完整版：包含 硬间隔/软间隔 + 所有核函数详细解释】
全部内容整合在单个Python文件中
"""

"""
===============================
一、SVM 核心原理详细解释
===============================
1. 核心思想
支持向量机(SVM)是二分类模型，核心目标：
寻找一个最优超平面，使得两类样本之间的间隔(Margin)最大化。

2. 关键概念
(1) 超平面
二维是直线，三维是平面，高维统称为超平面，作为分类决策边界。

(2) 间隔 Margin
超平面到最近两类样本点的距离之和，SVM追求最大化这个间隔。

(3) 支持向量
落在间隔边界上的样本点，只有这些点决定超平面位置，其余点不影响模型。

===============================
二、硬间隔 vs 软间隔 详细对比
===============================
1. 硬间隔 Hard Margin
- 要求：所有样本必须 100% 正确分类，不允许任何错误
- 适用：数据**完全线性可分**，无噪声、无异常值
- 缺点：非常脆弱，只要有一个噪声点，边界就会严重变形
- 数学：约束条件严格 yi(w·xi+b) ≥ 1，无松弛变量

2. 软间隔 Soft Margin（实际使用的SVM）
- 要求：允许少量样本分类错误，追求整体间隔最大 + 少量错误
- 适用：**现实数据**（几乎所有真实场景都有噪声、不完全可分）
- 核心参数：惩罚系数 C
  C 越大 → 惩罚越重，越不想犯错 → 间隔变窄，容易过拟合
  C 越小 → 惩罚越轻，允许更多错误 → 间隔变宽，模型更简单
- 优点：鲁棒性强，抗噪声，泛化能力更好

【一句话总结】
硬间隔：完美分类，但容易过拟合、不抗噪
软间隔：允许小错误，泛化强，是真实SVM的标准形式

===============================
三、SVM 核函数 详细解释（4种常用核）
===============================
核函数作用：低维空间线性不可分 → 映射到高维 → 线性可分
不用真的计算高维坐标，核函数直接算高维内积，速度极快（核技巧）

1. linear 线性核
- 公式：K(xi,xj) = xi·xj
- 特点：最简单，只产生直线/平面决策边界
- 适用：高维数据（如文本、词向量）、样本量大、特征多
- 优点：速度快，解释性强
- 缺点：无法处理非线性数据

2. rbf 高斯核（最常用、万能核）
- 公式：K(xi,xj)=exp(-γ||xi-xj||²)
- 特点：可以拟合任意复杂的非线性边界
- 适用：大多数现实场景（图像、表格、非线性数据）
- 参数 gamma：
  gamma大 → 只关注近处点 → 边界曲折 → 过拟合
  gamma小 → 关注远处点 → 边界平滑 → 欠拟合
- 优点：效果最好，通用性最强
- 缺点：计算慢，参数需要调优

3. poly 多项式核
- 公式：K(xi,xj)=(xi·xj + r)^d
- 特点：能拟合曲线边界，但比RBF弱
- 适用：有先验知识，数据符合多项式分布
- 优点：比RBF快，适合特定非线性场景
- 缺点：d过大容易数值不稳定

4. sigmoid 核
- 公式：K(xi,xj)=tanh(αxi·xj + r)
- 特点：类似神经网络激活函数
- 适用：特定深度学习前置场景
- 缺点：实际中效果一般，很少用

【核函数选择口诀】
- 高维稀疏特征 → 用 linear
- 低维稠密 + 非线性 → 用 rbf
- 有多项式规律 → 用 poly
- 默认优先选 rbf！

===============================
四、SVM 完整工作流程
===============================
步骤1：输入带标签训练样本
步骤2：选择 硬间隔/软间隔，设定惩罚系数C
步骤3：选择核函数（linear/rbf/poly/sigmoid）
步骤4：构造最大化间隔优化目标，带分类约束条件
步骤5：转化为拉格朗日对偶问题求解
步骤6：求得支持向量与超平面参数
步骤7：用超平面对新样本分类预测

===============================
五、数学核心
===============================
最优超平面：w·x + b = 0
间隔最大化等价于最小化 (1/2)||w||²
软间隔约束：yi(w·xi + b) ≥ 1 - ξi
ξi 是松弛变量，允许样本越过边界
"""

# 导入库
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文：黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常
# 固定随机种子，结果可复现
np.random.seed(42)

# 生成非线性月牙数据集
X, y = datasets.make_moons(n_samples=200, noise=0.2, random_state=42)

# 划分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ======================
# 训练 4种核函数 SVM
# ======================
svm_linear = SVC(kernel='linear', C=1.0)
svm_rbf = SVC(kernel='rbf', C=1.0, gamma=0.5)
svm_poly = SVC(kernel='poly', C=1.0, degree=3)
svm_sigmoid = SVC(kernel='sigmoid', C=1.0)

svm_linear.fit(X_train, y_train)
svm_rbf.fit(X_train, y_train)
svm_poly.fit(X_train, y_train)
svm_sigmoid.fit(X_train, y_train)

# 模型预测与评估
y_pred_linear = svm_linear.predict(X_test)
y_pred_rbf = svm_rbf.predict(X_test)
y_pred_poly = svm_poly.predict(X_test)
y_pred_sigmoid = svm_sigmoid.predict(X_test)

acc_linear = accuracy_score(y_test, y_pred_linear)
acc_rbf = accuracy_score(y_test, y_pred_rbf)
acc_poly = accuracy_score(y_test, y_pred_poly)
acc_sigmoid = accuracy_score(y_test, y_pred_sigmoid)

# 输出结果
print("=" * 70)
print("【SVM 四种核函数 测试集准确率对比】")
print("线性核 linear    ：{:.4f}".format(acc_linear))
print("高斯核 rbf       ：{:.4f}".format(acc_rbf))
print("多项式核 poly    ：{:.4f}".format(acc_poly))
print("Sigmoid核        ：{:.4f}".format(acc_sigmoid))
print("-" * 70)
print("线性核 支持向量个数：", len(svm_linear.support_vectors_))
print("高斯核 支持向量个数：", len(svm_rbf.support_vectors_))
print("多项式核 支持向量个数：", len(svm_poly.support_vectors_))
print("Sigmoid核 支持向量个数：", len(svm_sigmoid.support_vectors_))
print("=" * 70)

# 定义绘制决策边界与支持向量的函数
def plot_svm_boundary(model, X, y, title_text):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.6, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.coolwarm, edgecolors='k')

    # 标记支持向量
    sv = model.support_vectors_
    plt.scatter(sv[:, 0], sv[:, 1], s=180, linewidth=2,
                facecolors='none', edgecolors='black', label='支持向量')
    plt.title(title_text, fontsize=13)
    plt.legend()
    plt.tight_layout()

# 绘制所有核函数的SVM结果
plot_svm_boundary(svm_linear, X, y, "线性核 SVM 决策边界")
plot_svm_boundary(svm_rbf, X, y, "RBF高斯核 SVM 决策边界")
plot_svm_boundary(svm_poly, X, y, "多项式核 SVM 决策边界")
plot_svm_boundary(svm_sigmoid, X, y, "Sigmoid核 SVM 决策边界")

# 显示所有图像
plt.show()