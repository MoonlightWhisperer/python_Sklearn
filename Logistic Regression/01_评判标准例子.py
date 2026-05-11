# ==============================================
# 逻辑回归完整实战 + 评估指标含义 + 平滑 ROC/AUC 绘图（修复版）
# ==============================================
# 【评估指标含义说明】
# 1. 准确率 Accuracy
#    所有样本中，预测正确的比例（正负样本都算）
#    公式：(TP+TN) / (TP+TN+FP+FN)
#    缺点：样本不平衡时不可靠

# 2. 精确率 Precision
#    预测为正的样本中，真正为正的比例
#    公式：TP / (TP+FP)
#    用途：关心“别错杀好人”（如垃圾邮件过滤）

# 3. 召回率 Recall
#    真实为正的样本中，被成功找出来的比例
#    公式：TP / (TP+FN)
#    用途：关心“别漏掉坏人”（如疾病检测、风控）

# 4. F1分数
#    精确率与召回率的调和平均，兼顾两者
#    公式：2*(P*R)/(P+R)
#    用途：不平衡数据最常用的综合指标

# 5. ROC 曲线
#    横轴：FPR 假正例率（负样本被判成正的比例）
#    纵轴：TPR 真正例率（正样本被判对的比例）
#    曲线越靠近左上角，模型越强

# 6. AUC 值
#    ROC 曲线下的面积，取值 0.5~1
#    AUC=0.5 → 随机猜
#    AUC>0.8 → 模型很好
#    AUC>0.9 → 模型优秀
# ==============================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

# 1. 生成模拟二分类数据
X, y = make_classification(
    n_samples=1000, n_features=5, random_state=42
)

# 2. 划分训练集测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 训练逻辑回归
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 4. 预测
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 5. 评估指标
acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("===== 模型评估指标 =====")
print(f"准确率: {acc:.2f}")
print(f"精确率: {precision:.2f}")
print(f"召回率: {recall:.2f}")
print(f"F1分数: {f1:.2f}")

# 6. 绘制 【平滑】 ROC 曲线 & 计算 AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
auc_score = auc(fpr, tpr)

# ===================== 平滑曲线代码 =====================
# 1. 先去重并排序，避免重复值导致插值失败
_, unique_idx = np.unique(fpr, return_index=True)
fpr_unique = fpr[unique_idx]
tpr_unique = tpr[unique_idx]

# 2. 生成高密度点进行插值
fpr_smooth = np.linspace(0, 1, 500)
tpr_smooth = np.interp(fpr_smooth, fpr_unique, tpr_unique)
# ============================================================

plt.figure(figsize=(6, 4))
plt.plot(fpr_smooth, tpr_smooth, linewidth=2, label=f"AUC = {auc_score:.3f}")
plt.plot([0,1],[0,1], 'k--', linewidth=1.5)
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC")
plt.legend()
plt.grid(alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.show()

print(f"\nAUC 值: {auc_score:.3f}")