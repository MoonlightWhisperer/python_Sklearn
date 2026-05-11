"""
=========================================================================
XGBoost 详细原理与训练步骤
=========================================================================
1. XGBoost 是什么？
   XGBoost = Extreme Gradient Boosting（极端梯度提升）
   属于 GBDT 的优化升级版，速度更快、效果更稳、防止过拟合更强。

2. 核心思想
   - 串行训练多棵 CART 回归树
   - 每棵树学习**前一棵树的负梯度/残差**
   - 所有树加权求和 → 得到最终预测
   - 自带正则化，比普通 GBDT 更不容易过拟合

3. XGBoost 完整执行步骤
   1) 读取数据，划分特征 X 和标签 y
   2) 数据预处理（标签映射、缺失值处理）
   3) 划分训练集 / 测试集（保持类别分布一致）
   4) 定义 XGBoost 模型（多分类/二分类/回归）
   5) 训练模型（拟合梯度、迭代建树）
   6) 用网格搜索 / 交叉验证自动调最优参数
   7) 用最优模型预测并评估准确率
   8) 保存模型用于后续预测

4. 关键特点
   - 基学习器：CART 回归树（不用基尼指数）
   - 分裂准则：平方误差 / 梯度误差
   - 自带 L1、L2 正则化
   - 支持并行计算
   - 分类、回归任务都能做
=========================================================================
"""

# 模型保存与加载工具
import joblib

# 数值计算库
import numpy as np

# 数据处理库
import pandas as pd

# XGBoost 算法核心库
import xgboost as xgb

# 统计类别数量
from collections import Counter

# 数据集划分 + 网格搜索 + 分层交叉验证
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

# 模型评估指标
from sklearn.metrics import classification_report, accuracy_score

# 类别平衡权重
from sklearn.utils import class_weight


# ---------------------- 1. 读取数据集 ----------------------
# 读取红酒数据集，指定分隔符为 ;
df = pd.read_csv('./data/winequality-red.csv', sep=';')

# ---------------------- 2. 划分特征 X 和标签 y ----------------------
# x = 所有行，去掉最后一列（11个化学特征）
x = df.iloc[:,:-1]

# y = 所有行，只取最后一列（品质评分）
# -3 是为了把评分 3-8 映射成 0-5，方便多分类训练
y = df.iloc[:,-1] - 3

# 查看每个类别有多少样本
# print(Counter(y))

# ---------------------- 3. 划分训练集和测试集 ----------------------
# test_size=0.2：20%数据作为测试集
# random_state=42：固定随机种子，保证结果可复现
# stratify=y：分层抽样，保持训练集/测试集类别分布一致
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# 把训练集和测试集保存成文件（你注释掉了）
# pd.concat([x_train, y_train], axis=1).to_csv('./data/winequality-red_train.csv', index=False)
# pd.concat([x_test, y_test], axis=1).to_csv('./data/winequality-red_test.csv', index=False)

# ---------------------- 4. 定义基础 XGBoost 模型 ----------------------
estimator = xgb.XGBClassifier(
    max_depth=5,             # 每棵树的最大深度（控制复杂度）
    learning_rate=0.1,       # 学习率，控制每棵树的贡献大小
    n_estimators=100,        # 树的数量
    random_state=42,         # 固定随机种子
    objective='multi:softmax'# 多分类任务（输出类别）
)

# 计算类别平衡权重（解决样本不均衡问题）
# 传入训练集标签，自动计算每个样本的权重
class_weight.compute_sample_weight('balanced', y_train)

# ---------------------- 5. 训练基础模型 ----------------------
estimator.fit(x_train, y_train)

# 输出基础模型在测试集上的准确率
print(f'基础模型准确率：{estimator.score(x_test, y_test)}')

# 保存训练好的模型（你注释掉了）
# joblib.dump(estimator, './model/xgb_model.pkl')

# ---------------------- 6. 定义网格搜索参数范围 ----------------------
param_dict = {
    'max_depth': [2, 3, 5, 6, 7],       # 尝试不同树深度
    'n_estimators': [10, 20, 30, 40, 50], # 尝试不同树数量
    'learning_rate': [0.1, 0.2, 0.3, 0.4, 0.5] # 尝试不同学习率
}

# ---------------------- 7. 分层5折交叉验证 ----------------------
# n_splits=5：把数据分成5份，轮流用4份训练、1份验证
# shuffle=True：打乱数据顺序
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---------------------- 8. 网格搜索自动调参 ----------------------
# 自动遍历所有参数组合，找出效果最好的模型
gs_estimator = GridSearchCV(
    estimator=estimator,    # 基础模型
    param_grid=param_dict,  # 参数范围
    cv=skf                  # 交叉验证方式
)

# 在训练集上执行网格搜索
gs_estimator.fit(x_train, y_train)

# ---------------------- 9. 输出结果 ----------------------
# 输出测试集预测结果
print(f'测试集预测值：{gs_estimator.predict(x_test)}')

# 输出最优参数组合
print(f'最优模型参数：{gs_estimator.best_estimator_}')

# 输出交叉验证最高得分
print(f'交叉验证最优分数：{gs_estimator.best_score_}')

# 输出最优模型在测试集上的准确率
print(f'最优模型测试集准确率：{accuracy_score(y_test, gs_estimator.predict(x_test))}')