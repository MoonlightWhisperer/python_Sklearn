"""
CART 决策树（Classification and Regression Tree）:
    处理分类问题：
        基尼值：衡量数据集的不纯度，值越大代表样本类别越混乱，计算公式为 1 - 各类别概率的平方和，纯净数据集基尼值为0
        基尼指数：特征划分后，左右子数据集基尼值的加权平均值，权重为子数据集样本数量占比，用于评估特征划分的优劣
        处理过程：
        1. 初始化根节点为全部训练样本，判断停止条件：若节点样本类别完全纯净、样本数过少或无可用特征，直接设为叶节点，输出对应类别
        2. 遍历所有特征及特征的所有分裂点，计算每种划分的基尼指数，选取基尼指数最小的最优特征和分裂点
        3. 依据最优划分将当前节点样本分为两个子节点（CART为严格二叉树），对两个子节点递归重复步骤1-2，直至满足停止条件
        特征二分类：直接按特征的两个取值进行二叉划分，天然适配树结构
        特征三分类：不生成三叉树，将特征值拆分为两组（如A|BC、B|AC、C|AB），遍历所有二分组合选择最优划分
        特征n分类：将n个取值划分为「一个子集 + 剩余所有」的二分组合，遍历所有可能的二分方式，选择最优划分
        连续型特征：将数值排序，遍历相邻数值中点作为分割阈值，筛选最优分裂边界

AdaBoost：自适应提升算法
    核心思想：串联多个弱分类器（这里用深度=1的决策树桩）组成强分类器
    数学公式与完整流程：
    1. 初始化样本权重
       w_1i = 1/N, i=1,2,...,N
    2. 训练第 t 个弱分类器 h_t(x)，计算加权分类误差
       e_t = Σ(w_ti * I(h_t(xi)≠yi)) / Σ(w_ti)
       其中 I(·) 为指示函数，预测错误取 1，正确取 0
    3. 计算弱分类器权重 α_t
       α_t = 0.5 * ln( (1 - e_t) / e_t )
    4. 更新样本权重（归一化）
       w_{t+1,i} = w_ti * exp(-α_t) / Z_t  预测值=真实值
       w_{t+1,i} = w_ti * exp(α_t) / Z_t   预测值≠真实值
       Z_t 为归一化因子，保证所有权重和为 1
    5. 最终强分类器（加权投票）
       H(x) = sign( Σ(α_t * h_t(x)) )
    流程：
    1. 初始化所有样本权重相等
    2. 训练弱分类器，计算分类误差
    3. 根据误差更新弱分类器权重（误差越小，权重越大）
    4. 更新样本权重（分错的样本权重升高，重点学习）
    5. 重复训练多个弱分类器，最终加权投票得到预测结果
"""

import pandas as pd
import numpy as np
# AdaBoost分类器
from sklearn.ensemble import AdaBoostClassifier
# CART决策树基分类器
from sklearn.tree import DecisionTreeClassifier
# 绘图工具
import matplotlib.pyplot as plt
# 决策树可视化函数
from sklearn.tree import plot_tree

# ===================== 1. 加载训练集和测试集 =====================
# 读取泰坦尼克号训练数据（包含标签Survived）
train_data = pd.read_csv('./data/titanic_train.csv')
# 读取测试数据（无标签，需要预测结果）
test_data = pd.read_csv('./data/titanic_test.csv')

# 保存测试集乘客ID，用于最终结果输出
test_passenger_id = test_data['PassengerId'].copy()

# ===================== 2. 数据预处理（清洗+特征转换） =====================
# 用训练集年龄均值填充缺失值（避免数据泄露）
age_fill = train_data['Age'].mean()
# 用训练集登船港口众数填充缺失值
embarked_fill = train_data['Embarked'].mode()[0]
# 用训练集票价中位数填充缺失值（中位数更抗异常值）
fare_fill = train_data['Fare'].median()

def preprocess_data(df):
    """
    数据预处理函数：清洗数据、处理缺失值、类别特征数字化
    df: 待处理的DataFrame
    return: 处理好的特征数据
    """
    # 删除无用特征：ID、姓名、票号、船舱号（无预测价值）
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

    # 填充各列缺失值
    df['Age'] = df['Age'].fillna(age_fill)
    df['Embarked'] = df['Embarked'].fillna(embarked_fill)
    df['Fare'] = df['Fare'].fillna(fare_fill)

    # 类别特征映射为数值（机器学习只能处理数字）
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})       # 性别：男0，女1
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2}) # 登船港口编码

    return df

# 预处理训练集和测试集
df_train = preprocess_data(train_data)
df_test = preprocess_data(test_data)

# 拆分训练集：特征X 和 标签y
X_train = df_train.drop('Survived', axis=1)  # 特征
y_train = df_train['Survived']               # 标签（是否存活）
X_test = df_test                             # 测试集特征

# ===================== 3. 构建并训练 AdaBoost 模型 =====================
# 弱学习器：CART决策树（max_depth=1 称为决策树桩，是标准的AdaBoost弱分类器）
weak_tree = DecisionTreeClassifier(max_depth=1, random_state=42)

# 初始化AdaBoost分类器
ada_model = AdaBoostClassifier(
    estimator=weak_tree,       # 基分类器：CART树桩
    n_estimators=50,           # 弱分类器数量（迭代50轮）
    learning_rate=0.1,         # 学习率：控制每个基分类器的权重，防止过拟合
    random_state=42            # 固定随机种子，保证结果可复现
)

# 在训练集上训练模型
ada_model.fit(X_train, y_train)
# 对测试集进行预测
ada_pred = ada_model.predict(X_test)

# ===================== 4. 输出预测结果 =====================
# 组装结果：乘客ID + 预测是否存活
result = pd.DataFrame({
    'PassengerId': test_passenger_id,
    'AdaBoost_Prediction': ada_pred
})
print("\nAdaBoost Prediction Results (Top 10):")
print(result.head(10))

# ===================== 5. 可视化第一个基学习器（树桩） =====================
# 取出AdaBoost训练的第一个弱分类器
first_tree = ada_model.estimators_[0]

# 设置画布大小
plt.figure(figsize=(10, 6))
# 绘制决策树
plot_tree(
    first_tree,
    feature_names=X_train.columns,    # 特征名称
    class_names=['Not Survived', 'Survived'],  # 类别名称
    filled=True,              # 填充颜色（越纯颜色越深）
    rounded=True,             # 圆角节点
    fontsize=12               # 字体大小
)
plt.title('AdaBoost Base Learner (Decision Stump)', fontsize=15)
plt.show()

# ===================== 6. 打印每个弱分类器的权重 =====================
# AdaBoost会给每个弱分类器分配权重：准确率越高，权重越大
print("\nAdaBoost Estimator Weights:")
print(ada_model.estimator_weights_)

