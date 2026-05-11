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

随机森林（Random Forest）:
    集成学习算法，核心由多棵独立的CART决策树组成
    原理：通过自助采样生成不同训练集，训练多棵树，最终投票/平均输出结果
    优势：比单棵CART树更稳定、泛化能力更强，有效防止过拟合
"""
# 导入所需工具库
import pandas as pd
import numpy as np
# CART分类树 + 随机森林
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
# 决策树可视化工具
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# ===================== 1. 读取独立的训练集 + 测试集 =====================
# 读取训练集（有标签：是否生还）
train_data = pd.read_csv('./data/titanic_train.csv')
# 读取独立测试集（无标签，仅用于预测）
test_data = pd.read_csv('./data/titanic_test.csv')

# ===================== 2. 数据预处理（核心：仅用训练集统计值，避免数据泄露） =====================
# 保存测试集的乘客ID，用于后续输出预测结果
test_passenger_id = test_data['PassengerId'].copy()

# 定义统一的特征处理函数
def preprocess_data(df, is_train=True):
    # 丢弃无关特征：乘客ID、姓名、船票、客舱（缺失值过多无意义）
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

    # 处理缺失值：训练集计算均值/众数，测试集直接使用训练集结果
    if is_train:
        # 训练集：计算填充值并保存
        age_mean = train_data['Age'].mean()
        embarked_mode = train_data['Embarked'].mode()[0]
        # 保存为全局变量，供测试集使用
        global age_fill, embarked_fill
        age_fill = age_mean
        embarked_fill = embarked_mode

    # 统一填充缺失值
    df['Age'] = df['Age'].fillna(age_fill)
    df['Embarked'] = df['Embarked'].fillna(embarked_fill)

    # 类别特征编码：文字转数字（CART无法处理字符串）
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

    return df

# 处理训练集和测试集
df_train = preprocess_data(train_data, is_train=True)
df_test = preprocess_data(test_data, is_train=False)

# 划分特征和标签
# 训练集：有标签Survived
X_train = df_train.drop('Survived', axis=1)
y_train = df_train['Survived']
# 测试集：无标签，仅输入特征
X_test = df_test

# ===================== 3. CART 决策树建模（单棵树） =====================
cart_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)
cart_model.fit(X_train, y_train)
# CART预测
cart_pred = cart_model.predict(X_test)

# ===================== 4. 随机森林建模（多棵CART树集成） =====================
rf_model = RandomForestClassifier(
    n_estimators=100,    # 包含100棵CART决策树
    criterion='gini',    # 同样使用基尼系数划分节点
    max_depth=3,         # 限制单棵树深度，防止过拟合
    random_state=42,
    n_jobs=-1            # 调用全部CPU核心，加速训练
)
rf_model.fit(X_train, y_train)
# 随机森林预测
rf_pred = rf_model.predict(X_test)

# ===================== 5. 输出并保存两个模型的预测结果 =====================
result = pd.DataFrame({
    'PassengerId': test_passenger_id,
    'CART预测结果': cart_pred,
    '随机森林预测结果': rf_pred
})
print("模型预测结果对比（前10条）：")
print(result.head(10))

# 保存完整结果
result.to_csv('./data/titanic_pred_result.csv', index=False)
print("\n预测结果已保存至 ./data/titanic_pred_result.csv")

# ===================== 6. 可视化单棵CART决策树（随机森林无需可视化） =====================
plt.figure(figsize=(15, 10))
plot_tree(
    cart_model,
    feature_names=X_train.columns,
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title('CART Decision Tree (Titanic Survival Prediction)', fontsize=15)
plt.show()