"""
CART 决策树（Classification and Regression Tree）:
    处理分类问题：
        基尼值：衡量数据集的不纯度，值越大代表样本类别越混乱，计算公式为 1 - 各类别概率的平方和，纯净数据集基尼值为0
        基尼指数：特征划分后，左右子数据集基尼值的加权平均值，权重为子数据集样本数量占比，用于评估特征划分的优劣
        处理过程：
        1. 初始化根节点为全部训练样本，判断停止条件：若节点样本类别完全纯净、样本数过少或无可用特征，直接设为叶节点
        2. 遍历所有特征及分裂点，计算基尼指数，选择基尼指数最小的最优特征与分裂点
        3. 严格二叉划分，递归构建子树，直到满足停止条件
        离散特征：自动做二分组合划分；连续特征：取中点作为阈值划分

GBDT（Gradient Boosting Decision Tree，梯度提升决策树）:CART 回归树（GBDT 专用）
    核心思想：串行迭代训练多棵CART回归树，**后一棵树专门拟合前序模型的负梯度（残差）**，每一轮都沿着损失函数梯度方向修正误差，累加所有决策树结果构成强预测模型
    本质：迭代式梯度下降 + CART树拟合残差，串行提升，不能并行

    一、基本符号
        训练集：(x_i, y_i)，i=1,2,...,n
        迭代轮次：t = 1,2,...,T  共训练T棵CART树
        F_{t-1}(x)：前 t-1 棵树累加得到的模型预测值
        L(y, F(x))：损失函数（回归常用平方损失，分类常用对数损失）

    二、完整详细执行过程
    1. 初始化模型
        初始模型 F₀(x) 为全局最优常数，使整体损失最小；
        平方损失下直接取所有真实值均值：F₀(x) = mean(y_i)

    2. 计算负梯度（伪残差）
        对每个样本计算损失函数关于当前预测值的负梯度，作为第t棵CART树要拟合的新标签：
        r_{ti} = - ∂L(y_i, F_{t-1}(x_i)) / ∂F_{t-1}(x_i)
        平方损失 L = 1/2(y_i - F)² 时，伪残差就是真实残差：r_{ti} = y_i - F_{t-1}(x_i)

    3. 训练第 t 棵 CART 回归树
        以原始特征x为输入、伪残差r_t为标签，训练一棵CART回归树；
        这棵树不学原始y，只学前面模型**没预测准的误差**

    4. 求解树每个叶节点最优拟合值
        对CART树每个叶节点，求解最优输出值γ，使得该节点损失最小；
        用来修正当前残差预测

    5. 更新整体模型（引入学习率η）
        控制每棵树的贡献幅度，防止过拟合：
        F_t(x) = F_{t-1}(x) + η * 第t棵CART树预测值

    6. 迭代循环
        重复步骤2~5，依次训练第1、2...T棵CART树；
        直到达到设定树数量、或残差足够小、损失不再下降，停止迭代

    7. 最终预测结果
        所有CART树累加求和：
        F_T(x) = F₀(x) + η * (tree₁(x) + tree₂(x) + ... + tree_T(x))

    三、关键特点
    1. 基学习器只能用CART回归树，不管分类还是回归任务
    2. 串行训练，下一棵树依赖上一棵树结果，无法并行
    3. 每棵树拟合的是负梯度/残差，不是原始标签
    4. 学习率η越小，需要的树数量越多，泛化效果更好
    5. 优势：拟合非线性能力强、自动特征交互、无需特征归一化、预测精度高、可自动筛选特征
"""

# 导入所需工具库
import pandas as pd
import numpy as np
# CART分类树 + GBDT（梯度提升树，基于CART串行集成）
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
# 绘图与决策树可视化工具
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# ===================== 1. 读取独立的训练集 + 测试集 =====================
# 读取泰坦尼克号训练数据（包含标签Survived：是否生还）
train_data = pd.read_csv('./data/titanic_train.csv')
# 读取独立测试数据（无标签，仅用于模型预测）
test_data = pd.read_csv('./data/titanic_test.csv')

# ===================== 2. 数据预处理（核心：仅用训练集统计值，避免数据泄露） =====================
# 保存测试集乘客ID，用于最终输出预测结果表格
test_passenger_id = test_data['PassengerId'].copy()

# 定义统一的特征清洗与编码函数
def preprocess_data(df, is_train=True):
    """
    数据预处理：删除无用特征、填充缺失值、类别特征数字化
    df: 待处理数据
    is_train: 是否为训练集（训练集计算填充值，测试集直接使用）
    """
    # 丢弃无关特征：ID、姓名、船票、客舱（无预测意义/缺失值过多）
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

    # 缺失值处理：只在训练集计算均值/众数/中位数，测试集禁止重新计算（防止数据泄露）
    if is_train:
        # 训练集：计算年龄均值、登船港口众数、票价中位数
        age_mean = train_data['Age'].mean()
        embarked_mode = train_data['Embarked'].mode()[0]
        fare_median = train_data['Fare'].median()
        # 声明全局变量，供测试集使用相同填充规则
        global age_fill, embarked_fill, fare_fill
        age_fill = age_mean
        embarked_fill = embarked_mode
        fare_fill = fare_median

    # 统一填充缺失值
    df['Age'] = df['Age'].fillna(age_fill)          # 年龄用均值填充
    df['Embarked'] = df['Embarked'].fillna(embarked_fill)  # 港口用众数填充
    df['Fare'] = df['Fare'].fillna(fare_fill)       # 票价用中位数填充（关键修复！）

    # 类别特征编码：文字 → 数字（机器学习模型只能处理数值型特征）
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})       # 性别：男0 女1
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2}) # 登船港口编码

    return df

# 预处理训练集与测试集
df_train = preprocess_data(train_data, is_train=True)
df_test = preprocess_data(test_data, is_train=False)

# 检查是否还有缺失值（调试用）
print("训练集缺失值情况：")
print(df_train.isnull().sum())
print("\n测试集缺失值情况：")
print(df_test.isnull().sum())

# 划分特征与标签
X_train = df_train.drop('Survived', axis=1)  # 训练集特征
y_train = df_train['Survived']               # 训练集标签（是否存活）
X_test = df_test                             # 测试集特征（无标签）

# ===================== 3. GBDT 梯度提升树建模（核心模块） =====================
# 初始化GBDT分类模型（全部基于CART决策树构建）
gbdt_model = GradientBoostingClassifier(
    n_estimators=100,        # 迭代训练100棵CART树（集成的弱学习器数量）
    learning_rate=0.1,       # 学习率：控制每棵树的贡献大小，值越小模型越稳定
    max_depth=3,             # 限制单棵树深度，防止过拟合
    random_state=42          # 固定随机种子，保证结果可复现
)

# 在训练集上训练GBDT模型
gbdt_model.fit(X_train, y_train)
# 对测试集进行预测
gbdt_pred = gbdt_model.predict(X_test)

# ===================== 4. 输出并保存 GBDT 预测结果 =====================
# 构建结果表：乘客ID + 模型预测值
result = pd.DataFrame({
    'PassengerId': test_passenger_id,
    'GBDT预测结果': gbdt_pred
})

# 打印前10条结果查看
print("GBDT 模型预测结果（前10条）：")
print(result.head(10))

# 保存完整预测结果到CSV文件
result.to_csv('./data/titanic_pred_result_gbdt.csv', index=False)
print("\n预测结果已保存至 ./data/titanic_pred_result_gbdt.csv")

# ===================== 5. 可视化 GBDT 中的第一棵决策树 =====================
# GBDT是多棵树集成，这里取出第1棵CART树用于可视化
first_tree = gbdt_model.estimators_[0, 0]

# 设置画布大小
plt.figure(figsize=(15, 10))
# 绘制决策树
plot_tree(
    first_tree,
    feature_names=X_train.columns,    # 显示特征名称
    class_names=['Not Survived', 'Survived'],  # 分类类别名称
    filled=True,              # 按类别填充颜色，纯度越高颜色越深
    rounded=True,             # 圆角节点，更美观
    fontsize=10               # 字体大小
)
plt.title('GBDT - First Decision Tree (Titanic)', fontsize=15)
plt.show()