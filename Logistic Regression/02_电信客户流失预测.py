# ======================== 第三方库导入（带详细解释）========================
# numpy：Python数值计算基础库，用于数组、数学运算
import numpy as np

# pandas：数据处理库，用于读取、清洗、转换表格数据
import pandas as pd

# matplotlib.pyplot：绘图库，用于画ROC曲线
import matplotlib.pyplot as plt

# StandardScaler：特征标准化工具，把数据缩放到均值0、方差1
from sklearn.preprocessing import StandardScaler

# train_test_split：把数据集随机拆分为训练集和测试集
from sklearn.model_selection import train_test_split

# LogisticRegression：逻辑回归算法（分类模型）
from sklearn.linear_model import LogisticRegression

# 模型评估指标：准确率、精确率、召回率、F1、ROC曲线、AUC面积
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc
)

# ======================== Matplotlib 中文显示设置 ========================
# 设置Matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei']
# 解决负号 - 显示成方块的问题
plt.rcParams['axes.unicode_minus'] = False

# ======================== 1. 加载数据 ========================
# pd.read_csv：读取CSV文件
# 参数：
#   filepath_or_buffer：文件路径（这里是相对路径 ./data/tel_data.csv）
# 返回值：DataFrame 表格型数据结构
df = pd.read_csv("./data/tel_data.csv")

# ======================== 2. 数据预处理 ========================
# df.drop：删除指定列/行
# 参数：
#   labels：要删除的列名 "customerID"
#   axis=1：表示删除列（axis=0表示删除行）
df = df.drop("customerID", axis=1)

# pd.to_numeric：把一列数据转成数值类型（float/int）
# 参数：
#   errors='coerce'：无法转换的值会变成 NaN（空值）
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# df.dropna：删除包含空值的行
# 参数：
#   subset=['TotalCharges']：只检查这一列是否有空值
df = df.dropna(subset=['TotalCharges'])

# 把 Yes/No 字符串列转成 1/0
yes_no_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in yes_no_cols:
    # df[col].map：按字典映射值
    # 参数：{'Yes':1, 'No':0} → 把Yes变成1，No变成0
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# 性别列映射：Male→1，Female→0
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

# 需要做独热编码的分类列
categorical_cols = [
    'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
]

# pd.get_dummies：独热编码（把文本分类列转成0/1数字列）
# 参数：
#   columns：要编码的列名列表
#   drop_first=True：删除第一个生成的哑变量，避免多重共线性
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# ======================== 3. 划分训练集/测试集 ========================
# X：所有特征（去掉目标列 Churn）
X = df.drop("Churn", axis=1)

# y：目标变量（客户是否流失）
y = df["Churn"]

# train_test_split：拆分训练集和测试集
# 参数：
#   X, y：特征和标签
#   test_size=0.2：测试集占 20%
#   random_state=42：固定随机种子，保证每次运行结果一样
# 返回：X训练集、X测试集、y训练集、y测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================== 4. 特征标准化 ========================
# 初始化标准化器
scaler = StandardScaler()

# scaler.fit_transform：先计算均值方差，再做标准化
X_train_scaled = scaler.fit_transform(X_train)

# scaler.transform：用训练集的均值方差对测试集做标准化
X_test_scaled = scaler.transform(X_test)

# ======================== 5. 训练逻辑回归模型 ========================
# LogisticRegression：逻辑回归分类器
# 参数：
#   max_iter=10000：最大迭代次数（默认100，数据复杂时不够用）
#   solver='lbfgs'：优化算法（适合小/中型数据集）
model = LogisticRegression(max_iter=10000, solver='lbfgs')

# model.fit：用训练数据训练模型
model.fit(X_train_scaled, y_train)

# ======================== 6. 预测与模型评估 ========================
# model.predict：输出预测类别（0/1）
y_pred = model.predict(X_test_scaled)

# model.predict_proba：输出预测概率
# [:, 1]：取“类别1”的概率（流失概率）
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

print("===== 模型评估 =====")

# accuracy_score：准确率 = 预测正确数 / 总数
# 参数：y_test真实标签，y_pred预测标签
print(f"准确率: {accuracy_score(y_test, y_pred):.2f}")

# precision_score：精确率 = 预测为正的样本中，真实为正的比例
print(f"精确率: {precision_score(y_test, y_pred):.2f}")

# recall_score：召回率 = 真实为正的样本中，被预测为正的比例
print(f"召回率: {recall_score(y_test, y_pred):.2f}")

# f1_score：精确率与召回率的调和平均
print(f"F1分数: {f1_score(y_test, y_pred):.2f}")

# ======================== 7. 绘制 ROC 曲线 ========================
# roc_curve：计算ROC曲线的 FPR、TPR
# 参数：
#   y_true：真实标签
#   y_score：预测概率/分数
# 返回：
#   fpr：假正例率
#   tpr：真正例率
#   thresholds：阈值（这里用 _ 表示不接收）
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

# auc：计算ROC曲线下面积（越大越好，最高1）
auc_score = auc(fpr, tpr)

# np.unique：对fpr去重，返回唯一值和对应索引
# 参数：return_index=True 返回下标
_, idx = np.unique(fpr, return_index=True)

# 根据索引取出去重后的fpr、tpr
fpr_u = fpr[idx]
tpr_u = tpr[idx]

# np.linspace：生成0到1之间均匀的500个点（用于平滑曲线）
fpr_smooth = np.linspace(0, 1, 500)

# np.interp：一维线性插值，把曲线变平滑
tpr_smooth = np.interp(fpr_smooth, fpr_u, tpr_u)

# plt.figure：创建画布
# 参数：figsize=(宽, 高)
plt.figure(figsize=(6, 4))

# plt.plot：画线
# 参数：
#   linewidth=2：线条宽度
#   label：图例文字
plt.plot(fpr_smooth, tpr_smooth, linewidth=2, label=f"AUC = {auc_score:.2f}")

# 画对角线（随机猜测的参考线）
# 'k--'：黑色虚线
plt.plot([0, 1], [0, 1], 'k--')

# 设置坐标轴标签
plt.xlabel("FPR (假正例率)")
plt.ylabel("TPR (真正例率)")

# 设置标题
plt.title("ROC 曲线")

# 显示图例
plt.legend()

# 显示网格，alpha=0.3 透明度
plt.grid(alpha=0.3)

# 显示图片
plt.show()

# 输出AUC最终值
print(f"\nAUC 值: {auc_score:.2f}")