# ========================================
# KNN回归完整代码 + 详细解释 + 结果分析
# ========================================

# 1. 导入必要的库
from sklearn.neighbors import KNeighborsRegressor  # K近邻回归模型
import numpy as np  # 用于数值计算（可选，这里用于距离计算演示）

# 2. 准备训练数据和测试数据
# 训练特征：6个样本，每个样本3个特征（特征维度必须统一）
x_train = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [3, 6, 9], [1, 4, 7], [2, 6, 8]]
# 训练目标值：对应6个样本的真实结果（连续数值，回归专用）
y_train = [2, 3, 4, 5, 6, 7]
# 测试样本：1个待预测样本，必须是二维数组格式（sklearn要求输入统一为二维）
X_test = [[0, 4, 7]]

# 3. 创建KNN回归模型对象
estimator = KNeighborsRegressor(n_neighbors=3)  # K值=3，核心参数

# ------------------------------
# 代码解释：
# - estimator：模型实例（可理解为"预测机器人"）
# - KNeighborsRegressor()：创建KNN回归模型
# - n_neighbors=3：设置K值=3，即找最近的3个邻居
# - KNN回归预测规则：计算最近3个邻居的目标值的平均值作为预测结果
# - 对比分类：KNN分类是投票选最多类别，回归是求平均得连续值
# ------------------------------


# 4. 模型训练（KNN是惰性学习，这一步仅存储训练数据）
estimator.fit(x_train, y_train)

# ------------------------------
# 代码解释：
# - fit()：模型训练方法，接收两个参数：特征数据和目标值
# - KNN算法特点：训练阶段不做复杂计算，仅存储训练数据
# - 训练过程：模型记住所有x_train和对应的y_train，为后续预测做准备
# ------------------------------


# 5. 模型预测（核心步骤：计算距离→找邻居→求平均）
y_predict = estimator.predict(X_test)

# ------------------------------
# 代码解释：
# - predict()：模型预测方法，接收测试数据，返回预测结果
# - 预测逻辑三步：
#   1. 计算测试样本[0,4,7]与所有6个训练样本的距离（默认欧氏距离）
#   2. 找出距离最近的3个邻居
#   3. 取这3个邻居的y_train值求算术平均值，作为最终预测结果
# - y_predict：存储预测结果的数组
# ------------------------------


# 6. 打印预测结果
print(f'预测值：{y_predict[0]:.1f}')  # 输出预测值，保留1位小数

# ------------------------------
# 代码解释：
# - f-string格式化输出，使结果更易读
# - y_predict是numpy数组，取索引0获取预测值
# ------------------------------


# ================= 扩展：预测原理详细分析 =================
print("\n" + "="*50)
print("预测原理详细分析：")

# 计算测试样本与每个训练样本的欧氏距离
test_sample = X_test[0]
distances = []
for i, sample in enumerate(x_train):# enumerate = 给列表 / 数组里的每一个元素，加上一个「序号（索引）」
    # 计算欧氏距离：sqrt((x1-x2)² + (y1-y2)² + (z1-z2)²)
    dist = np.sqrt(sum([(a-b)**2 for a, b in zip(test_sample, sample)])) # zip函数配对，把对应的数据对在一起
    distances.append((i+1, sample, y_train[i], dist))

# 按距离排序，找到最近的3个邻居
distances.sort(key=lambda x: x[3])
nearest_3 = distances[:3]

# 输出最近的3个邻居信息
print(f"测试样本：{test_sample}")
print("最近的3个邻居（样本编号、特征、目标值、距离）：")
for idx, feat, target, dist in nearest_3:
    print(f"样本{idx}：特征{feat} → 目标值{target} → 距离{dist:.3f}")

# 计算预测值（验证模型计算）
neighbor_targets = [target for _, _, target, _ in nearest_3]
manual_pred = sum(neighbor_targets) / len(neighbor_targets)# 从最近的 3 个邻居里，只把它们的结果抽出来，准备投票！
print(f"3个邻居目标值：{neighbor_targets}")
print(f"手动计算预测值：{manual_pred:.1f}")
print(f"模型预测值：{y_predict[0]:.1f}")  # 与模型结果对比，验证一致性

# ================= 核心知识点总结 =================
print("\n" + "="*50)
print("KNN回归核心知识点：")
print("1. 算法类型：惰性学习（训练仅存储数据，预测时才计算）")
print("2. K值作用：决定参考邻居数量，K=3是常用入门值")
print("3. 距离计算：默认欧氏距离，可通过metric参数修改")
print("4. 预测规则：邻居目标值的平均值（分类是投票，回归是平均）")
print("5. 数据格式：sklearn要求输入必须是二维数组（样本数×特征数）")
print("="*50)