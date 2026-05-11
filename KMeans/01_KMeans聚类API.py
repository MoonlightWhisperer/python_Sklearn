# ==============================================
# K-Means 聚类完整代码 + 逐行超详细注释解释
# ==============================================
"""
一、KMeans 完整工作流程
1. 人为设定聚类数量 K。
2. 初始化 K 个聚类质心，默认使用 KMeans++ 算法，让初始质心尽量分散，避免局部最优。
3. 样本分配：计算每个样本到 K 个质心的欧式距离，把每个样本划分到距离最近的簇。
4. 质心更新：按每个簇内所有样本的特征均值，重新计算出新的簇质心。
5. 迭代收敛：重复「样本分配—质心更新」，直到质心位置几乎不再变化，或达到最大迭代次数，算法停止。
6. 输出结果：每个样本的聚类标签、每个簇的最终质心。

二、K值的确定（最优聚类数选择）
1. 肘部法则（最常用）
   - 计算不同 K 值对应的 SSE（簇内误差平方和）。
   - 绘制 K-SSE 曲线，曲线由快速下降转为缓慢下降的拐点（肘部），即为最优 K。
2. 轮廓系数法
   - 计算每个 K 对应的平均轮廓系数，系数最大且最接近 1 的 K 为最优。
3. CH 指数法
   - 计算不同 K 对应的 CH 指数，指数最大时对应的 K 为最优。
4. 业务经验法
   - 直接根据业务需求设定 K（如用户分3档、商品分5类），最贴合实际使用。

三、KMeans 模型评估与核心特性
1. 评估指标：
   内部指标（无标签）：
   - SSE（越小越好）：簇内误差平方和，簇越紧密效果越好
   - 轮廓系数（接近1越好）：簇内紧密、簇间分离，效果越好
   - CH指数（越大越好）：簇间差异/簇内差异比值，越大聚类越清晰

   外部指标（有真实标签）：
   - 兰德指数、调整兰德指数（接近1越好）：与真实标签一致性越高越好

2. 优点：原理简单、训练快、可扩展、可解释性强，适合球形分布数据。
3. 缺点：需手动指定K、对初始质心和异常值敏感、不适合非凸分布数据、对特征尺度敏感。
4. 优化变体：Mini-Batch KMeans（提速）、KMedoids（抗异常值）、二分KMeans（避免局部最优）。

四、实战建议与核心总结
1. 实战建议：
   数据预处理：必做归一化/标准化、异常值处理、高维数据降维；
   参数调优：用KMeans++、足够大的迭代次数，根据数据选距离度量；
   结果验证：结合业务解读，可视化验证。

2. 核心总结：
   KMeans核心是“迭代更新质心+样本分配”，依赖K值选择和数据预处理，
   适合球形、大规模低/中维数据，需规避其对异常值、非凸分布的敏感性。
"""

# -------------------------- 1. 导入工具包 --------------------------
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score  # CH指数
from sklearn.metrics import silhouette_score          # 轮廓系数
from sklearn.metrics import adjusted_rand_score       # 调整兰德指数

# -------------------------- 2. 解决中文乱码 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- 3. 创建数据集 --------------------------
x, y = make_blobs(n_samples=1000, n_features=2, centers=[[-1, -1], [0, 0], [1, 1], [2, 2]],
                  cluster_std=[0.4, 0.2, 0.2, 0.2], random_state=22)

# -------------------------- 4. 绘制原始数据 --------------------------
plt.figure()
plt.scatter(x[:, 0], x[:, 1], marker='o')
plt.title("原始数据分布")
plt.show()

# -------------------------- 5. KMeans 聚类 --------------------------
# 创建模型并训练预测
kmeans_model = KMeans(n_clusters=4, random_state=22)
y_pred = kmeans_model.fit_predict(x)

# -------------------------- 6. 绘制聚类结果 --------------------------
plt.figure()
plt.scatter(x[:, 0], x[:, 1], c=y_pred)
plt.title("KMeans 聚类结果 (n_clusters=4)")
plt.show()

# -------------------------- 7. 四项评估指标全部输出 --------------------------
print("===== KMeans 聚类评估指标 =====")

# 1. SSE（簇内误差平方和，越小越好）
print("SSE 簇内误差平方和：", kmeans_model.inertia_)

# 2. 轮廓系数（越接近1越好）
print("轮廓系数：", silhouette_score(x, y_pred))

# 3. CH 指数（越大越好）
print("CH 指数：", calinski_harabasz_score(x, y_pred))

# 4. 调整兰德指数（有真实标签y时用，越接近1越好）
print("调整兰德指数 ARI：", adjusted_rand_score(y, y_pred))