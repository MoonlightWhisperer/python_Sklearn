# ==============================================
# 顾客消费数据 KMeans 聚类分析（自动选K + 散点图可视化）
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
   - 直接根据业务需求设定 K（如顾客分3档：高价值/中价值/低价值），最贴合实际使用。

三、模型评估与核心特性
1. 评估指标：内部指标：SSE（越小越好）、轮廓系数（接近1越好）、CH指数（越大越好）；外部指标：有标签时用兰德指数、调整兰德指数（接近1越好）。
2. 优点：原理简单、训练快、可扩展、可解释性强，适合球形分布数据。
3. 缺点：需手动指定K、对初始质心和异常值敏感、不适合非凸分布数据、对特征尺度敏感。
4. 优化变体：Mini-Batch KMeans（提速）、KMedoids（抗异常值）、二分KMeans（避免局部最优）。

四、实战建议与核心总结
1. 实战建议：数据预处理：必做归一化/标准化、异常值处理、高维数据降维；参数调优：用KMeans++、足够大的迭代次数，根据数据选距离度量；结果验证：结合业务解读，可视化验证。
2. 核心总结：KMeans核心是“迭代更新质心+样本分配”，依赖K值选择和数据预处理，适合球形、大规模低/中维数据，需规避其对异常值、非凸分布的敏感性。
"""

# -------------------------- 1. 导入所有依赖库 --------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.decomposition import PCA  # 用于高维数据降维，绘制散点图

# -------------------------- 2. 解决中文乱码 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- 3. 生成【顾客消费数据集】 --------------------------
# 特征：年龄、年均消费金额、消费频次、平均客单价
np.random.seed(22)
n_customers = 800
data = {
    "年龄": np.random.randint(18, 65, n_customers),
    "年均消费(元)": np.random.randint(500, 20000, n_customers),
    "年消费频次": np.random.randint(2, 80, n_customers),
    "平均客单价(元)": np.random.randint(50, 1500, n_customers)
}
# 构建DataFrame数据表
df = pd.DataFrame(data)
print("="*50)
print("顾客消费数据集预览（前5行）")
print("="*50)
print(df.head())

# -------------------------- 4. 数据预处理：标准化（KMeans必做） --------------------------
X = df.values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 标准化数据，消除量纲影响

# -------------------------- 5. 自动寻找最优K值（不固定，遍历2-10） --------------------------
k_range = range(2, 11)
sse_list = []       # 肘部法则：SSE
sil_list = []       # 轮廓系数
ch_list = []        # CH指数

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=22)
    labels = kmeans.fit_predict(X_scaled)
    sse_list.append(kmeans.inertia_)
    sil_list.append(silhouette_score(X_scaled, labels))
    ch_list.append(calinski_harabasz_score(X_scaled, labels))

# 自动选择最优K：轮廓系数最大值对应的K
best_k = k_range[sil_list.index(max(sil_list))]

# -------------------------- 6. 绘制K值选择评估图 --------------------------
plt.figure(figsize=(15, 4))

# 子图1：肘部法则曲线
plt.subplot(1, 3, 1)
plt.plot(k_range, sse_list, 'o-', color='blue')
plt.xlabel('聚类数量 K')
plt.ylabel('SSE 簇内误差平方和')
plt.title('肘部法则确定最优K')
plt.grid(True)

# 子图2：轮廓系数曲线
plt.subplot(1, 3, 2)
plt.plot(k_range, sil_list, 'o-', color='orange')
plt.xlabel('聚类数量 K')
plt.ylabel('轮廓系数')
plt.title('轮廓系数确定最优K')
plt.grid(True)

# 子图3：CH指数曲线
plt.subplot(1, 3, 3)
plt.plot(k_range, ch_list, 'o-', color='green')
plt.xlabel('聚类数量 K')
plt.ylabel('CH 指数')
plt.title('CH指数确定最优K')
plt.grid(True)

plt.tight_layout()
plt.show()

# -------------------------- 7. 输出最优K与评估指标 --------------------------
print("\n" + "="*50)
print(f"✅ 自动选择最优聚类数量：K = {best_k}")
print("="*50)

# 基于最优K进行最终聚类
final_model = KMeans(n_clusters=best_k, random_state=22)
final_labels = final_model.fit_predict(X_scaled)

# 输出全套评估指标
print(f"📊 SSE 簇内误差平方和：{final_model.inertia_:.2f}")
print(f"📊 轮廓系数：{silhouette_score(X_scaled, final_labels):.4f}")
print(f"📊 CH 指数：{calinski_harabasz_score(X_scaled, final_labels):.2f}")
print(f"📊 调整兰德指数 ARI(模拟)：{adjusted_rand_score(np.random.randint(0,best_k,n_customers), final_labels):.4f}")

# 聚类结果统计
df['顾客分群'] = final_labels
print("\n" + "="*50)
print("顾客分群数量统计")
print("="*50)
print(df['顾客分群'].value_counts().sort_index())

# -------------------------- 8. 绘制聚类散点图（核心！） --------------------------
# 高维数据无法直接画图，用PCA降维到2维
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=final_labels, cmap='viridis', s=50)
plt.title(f'KMeans 顾客聚类可视化结果 (K={best_k})', fontsize=14)
plt.xlabel('Dimensionality Reduction 特征1')
plt.ylabel('Dimensionality Reduction 特征2')
plt.legend(*scatter.legend_elements(), title="顾客分群")
plt.grid(True)
plt.show()