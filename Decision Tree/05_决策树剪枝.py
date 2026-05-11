"""
为什么需要剪枝？
剪枝的目标：找到 “不简单也不过度复杂” 的树，平衡拟合效果和泛化能力
预剪枝（最常用，简单高效）:核心思路：在树的生长过程中就 “叫停”，不让它长太复杂
通过设置决策树的超参数来限制树的深度 / 复杂度，常用参数：
    1. max_depth	限制树的最大深度	max_depth=2（比 3 浅，比 1 深）
    2. min_samples_split	节点至少有多少样本才允许分裂	min_samples_split=3（样本 < 3 就不分裂）
    3. min_samples_leaf	叶子节点至少要有多少样本	min_samples_leaf=2（叶子样本 < 2 就合并）
    4. max_leaf_nodes	限制叶子节点的最大数量	max_leaf_nodes=5
 后剪枝（sklearn 支持有限，了解即可）:核心思路：先让树长到最复杂，再从下往上 “砍” 掉对模型提升没用的分支。
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ======================== 解决中文显示问题 ========================
# 适配不同系统的中文字体（Windows/macOS/Linux）
plt.rcParams['font.sans-serif'] = [
    'SimHei',         # Windows 优先使用黑体
    'PingFang SC',    # macOS 优先使用苹方
    'WenQuanYi Zen Hei'  # Linux 优先使用文泉驿
]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

def dm01_决策树剪枝对比():
    # 1. 准备数据
    x = np.array(list(range(1, 11))).reshape(-1, 1)  # 自变量（1-10）
    y = np.array([5.56, 5.70, 5.91, 6.40, 6.80, 7.05, 8.90, 8.70, 9.00, 9.05])  # 因变量

    # 2. 定义不同剪枝策略的模型
    models = {
        "无剪枝(max_depth=3)": DecisionTreeRegressor(max_depth=3, ccp_alpha=0, random_state=42),
        "预剪枝(max_depth=2)": DecisionTreeRegressor(max_depth=2, random_state=42),  # 限制深度（预剪枝）
        "预剪枝(min_samples_split=4)": DecisionTreeRegressor(min_samples_split=4, random_state=42),  # 限制分裂样本数
        "后剪枝(ccp_alpha=0.1)": DecisionTreeRegressor(max_depth=3, ccp_alpha=0.1, random_state=42),  # 后剪枝
        "线性回归": LinearRegression()
    }

    # 3. 训练模型并预测
    x_test = np.arange(0.0, 10.0, 0.01).reshape(-1, 1)  # 生成密集测试点，让曲线更平滑
    preds = {}
    for name, model in models.items():
        model.fit(x, y)
        preds[name] = model.predict(x_test)

    # 4. 可视化剪枝效果对比
    plt.figure(figsize=(12, 7), dpi=100)
    # 绘制原始数据散点（黑色突出显示）
    plt.scatter(x, y, color='black', label='原始数据', zorder=5, s=60)
    # 绘制不同模型的预测曲线
    colors = ['orange', 'darkblue', 'forestgreen', 'crimson', 'purple']
    line_styles = ['-', '--', '-.', ':', '-']  # 不同线型区分模型
    for i, (name, y_pre) in enumerate(preds.items()):
        plt.plot(
            x_test, y_pre,
            label=name,
            color=colors[i],
            linestyle=line_styles[i],
            linewidth=2
        )

    # 图表样式配置（优化可读性）
    plt.xlabel('自变量 (data)', fontsize=12)
    plt.ylabel('因变量 (target)', fontsize=12)
    plt.title('决策树剪枝效果对比', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='best')
    plt.grid(alpha=0.3)  # 网格线（低透明度，不干扰视觉）
    plt.tight_layout()   # 自动调整布局，避免元素重叠

    # 5. 可视化后剪枝的决策树结构
    plt.figure(figsize=(10, 6), dpi=100)
    pruned_tree = models["后剪枝(ccp_alpha=0.1)"]
    plot_tree(
        pruned_tree,
        feature_names=['自变量 x'],  # 特征名改为中文，更易理解
        filled=True,                # 节点填充颜色
        rounded=True,               # 圆角矩形
        fontsize=9,
        precision=2                 # 数值保留2位小数
    )
    plt.title('后剪枝后的决策树结构 (ccp_alpha=0.1)', fontsize=12, fontweight='bold')
    plt.tight_layout()

    # 显示所有图表
    plt.show()

if __name__ == '__main__':
    dm01_决策树剪枝对比()