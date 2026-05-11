"""
C4.5决策树 核心知识点（ID3升级版）
    核心定位：C4.5是对ID3算法的全面优化，继承多叉树结构，核心改用【信息增益率】选择最优特征
    解决的问题：修正ID3的所有缺陷，同时保留决策树的可解释性

========================================================================
一、C4.5 对 ID3 的核心改进（完美解决 ID3 所有缺陷）
    1. 解决特征偏向问题
       注释：改用信息增益率，通过分裂信息做惩罚机制，避免模型偏爱学号、ID等取值极多的无效特征
    2. 支持连续特征
       注释：原生可处理年龄、分数、身高、温度等连续型数值特征
       处理逻辑：数据排序 → 计算最优分割阈值 → 将连续值离散化（二分类）
    3. 支持缺失值
       注释：算法自带缺失值处理方案，无需手动提前填充，鲁棒性更强
    4. 支持剪枝
       注释：加入【后剪枝】策略，主动简化树结构，有效缓解过拟合问题
    5. 保留结构：依旧是多叉树结构，与ID3树形一致

========================================================================
二、C4.5 决策树构建完整步骤（与 ID3 流程高度一致，仅划分指标不同）
    1. 初始化：将全部训练样本作为树的根节点
    2. 终止判断：若节点内样本全为同一类别 或 无剩余特征可划分，停止分裂，生成叶节点
    3. 特征评估：遍历所有剩余特征，计算每个特征的【信息增益率】
    4. 选择特征：挑选【信息增益率最大】的特征作为当前节点的划分特征
    5. 数据集划分：按照划分特征的不同取值，将样本拆分为多个子数据集
    6. 递归建树：对所有子节点重复上述步骤，递归生成完整决策树

========================================================================
三、C4.5 自身缺点（面试高频考点）
    1. 计算效率低：涉及大量 log 对数运算，模型训练速度慢
    2. 任务单一：仅能实现分类任务，无法处理回归预测任务
    3. 结构复杂：采用多叉树结构，分支数量多，树结构冗余
    4. 场景受限：大数据集/高维数据场景下，运算效率极低

========================================================================
四、核心公式（文字版+原理）
    1. 信息增益（继承ID3）：原始熵 - 条件熵
    2. 分裂信息IV（惩罚项）：特征取值越多，数值越大
    3. 信息增益率（C4.5核心）= 信息增益 / 分裂信息
========================================================================
"""

# 导入数学库，用于计算 log2（对数是熵/增益率的核心计算）
import math

# ===================== 函数1：构造数据集 =====================
def create_data():
    """
    数据集：预测是否打球
    特征：
    天气(离散)：晴=0, 阴=1, 雨=2
    温度(连续)：数值型
    湿度(连续)：数值型
    刮风(离散)：否=0, 是=1
    标签：不打球=0, 打球=1
    C4.5优势：可同时处理离散+连续特征
    """
    # 14行样本，每行 = [天气,温度,湿度,刮风, 是否打球]
    data = [
        [0, 85, 85, 0, 0], [0, 80, 90, 1, 0], [1, 83, 78, 0, 1],
        [2, 70, 96, 0, 1], [2, 68, 80, 0, 1], [2, 65, 70, 1, 0],
        [1, 64, 65, 1, 1], [0, 72, 95, 0, 0], [0, 69, 70, 0, 1],
        [2, 75, 80, 0, 1], [0, 75, 70, 1, 1], [1, 72, 90, 1, 1],
        [1, 81, 75, 0, 1], [2, 71, 80, 1, 0]
    ]
    # 特征列表：标记 特征名称 + 是否连续（True=连续，False=离散）
    features = [("天气", False), ("温度", True), ("湿度", True), ("刮风", False)]
    # 返回：训练数据 + 特征信息
    return data, features

# ===================== 函数2：计算信息熵 H(D) =====================
def calc_entropy(data):
    """计算数据集的信息熵：熵越大，数据越混乱"""
    n = len(data)  # 总样本数量
    label_count = {}  # 字典：统计 标签0/标签1 各有多少个

    # 遍历所有样本，统计标签数量
    for sample in data:
        label = sample[-1]  # 取每行最后一个值：标签（是否打球）
        label_count[label] = label_count.get(label, 0) + 1

    entropy = 0.0  # 初始化熵
    # 套用公式：H(D) = -Σ(p*log2(p))
    for count in label_count.values():
        p = count / n  # 计算当前标签的概率
        entropy -= p * math.log2(p)  # 累加计算熵
    return entropy  # 返回熵值

# ===================== 函数3：计算分裂信息 IV =====================
def calc_iv(values, n_samples):
    """
    计算分裂信息（固有值）
    作用：特征取值越多，IV越大，用于惩罚ID3的偏向问题
    公式：IV = -Σ( (样本数/总数)*log2(样本数/总数) )
    """
    iv = 0.0
    # 遍历每个子集，计算权重
    for val in values:
        p = len(val) / n_samples  # 子集占总样本的比例
        iv -= p * math.log2(p)  # 累加计算IV
    return iv

# ===================== 函数4：划分数据集 =====================
def split_data(data, idx, value, is_continuous):
    """
    根据特征划分数据集
    :param idx: 要划分的特征列索引
    :param value: 划分阈值/特征值
    :param is_continuous: 是否为连续特征
    离散特征：按值相等划分
    连续特征：按阈值二分类（<=value  和 >value）
    """
    left_data, right_data = [], []
    # 遍历所有样本
    for sample in data:
        if not is_continuous:
            # 离散特征：样本特征值 = 目标值 → 加入左子集
            if sample[idx] == value:
                left_data.append(sample[:idx] + sample[idx+1:])
        else:
            # 连续特征：<=阈值→左子集，>阈值→右子集
            if sample[idx] <= value:
                left_data.append(sample)
            else:
                right_data.append(sample)
    # 离散返回1个子集，连续返回2个子集
    return left_data if not is_continuous else (left_data, right_data)

# ===================== 函数5：计算信息增益率（C4.5核心） =====================
def calc_gain_ratio(data, idx, is_continuous):
    """
    C4.5核心：计算信息增益率
    公式：信息增益率 = 信息增益 / 分裂信息IV
    """
    n = len(data)  # 总样本数
    base_entropy = calc_entropy(data)  # 原始数据集熵
    subsets = []  # 存储划分后的子集

    # -------- 处理连续特征 --------
    if is_continuous:
        values = sorted([sample[idx] for sample in data])  # 特征值排序
        best_gain = 0
        best_threshold = 0

        # 遍历所有可能的分割阈值
        for i in range(len(values)-1):
            threshold = (values[i] + values[i+1]) / 2  # 中间值作为阈值
            left, right = split_data(data, idx, threshold, True)
            if not left or not right:
                continue

            # 计算条件熵
            new_ent = (len(left)/n)*calc_entropy(left) + (len(right)/n)*calc_entropy(right)
            gain = base_entropy - new_ent  # 信息增益

            # 记录最优阈值
            if gain > best_gain:
                best_gain = gain
                best_threshold = threshold
                subsets = [left, right]

        info_gain = best_gain
        split_value = best_threshold
    # -------- 处理离散特征 --------
    else:
        unique_vals = set([sample[idx] for sample in data])  # 特征所有取值
        for val in unique_vals:
            sub = split_data(data, idx, val, False)
            if sub:
                subsets.append(sub)
        # 计算条件熵
        new_ent = sum([len(sub)/n * calc_entropy(sub) for sub in subsets])
        info_gain = base_entropy - new_ent
        split_value = unique_vals

    # 计算分裂信息，防止除以0
    iv = calc_iv(subsets, n) if subsets else 1.0
    if iv == 0: iv = 1.0

    gain_ratio = info_gain / iv  # 最终：信息增益率
    return gain_ratio, split_value

# ===================== 函数6：选择最优特征 =====================
def choose_best_feature(data, features):
    """C4.5核心：遍历所有特征，选择信息增益率最大的特征"""
    best_ratio = -1    # 最优增益率
    best_idx = -1      # 最优特征索引
    best_split = None  # 最优划分值
    n_features = len(features)  # 特征总数

    # 遍历每一个特征
    for i in range(n_features):
        feat_name, is_continuous = features[i]
        if not data or len(data[0]) <= 1:
            continue

        # 计算当前特征的增益率
        gain_ratio, split_val = calc_gain_ratio(data, i, is_continuous)
        # 更新最优特征
        if gain_ratio > best_ratio:
            best_ratio = gain_ratio
            best_idx = i
            best_split = split_val

    return best_idx, best_split  # 返回最优特征+划分值

# ===================== 函数7：递归构建 C4.5 决策树 =====================
def create_c45_tree(data, features):
    """
    递归创建C4.5树
    终止条件：
    1. 所有样本属于同一类 → 返回标签
    2. 无特征可用 → 返回数量最多的标签
    """
    labels = [sample[-1] for sample in data]  # 提取所有标签
    # 终止条件1：样本全是同一类别
    if labels.count(labels[0]) == len(labels):
        return labels[0]
    # 终止条件2：没有特征可以划分
    if len(features) == 0:
        return max(labels, key=labels.count)

    # 选择最优特征
    best_idx, best_split = choose_best_feature(data, features)
    feat_name, is_continuous = features[best_idx]

    tree = {feat_name: {}}  # 初始化树（字典结构）
    new_features = features[:best_idx] + features[best_idx+1:]  # 删除已用特征

    # 连续特征：二分裂
    if is_continuous:
        left, right = split_data(data, best_idx, best_split, True)
        tree[feat_name]["<="+str(best_split)] = create_c45_tree(left, new_features)
        tree[feat_name][">"+str(best_split)] = create_c45_tree(right, new_features)
    # 离散特征：多分裂
    else:
        for val in best_split:
            sub_data = split_data(data, best_idx, val, False)
            tree[feat_name][val] = create_c45_tree(sub_data, new_features)

    return tree  # 返回完整决策树

# ===================== 函数8：预测函数（修正bug版） =====================
def predict(tree, features, test_sample):
    """C4.5决策树预测：递归遍历树结构"""
    feat = list(tree.keys())[0]  # 获取当前节点的特征
    feat_idx = [f[0] for f in features].index(feat)  # 特征索引
    is_continuous = features[feat_idx][1]  # 是否连续特征
    sub_tree = tree[feat]  # 子树

    if is_continuous:
        val = test_sample[feat_idx]
        # 提取阈值（修复原代码bug）
        threshold = float(list(sub_tree.keys())[0].replace("<=", ""))
        # 根据阈值选择分支
        node = sub_tree["<="+str(threshold)] if val <= threshold else sub_tree[">"+str(threshold)]
    else:
        val = test_sample[feat_idx]
        node = sub_tree[val]  # 离散特征直接匹配值

    # 递归：是字典继续遍历，是数字返回结果
    return predict(node, features, test_sample) if isinstance(node, dict) else node

# ===================== 主函数：测试代码 =====================
if __name__ == '__main__':
    # 1. 加载数据集和特征
    data, features = create_data()
    # 2. 构建C4.5决策树
    c45_tree = create_c45_tree(data, features)
    print("="*60)
    print("C4.5 决策树结构：")
    print(c45_tree)
    print("="*60)

    # 3. 测试样本：晴，温度75，湿度70，不刮风
    test_sample = [0, 75, 70, 0]
    result = predict(c45_tree, features, test_sample)
    print(f"测试样本：{test_sample}")
    print(f"预测结果：{'打球' if result == 1 else '不打球'}")