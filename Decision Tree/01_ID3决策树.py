"""
ID3决策树理论对应：
    信息熵 = 负的，所有类别分别计算：「该类别概率 × 以 2 为底该类别概率的对数」，再把全部结果相加
    条件熵 = 按特征划分出每一个分支，分别计算：「该分支样本占总体的概率 × 该分支数据集的信息熵」，再把所有分支结果相加
    信息增益 = 原始熵 - 条件熵（天生偏向取值特别多的特征）
    构建步骤：
    1. 以全部样本为根节点；
    2. 若样本纯 / 无特征可分，停止，生成叶节点；
    3. 计算所有特征的信息增益；
    4. 选信息增益最大的特征分裂；
    5. 按特征取值划分子集，递归生成子树。
    缺点：
    1. 仅支持离散特征，不支持连续值；
    2. 信息增益偏爱取值多的特征；
    3. 无剪枝，容易过拟合；
    4. 不能处理缺失值。
"""
import math


# ===================== 1. 创建数据集（经典打球预测数据集） =====================
def create_data():
    """
    功能：构造训练数据集
    数据格式：每行一个样本，前4列是特征，最后1列是标签（是否打球）
    特征定义：
    天气：晴=0, 阴=1, 雨=2
    温度：热=0, 中=1, 冷=2
    湿度：高=0, 正常=1
    刮风：否=0, 是=1
    标签定义：不打球=0，打球=1
    """
    data = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
        [2, 1, 0, 0, 1],
        [2, 2, 1, 0, 1],
        [2, 2, 1, 1, 0],
        [1, 2, 1, 1, 1],
        [0, 1, 0, 0, 0],
        [0, 2, 1, 0, 1],
        [2, 1, 1, 0, 1],
        [0, 1, 1, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 0, 1, 0, 1],
        [2, 1, 0, 1, 0]
    ]
    # 特征名称，用于构建决策树和预测
    features = ['天气', '温度', '湿度', '刮风']
    return data, features


# ===================== 2. 计算信息熵 H(D) 核心函数 =====================
def calc_entropy(data):
    """
    功能：计算数据集的信息熵（衡量数据混乱程度，熵越大越混乱）
    公式：H(D) = -Σ( p_k * log2(p_k) )
    :param data: 输入的数据集
    :return: 信息熵值
    """
    # 总样本数量
    n = len(data)
    # 字典：统计每个标签（类别）出现的次数
    label_count = {}

    # 遍历所有样本，统计标签频次
    for sample in data:
        # 每个样本最后一列是标签
        label = sample[-1]
        # 标签计数+1，不存在则默认为0
        label_count[label] = label_count.get(label, 0) + 1

    # 初始化信息熵
    entropy = 0.0
    # 遍历所有标签的数量，计算熵
    for count in label_count.values():
        # 计算当前类别的概率 p = 该类样本数 / 总样本数
        p = count / n
        # 套用熵公式：累加 负的(概率*log2(概率))
        entropy -= p * math.log2(p)
    return entropy


# ===================== 3. 按指定特征划分数据集 =====================
def split_data(data, feature_idx, value):
    """
    功能：根据指定特征的指定取值，划分出子数据集
    作用：用于计算条件熵、递归构建子树
    :param data: 原始数据集
    :param feature_idx: 要划分的特征索引（第几列）
    :param value: 该特征要筛选的取值
    :return: 划分后的子数据集（已删除当前划分特征）
    """
    sub_data = []
    # 遍历所有样本
    for sample in data:
        # 只保留：当前特征值等于目标值的样本
        if sample[feature_idx] == value:
            # 剔除当前已使用的特征，避免重复划分
            new_sample = sample[:feature_idx] + sample[feature_idx + 1:]
            sub_data.append(new_sample)
    return sub_data


# ===================== 4. 选择最优划分特征（ID3核心：信息增益最大） =====================
def choose_best_feature(data):
    """
    功能：遍历所有特征，计算信息增益，返回信息增益最大的特征索引
    公式：信息增益 = 原始熵 - 条件熵
    :param data: 数据集
    :return: 最优特征的索引
    """
    # 特征数量 = 总列数 - 1（最后一列是标签）
    feature_num = len(data[0]) - 1
    # 计算划分前的原始信息熵 H(D)
    base_entropy = calc_entropy(data)
    # 初始化最大信息增益
    best_gain = 0.0
    # 初始化最优特征索引
    best_idx = -1

    # 遍历每一个特征，计算信息增益
    for i in range(feature_num):
        # 获取当前特征的所有唯一取值
        values = set([sample[i] for sample in data])
        # 初始化条件熵 H(D|A)
        new_entropy = 0.0

        # 遍历特征的所有取值，计算条件熵
        for v in values:
            # 按当前特征取值划分子数据集
            sub_data = split_data(data, i, v)
            # 子数据集权重 = 子样本数 / 总样本数
            p = len(sub_data) / len(data)
            # 条件熵 = 加权求和（权重 * 子集熵）
            new_entropy += p * calc_entropy(sub_data)

        # 计算当前特征的信息增益
        info_gain = base_entropy - new_entropy

        # 更新：记录信息增益最大的特征
        if info_gain > best_gain:
            best_gain = info_gain
            best_idx = i
    # 返回最优特征索引
    return best_idx


# ===================== 5. 递归构建 ID3 决策树 =====================
def create_id3_tree(data, features):
    """
    功能：递归创建ID3决策树，用字典存储树结构
    :param data: 数据集
    :param features: 特征名称列表
    :return: 决策树（字典格式）
    """
    # 提取所有样本的标签
    labels = [sample[-1] for sample in data]

    # 终止条件1：所有样本标签完全相同 → 生成叶节点，返回标签
    if labels.count(labels[0]) == len(labels):
        return labels[0]

    # 终止条件2：没有特征可分 → 生成叶节点，返回数量最多的标签
    if len(data[0]) == 1:
        return max(labels, key=labels.count)

    # 1. 选择信息增益最大的最优特征
    best_idx = choose_best_feature(data)
    best_feature = features[best_idx]

    # 2. 初始化树结构（根节点为最优特征）
    tree = {best_feature: {}}
    # 3. 删除已使用的特征，防止重复划分
    del features[best_idx]

    # 4. 遍历最优特征的所有取值，递归构建子树
    values = set([sample[best_idx] for sample in data])
    for v in values:
        # 复制特征列表，避免递归修改原列表
        sub_features = features.copy()
        # 递归构建子节点
        tree[best_feature][v] = create_id3_tree(split_data(data, best_idx, v), sub_features)

    # 返回构建完成的决策树
    return tree


# ===================== 6. 预测函数：用训练好的ID3树预测新样本 =====================
def predict(tree, features, test_sample):
    """
    功能：递归遍历决策树，对新样本进行分类预测
    :param tree: 训练好的ID3决策树
    :param features: 特征名称列表
    :param test_sample: 待预测的样本
    :return: 预测结果（0/1）
    """
    # 获取当前树的根节点特征
    feature = list(tree.keys())[0]
    # 获取该特征在特征列表中的索引
    feature_idx = features.index(feature)
    # 根据样本的特征值，获取对应的子树
    sub_tree = tree[feature][test_sample[feature_idx]]

    # 递归判断：
    # 如果子树还是字典 → 继续向下遍历
    if isinstance(sub_tree, dict):
        return predict(sub_tree, features, test_sample)
    # 如果是数值 → 到达叶节点，返回预测结果
    else:
        return sub_tree


# ===================== 主函数：测试ID3决策树 =====================
if __name__ == '__main__':
    # 1. 加载数据集和特征名称
    data, features = create_data()
    # 备份原始特征名（因为建树会删除特征，预测需要完整特征）
    features_copy = features.copy()

    # 2. 构建ID3决策树
    id3_tree = create_id3_tree(data, features)
    print("=" * 50)
    print("ID3 决策树结构（字典形式）：")
    print(id3_tree)
    print("=" * 50)

    # 3. 测试样本预测
    # 测试样本：天气=晴(0)，温度=中(1)，湿度=正常(1)，刮风=否(0)
    test = [0, 1, 1, 0]
    result = predict(id3_tree, features_copy, test)
    # 输出结果
    print(f"测试样本：{test}")
    print(f"预测结果：{'打球' if result == 1 else '不打球'}")