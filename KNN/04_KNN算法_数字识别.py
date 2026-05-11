# ====================== 1. 导入全部库 ======================
# 导入numpy库，简写为np，专门用来处理数字数组、图片数据，是机器学习的基础工具
import numpy as np
# 从scipy库中导入loadmat函数，专门用来读取MATLAB保存的.mat数据文件
from scipy.io import loadmat
# 从sklearn库中导入KNN分类器，这是实现手写数字识别的核心机器学习算法
from sklearn.neighbors import KNeighborsClassifier
# 导入准确率计算函数，用来评估模型识别数字的正确率
from sklearn.metrics import accuracy_score
# 导入画图库，简写为plt，用来展示手写数字图片和识别结果
import matplotlib.pyplot as plt
"""
常见的数据处理:
    CSV 文件 → 专用工具：pandas（读写、清洗、分析表格数据，行业唯一首选）
    .mat 文件（MATLAB 数据文件）→ 专用工具：scipy.io（专门读取 / 保存 MATLAB 格式，官方标准方案
"""
# ====================== 【永久解决matplotlib中文乱码+字体警告】 ======================
# 设置画图字体为Windows系统黑体，让图片上的中文标题正常显示，不会变成方框乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
# 修复画图时负号显示异常的问题
plt.rcParams['axes.unicode_minus'] = False

# ====================== 2. 你的项目固定文件路径（完全适配你文件夹） ======================
# 定义数据所在的根文件夹路径，r代表原生字符串，防止Windows路径反斜杠报错
base_path = r"E:\python-project\machine-learning\KNN\data"
# 拼接出训练图片、训练标签、测试图片、测试标签四个.mat文件的完整路径
train_img_path = f"{base_path}\\train_images.mat"
train_label_path = f"{base_path}\\train_labels.mat"
test_img_path = f"{base_path}\\test_images.mat"
test_label_path = f"{base_path}\\test_labels.mat"

# ====================== 3. 万能mat读取函数（自动找数据键，根治所有KeyError） ======================
# 定义一个自定义函数load_mat_data，作用是自动读取.mat文件并提取有效数据
def load_mat_data(file_path):
    # 调用loadmat函数读取.mat文件，返回一个字典格式的数据
    mat_dict = loadmat(file_path)
    # 自动过滤掉.mat文件自带的无用系统信息，只提取真正的图片/标签数据
    real_key = [k for k in mat_dict.keys() if not k.startswith('__')][0]
    # 返回提取到的有效数据，供后续使用
    return mat_dict[real_key]

# ====================== 4. 加载全部原始数据 ======================
# 调用自定义函数，加载训练集图片、测试集图片、训练集标签、测试集标签数据
train_images = load_mat_data(train_img_path)
test_images = load_mat_data(test_img_path)
train_labels = load_mat_data(train_label_path)
test_labels = load_mat_data(test_label_path)

# ========== 打印原始数据维度，看清原始结构 ==========
# 打印分隔线，让控制台输出更整洁
print("="*70)
# 打印文字，标识接下来输出的是原始数据的形状
print("【原始mat数据维度】")
# 打印训练/测试图片和标签的数组形状，能看到图片是三维数据(28,28,60000)，标签是二维数据
print(f"训练集图片原始形状：{train_images.shape}")
print(f"训练集标签原始形状：{train_labels.shape}")
print(f"测试集图片原始形状：{test_images.shape}")
print(f"测试集标签原始形状：{test_labels.shape}")
print("="*70)

# ====================== 5. 【核心！三维数组 → 二维数组 正确转换】 ======================
# 维度轴调换：把MATLAB存储的(高度,宽度,样本数)格式，转成Python模型需要的(样本数,高度,宽度)格式
train_images = np.transpose(train_images, (2, 0, 1))
test_images = np.transpose(test_images, (2, 0, 1))

# 把三维图片数据展平成二维数据：每张28×28的图片，拉成一行784个像素特征，适配KNN模型输入要求
train_images = train_images.reshape(train_images.shape[0], -1)
test_images = test_images.reshape(test_images.shape[0], -1)

# 把二维的标签数据展平成一维数组，匹配模型的输入格式要求
train_labels = train_labels.flatten()
test_labels = test_labels.flatten()

# ========== 打印转换后模型可用的标准维度 ==========
# 打印转换后的数据形状，能看到图片变成二维(60000,784)，标签变成一维，符合机器学习标准格式
print("【转换后 机器学习标准格式维度】")
print(f"训练集特征X：{train_images.shape}")
print(f"训练集标签y：{train_labels.shape}")
print(f"测试集特征X：{test_images.shape}")
print(f"测试集标签y：{test_labels.shape}")
print("="*70)

# ====================== 6. 数据预处理：像素归一化（KNN必备，提升精度） ======================
# 图片像素值范围是0~255，除以255后缩放到0~1之间，让KNN模型识别更准确、速度更快
train_images = train_images / 255.0
test_images = test_images / 255.0

# ====================== 7. KNN模型构建、训练（现在完全不会报三维错误！） ======================
# 创建KNN分类模型，n_neighbors=5代表参考最近的5个邻居进行判断，是手写数字识别最优参数
knn_model = KNeighborsClassifier(n_neighbors=5)
# 打印提示文字，告知模型开始训练
print("🚀 开始训练KNN模型...")
# 模型训练：用训练集的图片和标签，让模型学习手写数字的特征
knn_model.fit(train_images, train_labels)

# ====================== 8. 测试集预测 + 准确率计算 ======================
# 打印提示文字，告知模型开始对测试集进行预测
print("🔍 测试集预测中...")
# 模型预测：让训练好的模型识别测试集的数字，返回预测结果
y_predict = knn_model.predict(test_images)
# 计算准确率：对比真实标签和预测结果，得出模型识别正确率
acc = accuracy_score(test_labels, y_predict)
# 打印分隔线和最终的识别准确率
print("="*70)
print(f"🎯 KNN手写数字识别最终准确率：{acc:.4f}")
print("="*70)

# ====================== 9. 可视化：图片+真实标签&预测标签对比 ======================
# 创建一个画图窗口，设置窗口大小为12×6
plt.figure(figsize=(12, 6))
# 循环20次，展示测试集的前20张图片
for i in range(20):
    # 把画布分成5行4列，共20个格子，依次在每个格子里画图
    plt.subplot(5, 4 , i+1)
    # 把展平的784个像素特征，还原成28×28的原始手写数字图片
    single_img = test_images[i].reshape(28, 28)
    # 用灰度图展示手写数字图片
    plt.imshow(single_img, cmap='gray')
    # 给每张图片添加标题，显示真实数字和模型预测的数字
    plt.title(f"真实数字：{test_labels[i]}\n预测数字：{y_predict[i]}")
    # 隐藏图片的坐标轴，让展示更美观
    plt.axis('off')

# 给整个画图窗口添加大标题
plt.suptitle("KNN手写数字识别 预测结果展示", fontsize=15)
# 自动调整子图间距，防止文字重叠
plt.tight_layout()
# 弹出画图窗口，展示所有识别结果
plt.show()