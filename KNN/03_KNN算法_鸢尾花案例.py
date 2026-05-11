# ======================== 完整代码 + 逐行详细解释 ========================
# 导入所有必要的类库：这是机器学习代码的第一步，引入后续需要的所有工具库
import seaborn as sns              # 高级可视化库，用于绘制美观的数据分析图表
import matplotlib.pyplot as plt    # 基础绘图库，配合seaborn完成图表展示、设置样式
import pandas as pd               # 数据处理核心库，将数据转为表格格式方便查看
from sklearn.datasets import load_iris  # 导入sklearn内置的鸢尾花经典数据集
from sklearn.metrics import accuracy_score  # 计算模型预测准确率的工具
from sklearn.model_selection import train_test_split, GridSearchCV  # 划分数据集+网格搜索调参
from sklearn.preprocessing import StandardScaler      # 数据标准化：消除特征单位影响
from sklearn.neighbors import KNeighborsClassifier     # K近邻分类算法模型
# =================================


# 定义函数：功能是【鸢尾花数据可视化】，查看数据分布
def knn_iris_show():
    # 加载sklearn内置的鸢尾花数据集，赋值给my_dataset
    my_dataset = load_iris()
    # 打印数据集的特征名称（花萼长、花萼宽、花瓣长、花瓣宽）
    print("特征名称为：", my_dataset.feature_names)

    # 将数据集的特征数据转为pandas表格格式(DataFrame)，columns指定列名
    iris_d = pd.DataFrame(my_dataset['data'], columns=my_dataset.feature_names)
    # 给表格添加一列Species（品种），值为数据集的分类标签（0/1/2代表三种花）
    iris_d['Species'] = my_dataset.target
    # 打印表格前5行数据，快速预览数据格式
    print('\niris_d 数据集概览：\n', iris_d.head())

    # 定义两个绘图用的特征列：花萼长度、花瓣宽度
    col1 = 'sepal length (cm)'
    col2 = 'petal width (cm)'

    # 绘制散点图：seaborn的线性回归散点图，核心参数详解
    # x=col1：横轴用花萼长度
    # y=col2：纵轴用花瓣宽度
    # data=iris_d：数据源是pandas表格
    # hue='Species'：按品种分类着色，区分三种鸢尾花
    # fit_reg=True：绘制拟合回归线
    # scatter_kws={'s': 100}：设置散点大小为100
    sns.lmplot(x=col1, y=col2, data=iris_d, hue='Species', fit_reg=True, scatter_kws={'s': 100})
    # 设置横轴标签
    plt.xlabel(col1)
    # 设置纵轴标签
    plt.ylabel(col2)
    # 设置图表标题
    plt.title('Iris Dataset - Scatter Plot')
    # 自动调整图表布局，防止文字重叠
    plt.tight_layout()
    # 显示绘制好的图表
    plt.show()


# 定义函数：功能是【KNN模型训练、调参、评估】
def knn_iris_classification():
    # 加载鸢尾花数据集
    iris_dataset = load_iris()
    # 划分训练集和测试集，核心参数详解
    # iris_dataset['data']：特征数据
    # iris_dataset['target']：标签数据
    # test_size=0.2：20%数据作为测试集，80%作为训练集
    # random_state=22：固定随机种子，保证每次运行结果一致
    x_train, x_test, y_train, y_test = train_test_split(iris_dataset['data'], iris_dataset['target'], test_size = 0.2, random_state = 22)

    # 初始化标准化工具：KNN基于距离计算，必须标准化消除量纲影响
    scaler = StandardScaler()
    # 训练集：拟合+标准化（计算均值和方差，再缩放数据）
    x_train=scaler.fit_transform(x_train)
    # 测试集：仅标准化（用训练集的均值方差，避免数据泄露）
    x_test=scaler.transform(x_test)

    # 初始化KNN分类模型
    estimator = KNeighborsClassifier()
    # 定义网格搜索的参数范围：K值从1到10依次尝试
    param_grid = {'n_neighbors': [i for i in range(1, 11)]}
    # 初始化网格搜索：自动找最优K值，核心参数
    # estimator：要调参的模型（KNN）
    # param_grid：要搜索的参数列表
    # cv=4：4折交叉验证，评估模型稳定性
    estimator = GridSearchCV(estimator,param_grid=param_grid, cv=4)
    # 用训练集训练网格搜索模型
    estimator.fit(x_train, y_train)

    # 打印交叉验证的最优评分
    print(f'最优评分{estimator.best_score_}')
    # 打印网格搜索找到的最优K值
    print(f'最优超参组合{estimator.best_params_}')
    # 打印训练好的最优KNN模型
    print(f'最优估计器{estimator.best_estimator_}')

    # 用最优模型对测试集做预测
    y_pred = estimator.predict(x_test)
    # 计算并打印测试集预测准确率（正确预测数/总样本数）
    print(f'准确率{accuracy_score(y_pred,y_test)}')

# 主程序入口：Python脚本的执行起点
if __name__ == '__main__':
    # 打印分隔线，美化输出
    print("="*50)
    # 打印步骤提示
    print("1. 数据可视化")
    # 调用数据可视化函数
    knn_iris_show()

    # 打印换行+分隔线
    print("\n" + "="*50)
    # 打印步骤提示
    print("2. KNN模型训练、评估与预测")
    # 调用KNN模型训练与评估函数
    knn_iris_classification()