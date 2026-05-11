# -*- coding: utf-8 -*-
"""
Matplotlib pyplot 常用函数大全（含所有参数详解）
覆盖：绘图、样式、子图、坐标轴、图例、网格、保存、中文显示、3D绘图
适用版本：matplotlib 3.7+
"""
import numpy as np
import matplotlib.pyplot as plt


# ===================== 全局设置（必看：解决中文/负号显示） =====================
def set_chinese():
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文：黑体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常
    plt.rcParams['figure.dpi'] = 100  # 默认清晰度


# ===================== 1. 创建画布与子图 =====================
def create_figure_subplot():
    # 1. 创建画布
    # plt.figure(num=None, figsize=None, dpi=None, facecolor=None, edgecolor=None, frameon=True)
    plt.figure(
        num=1,  # 画布编号
        figsize=(8, 6),  # 画布大小(宽,高) 单位英寸
        dpi=100,  # 分辨率（清晰度）
        facecolor='white',  # 画布背景色
        edgecolor='black',  # 边框颜色
        frameon=True  # 是否显示边框
    )

    # 2. 创建子图（网格布局）
    # plt.subplot(nrows, ncols, index)
    plt.subplot(2, 2, 1)  # 2行2列，第1个子图

    # 3. 一次性创建多个子图（最常用）
    # plt.subplots(nrows=1, ncols=1, figsize=None, dpi=None)
    fig, ax = plt.subplots(
        nrows=2,  # 行数
        ncols=2,  # 列数
        figsize=(10, 8),  # 大小
        dpi=100,  # 清晰度
        constrained_layout=True  # 自动适配布局（防重叠）
    )

    # 4. 调整子图间距
    plt.tight_layout()  # 自动调整间距
    plt.subplots_adjust(
        wspace=0.3,  # 子图水平间距
        hspace=0.4  # 子图垂直间距
    )


# ===================== 2. 基础绘图函数（高频） =====================
def basic_plots():
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    y2 = np.cos(x)

    # 1. 折线图
    # plt.plot(x, y, color=None, linestyle=None, linewidth=None, marker=None, markersize=None, label=None)
    plt.plot(
        x, y,  # x, y数据
        color='red',  # 线条颜色：英文/十六进制(#ff0000)
        linestyle='-',  # 线型：-实线 --虚线 :点线 -.点划线
        linewidth=2,  # 线宽
        marker='o',  # 标记点：o圆圈 ^三角 *星号 s方块
        markersize=4,  # 标记大小
        markerfacecolor='white',  # 标记填充色
        markeredgecolor='blue',  # 标记边框色
        label='sin(x)'  # 图例标签
    )

    # 2. 散点图
    # plt.scatter(x, y, s=None, c=None, marker=None, alpha=None, edgecolors=None)
    plt.scatter(
        x, y,
        s=20,  # 点大小
        c='blue',  # 点颜色
        marker='o',  # 点形状
        alpha=0.7,  # 透明度(0~1)
        edgecolors='black'  # 点边框色
    )

    # 3. 柱状图
    x_bar = [1, 2, 3, 4]
    y_bar = [10, 20, 15, 25]
    # plt.bar(x, height, width=None, color=None, edgecolor=None, label=None)
    plt.bar(
        x_bar, y_bar,
        width=0.6,  # 柱子宽度
        color='skyblue',  # 填充色
        edgecolor='navy',  # 边框色
        label='柱状图'
    )

    # 4. 直方图（分布）
    data = np.random.randn(1000)
    plt.hist(
        data,
        bins=30,  # 柱子数量
        color='green',
        alpha=0.6
    )

    # 5. 饼图
    plt.pie(
        [15, 30, 45, 10],
        labels=['A', 'B', 'C', 'D'],  # 标签
        colors=['r', 'g', 'b', 'y'],  # 颜色
        explode=(0.1, 0, 0, 0),  # 突出显示
        autopct='%.1f%%',  # 百分比显示格式
        shadow=True,  # 阴影
        startangle=90  # 起始角度
    )


# ===================== 3. 图表样式与装饰 =====================
def plot_style():
    # 1. 标题
    plt.title(
        label='图表标题',
        fontsize=14,  # 字体大小
        fontweight='bold',  # 加粗
        color='black',
        pad=20  # 与图表间距
    )

    # 2. 坐标轴标签
    plt.xlabel(
        'X轴名称',
        fontsize=12,
        fontweight='normal'
    )
    plt.ylabel('Y轴名称', fontsize=12)

    # 3. 坐标轴范围
    plt.xlim(0, 10)  # X轴范围
    plt.ylim(-1.5, 1.5)  # Y轴范围

    # 4. 图例
    plt.legend(
        loc='best',  # 位置：best/upper right/lower left
        fontsize=10,
        frameon=True,  # 是否显示边框
        shadow=False  # 阴影
    )

    # 5. 网格
    plt.grid(
        b=True,  # 是否显示
        linestyle='--',  # 网格线型
        linewidth=0.5,  # 网格宽度
        alpha=0.5,  # 透明度
        axis='both'  # 显示x/y轴网格
    )

    # 6. 背景色
    plt.gca().set_facecolor('#f5f5f5')  # 绘图区背景色


# ===================== 4. 文字与标注 =====================
def text_annotation():
    x = [1, 2, 3]
    y = [4, 5, 6]
    plt.plot(x, y)

    # 1. 添加文字
    plt.text(
        x=2, y=5,  # 文字坐标
        s='这里是文字',  # 文字内容
        fontsize=12,
        color='red',
        ha='center'  # 水平对齐：center/left/right
    )

    # 2. 添加注释（箭头）
    plt.annotate(
        text='最大值',
        xy=(3, 6),  # 箭头指向点
        xytext=(2.5, 5.5),  # 文字位置
        arrowprops=dict(
            arrowstyle='->',  # 箭头样式
            color='black',
            lw=1
        )
    )


# ===================== 5. 图像显示与保存 =====================
def show_save():
    # 显示图表
    plt.show()

    # 保存图片
    # plt.savefig(fname, dpi=None, format=None, bbox_inches=None, facecolor=None)
    plt.savefig(
        fname='my_plot.png',  # 保存路径+文件名
        dpi=300,  # 高清分辨率
        format='png',  # 格式：png/jpg/pdf/svg
        bbox_inches='tight',  # 裁剪多余空白
        facecolor='white'  # 背景色
    )


# ===================== 6. 高级常用函数 =====================
def advanced_plots():
    x = np.linspace(0, 5, 50)
    y = x ** 2

    # 1. 填充区域
    plt.fill_between(
        x, y, 0,  # 填充范围
        color='skyblue',
        alpha=0.3
    )

    # 2. 箱线图
    data = [np.random.randn(50) for _ in range(3)]
    plt.boxplot(
        data,
        patch_artist=True,  # 填充箱体颜色
        labels=['A', 'B', 'C']
    )

    # 3. 热力图
    matrix = np.random.rand(5, 5)
    plt.imshow(
        matrix,
        cmap='viridis',  # 配色方案
        interpolation='nearest'
    )
    plt.colorbar()  # 显示色条

    # 4. 双Y轴
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()  # 共享X轴，创建第二个Y轴
    ax1.plot(x, np.sin(x), 'r-')
    ax2.plot(x, np.exp(x), 'b-')


# ===================== 7. 3D绘图 =====================
def plot_3d():
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')  # 创建3D坐标轴

    # 3D散点图
    x = np.random.rand(50)
    y = np.random.rand(50)
    z = np.random.rand(50)
    ax.scatter(
        x, y, z,
        c='red',
        marker='o'
    )

    # 3D曲面图
    X = np.arange(-5, 5, 0.25)
    Y = np.arange(-5, 5, 0.25)
    X, Y = np.meshgrid(X, Y)
    Z = np.sin(np.sqrt(X ** 2 + Y ** 2))
    ax.plot_surface(
        X, Y, Z,
        cmap='rainbow',  # 配色
        linewidth=0,
        antialiased=True
    )

    ax.set_xlabel('X轴')
    ax.set_ylabel('Y轴')
    ax.set_zlabel('Z轴')


# ===================== 测试：完整绘图示例 =====================
def test_full_plot():
    set_chinese()  # 先设置中文

    # 准备数据
    x = np.linspace(0, 10, 100)
    y1 = np.sin(x)
    y2 = np.cos(x)

    # 创建画布
    plt.figure(figsize=(8, 5), dpi=120)

    # 绘图
    plt.plot(x, y1, label='sin(x)', color='#FF6347', linewidth=2, marker='.', markersize=3)
    plt.plot(x, y2, label='cos(x)', color='#1E90FF', linewidth=2, linestyle='--')

    # 样式设置
    plt.title('正弦与余弦曲线', fontsize=14, fontweight='bold')
    plt.xlabel('X 轴 (0~10)', fontsize=12)
    plt.ylabel('Y 轴', fontsize=12)
    plt.xlim(0, 10)
    plt.ylim(-1.2, 1.2)
    plt.legend(loc='upper right')
    plt.grid(linestyle=':', alpha=0.6)

    # 保存+显示
    plt.tight_layout()
    plt.savefig('sin_cos_plot.png', dpi=300, bbox_inches='tight')
    plt.show()


# ===================== 主程序运行 =====================
if __name__ == '__main__':
    print("===== Matplotlib 常用函数速查表 =====")
    print("1. 运行 test_full_plot() 查看完整示例")
    print("2. 按需调用其他函数学习")

    # 运行完整测试案例
    test_full_plot()

    # 调用其他功能（取消注释即可）
    # set_chinese()
    # create_figure_subplot()
    # basic_plots()
    # plot_style()
    # text_annotation()
    # advanced_plots()
    # plot_3d()