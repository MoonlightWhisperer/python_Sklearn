# -*- coding: utf-8 -*-
"""
NumPy 常用函数大全（含所有参数详解）
覆盖：创建数组、形状操作、索引切片、数学运算、统计、随机数、线性代数
适用版本：numpy 1.21+
"""
import numpy as np


# ===================== 1. 创建数组 (最基础) =====================
def create_arrays():
    # 1. 从列表/元组创建数组
    # np.array(object, dtype=None, copy=True, order=None, subok=False, ndmin=0)
    arr1 = np.array(
        object=[1, 2, 3],  # 数据源：列表/元组/迭代器
        dtype=np.float32,  # 数据类型：int/float/bool等
        copy=True,  # 是否复制数据
        ndmin=2  # 最小维度
    )

    # 2. 创建固定值数组
    np.zeros(
        shape=(2, 3),  # 数组形状：元组(行,列)
        dtype=np.float64  # 数据类型
    )  # 全0数组
    np.ones(
        shape=(3, 2),  # 形状
        dtype=np.int32  # 类型
    )  # 全1数组
    np.full(
        shape=(2, 2),  # 形状
        fill_value=5,  # 填充值
        dtype=None  # 类型
    )  # 自定义值数组

    # 3. 创建有序数组
    # np.arange(start, stop, step, dtype=None)
    np.arange(
        start=0,  # 起始值（包含）
        stop=10,  # 结束值（不包含）
        step=2,  # 步长
        dtype=None  # 类型
    )  # 等差序列
    # np.linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None)
    np.linspace(
        start=0,  # 起始
        stop=10,  # 结束
        num=5,  # 生成元素个数
        endpoint=True,  # 是否包含结束值
        retstep=False  # 是否返回步长
    )  # 均分序列

    # 4. 单位矩阵
    np.eye(
        N=3,  # 行数
        M=3,  # 列数
        k=0,  # 对角线偏移量
        dtype=np.float64  # 类型
    )
    np.identity(
        n=3,  # 方阵阶数
        dtype=None  # 类型
    )

    # 5. 随机数组
    np.random.random(
        size=(2, 3)  # 形状：0~1随机数
    )
    np.random.randint(
        low=0,  # 最小值
        high=10,  # 最大值
        size=(2, 3)  # 形状
    )  # 整数随机数


# ===================== 2. 数组属性查看 =====================
def array_attributes(arr):
    arr.ndim  # 维度：1维/2维/3维
    arr.shape  # 形状：(行数,列数)
    arr.size  # 总元素个数
    arr.dtype  # 数据类型
    arr.itemsize  # 每个元素字节大小
    arr.nbytes  # 总字节数


# ===================== 3. 数组形状操作 =====================
def reshape_operations(arr):
    # 1. 重塑形状
    arr.reshape(
        newshape=(2, 3),  # 新形状
        order='C'  # C=行优先，F=列优先
    )
    # 2. 展平数组
    arr.flatten(
        order='C'  # 展平顺序
    )
    # 3. 转置
    arr.T  # 快速转置
    arr.transpose(
        axes=None  # 轴顺序
    )
    # 4. 增加维度
    np.expand_dims(
        a=arr,
        axis=0  # 新增维度的位置
    )
    # 5. 压缩维度（删除单维度）
    np.squeeze(
        a=arr,
        axis=None  # 指定要删除的轴
    )


# ===================== 4. 索引与切片 =====================
def index_slice(arr):
    # 1. 基础索引
    arr[0]  # 第1个元素
    arr[1, 2]  # 第2行第3列
    arr[0:2, 1:3]  # 切片：行0~1，列1~2

    # 2. 布尔索引
    arr[arr > 5]  # 筛选大于5的元素

    # 3. 整数数组索引
    arr[[0, 2], [1, 3]]  # 按指定位置索引

    # 4. 条件查找
    np.where(
        condition=arr > 5,  # 条件
        x=1,  # 满足条件赋值
        y=0  # 不满足条件赋值
    )


# ===================== 5. 数组拼接与拆分 =====================
def concat_split(arr1, arr2):
    # 1. 拼接
    np.concatenate(
        (arr1, arr2),  # 要拼接的数组
        axis=0  # 拼接轴：0=纵向，1=横向
    )
    np.vstack(
        (arr1, arr2)  # 垂直拼接（纵向）
    )
    np.hstack(
        (arr1, arr2)  # 水平拼接（横向）
    )

    # 2. 拆分
    np.split(
        ary=arr1,
        indices_or_sections=2,  # 拆分份数/位置
        axis=0  # 拆分轴
    )
    np.hsplit(arr1, 2)  # 水平拆分
    np.vsplit(arr1, 2)  # 垂直拆分


# ===================== 6. 数学运算 (高频) =====================
def math_operations(arr):
    # 1. 基础运算
    np.add(arr, 1)  # 加1 等价 arr+1
    np.subtract(arr, 1)  # 减1
    np.multiply(arr, 2)  # 乘2
    np.divide(arr, 2)  # 除2
    np.power(arr, 2)  # 平方
    np.sqrt(arr)  # 开方
    np.abs(arr)  # 绝对值

    # 2. 三角函数
    np.sin(arr)
    np.cos(arr)
    np.tan(arr)

    # 3. 指数/对数
    np.exp(arr)  # 自然指数
    np.log(arr)  # 自然对数
    np.log10(arr)  # 10为底对数


# ===================== 7. 统计函数 =====================
def statistics_functions(arr):
    # 全局统计
    arr.sum(
        axis=None,  # 计算轴：0=列，1=行，None=全部
        keepdims=False  # 是否保持维度
    )
    arr.mean(axis=0, keepdims=False)  # 均值
    arr.min(axis=1)  # 最小值
    arr.max(axis=0)  # 最大值
    arr.std(axis=None)  # 标准差
    arr.var(axis=None)  # 方差
    arr.median()  # 中位数

    # 索引查找
    arr.argmax(axis=0)  # 最大值索引
    arr.argmin(axis=1)  # 最小值索引

    # 百分位数
    np.percentile(
        a=arr,
        q=50,  # 百分位
        axis=None  # 轴
    )


# ===================== 8. 矩阵运算 (线性代数) =====================
def linear_algebra(arr1, arr2):
    # 矩阵乘法
    np.dot(arr1, arr2)  # 点积
    arr1 @ arr2  # 快捷矩阵乘法
    np.matmul(arr1, arr2)  # 矩阵乘法

    # 矩阵分解/逆
    np.linalg.inv(arr1)  # 逆矩阵
    np.linalg.det(arr1)  # 行列式
    np.linalg.eig(arr1)  # 特征值/特征向量
    np.linalg.svd(arr1)  # 奇异值分解


# ===================== 9. 随机数生成 =====================
def random_functions():
    # 均匀分布
    np.random.rand(2, 3)  # 0~1均匀分布
    np.random.uniform(
        low=0, high=10, size=(2, 3)
    )  # 指定范围均匀分布

    # 正态分布
    np.random.randn(2, 3)  # 标准正态分布
    np.random.normal(
        loc=0,  # 均值
        scale=1,  # 标准差
        size=(2, 3)  # 形状
    )

    # 随机种子（固定结果）
    np.random.seed(
        seed=42  # 种子值
    )


# ===================== 10. 数值处理 =====================
def value_process(arr):
    # 四舍五入
    np.round(
        a=arr,
        decimals=2  # 保留小数位数
    )
    np.floor(arr)  # 向下取整
    np.ceil(arr)  # 向上取整

    # 空值/无穷处理
    np.isnan(arr)  # 判断空值
    np.isinf(arr)  # 判断无穷大
    np.nan_to_num(
        x=arr,
        nan=0.0,  # 空值替换值
        posinf=None,  # 正无穷替换
        neginf=None  # 负无穷替换
    )


# ===================== 11. 文件读写 =====================
def file_io(arr):
    # 保存数组
    np.save(
        file='data.npy',  # 文件名
        arr=arr  # 数组
    )
    # 加载数组
    np.load(
        file='data.npy'  # 文件名
    )

    # 保存多个数组
    np.savez(
        file='data.npz',
        arr1=arr,
        arr2=arr
    )

    # 文本文件
    np.savetxt(
        fname='data.txt',
        X=arr,
        fmt='%.2f',  # 格式
        delimiter=','  # 分隔符
    )
    np.loadtxt(
        fname='data.txt',
        delimiter=','
    )


# ===================== 测试运行 =====================
if __name__ == '__main__':
    # 创建测试数组
    test_arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    test_arr2 = np.ones((2, 3))

    print("=== 测试数组 ===")
    print(test_arr)
    print("\n数组属性：")
    print(f"维度: {test_arr.ndim}, 形状: {test_arr.shape}, 类型: {test_arr.dtype}")

    # 按需取消注释调用函数
    # array_attributes(test_arr)
    # reshape_operations(test_arr)
    # math_operations(test_arr)
    # statistics_functions(test_arr)