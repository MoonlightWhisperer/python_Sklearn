# -*- coding: utf-8 -*-
"""
Pandas 常用函数大全（含所有参数详解）
覆盖：创建数据、查看数据、数据清洗、筛选、统计、分组、合并、IO、时间序列
适用版本：pandas 2.0+
"""
import pandas as pd
import numpy as np


# ===================== 1. 创建 Pandas 对象 (Series / DataFrame) =====================
def create_pandas_objects():
    # 1. Series 一维数据
    # pd.Series(data=None, index=None, dtype=None, name=None, copy=False)
    s = pd.Series(
        data=[1, 2, 3],  # 数据：列表/数组/字典
        index=['a', 'b', 'c'],  # 索引：自定义行标签
        dtype='int64',  # 数据类型：指定int/float/str等
        name='series_demo',  # Series名称
        copy=False  # 是否复制数据
    )

    # 2. DataFrame 二维表格
    # pd.DataFrame(data=None, index=None, columns=None, dtype=None, copy=None)
    df = pd.DataFrame(
        data={'姓名': ['张三', '李四'], '年龄': [20, 21]},  # 数据：字典/二维数组
        index=['学生1', '学生2'],  # 行索引
        columns=['姓名', '年龄', '性别'],  # 列名（可自定义顺序/新增）
        dtype=None,  # 全局数据类型
        copy=False  # 是否复制数据
    )
    return s, df


# ===================== 2. 数据快速查看 (最常用！) =====================
def view_data_basic(df):
    # 1. 前N行 / 后N行
    df.head(n=5)  # n：查看前n行，默认5
    df.tail(n=5)  # n：查看后n行，默认5

    # 2. 数据基础信息
    df.info(verbose=True, null_counts=True)  # verbose：显示全部列信息；null_counts：显示空值计数
    df.describe(percentiles=[0.25, 0.5, 0.75], include='all')  # 统计描述；percentiles：分位数；include：包含的列类型

    # 3. 索引/列名/形状
    df.index  # 行索引
    df.columns  # 列名
    df.shape  # (行数, 列数)
    df.values  # 转为numpy数组
    df.dtypes  # 每列数据类型


# ===================== 3. 数据选择与筛选 (核心) =====================
def select_filter_data(df):
    # 1. 按列选择
    df['列名']  # 单列
    df[['列1', '列2']]  # 多列

    # 2. 按标签选择 loc [行标签, 列标签]
    df.loc['行名', '列名']
    df.loc[:, '列1':'列3']  # 切片所有行，列1到列3
    df.loc[df['年龄'] > 20, :]  # 条件筛选

    # 3. 按位置选择 iloc [行号, 列号]
    df.iloc[0, 0]  # 第1行第1列
    df.iloc[:3, :2]  # 前3行，前2列

    # 4. 条件查询 query()
    df.query('年龄 > 20 and 姓名 == "张三"')  # 字符串表达式筛选

    # 5. 去重
    df.drop_duplicates(
        subset=['列1', '列2'],  # 按指定列去重
        keep='first',  # 保留：first(第一条)/last(最后一条)/False(全删)
        ignore_index=False  # 是否重置索引
    )


# ===================== 4. 数据清洗 (空值/替换/修改) =====================
def clean_data(df):
    # 1. 空值处理
    df.isna()  # 判断空值，返回布尔值
    df.notna()  # 判断非空值
    df.dropna(
        axis=0,  # 0=删行，1=删列
        how='any',  # any=含1个空值就删，all=全是空值才删
        subset=['列1'],  # 只检查指定列的空值
        thresh=None  # 保留至少n个非空值的行/列
    )
    df.fillna(
        value=0,  # 填充值
        method='ffill',  # 填充方式：ffill(前向填充)/bfill(后向填充)
        axis=0,  # 填充方向
        inplace=False  # 是否直接修改原数据
    )

    # 2. 数据替换
    df.replace(
        to_replace='旧值',  # 要替换的值
        value='新值',  # 替换后的值
        regex=False  # 是否支持正则表达式
    )

    # 3. 修改列名/索引
    df.rename(
        columns={'旧列名': '新列名'},  # 列名修改
        index={'旧行名': '新行名'},  # 行名修改
        inplace=False
    )

    # 4. 重置索引
    df.reset_index(
        drop=True,  # True=删除原索引，False=把原索引转为列
        inplace=False
    )

    # 5. 设置索引
    df.set_index(
        keys='列名',  # 用指定列作为新索引
        drop=True,  # 是否删除原列
        inplace=False
    )


# ===================== 5. 数据计算与统计 (高频) =====================
def calculate_stats(df):
    # 单列/全表统计
    df['年龄'].sum(skipna=True)  # 求和；skipna：是否跳过空值
    df['年龄'].mean(skipna=True)  # 平均值
    df['年龄'].median(skipna=True)  # 中位数
    df['年龄'].max()  # 最大值
    df['年龄'].min()  # 最小值
    df['年龄'].std()  # 标准差
    df['年龄'].var()  # 方差
    df['年龄'].count()  # 非空值计数
    df['年龄'].value_counts(
        normalize=False,  # 是否返回占比
        sort=True,  # 是否排序
        ascending=False  # 升序/降序
    )  # 频次统计

    # 相关系数/协方差
    df.corr()  # 相关系数矩阵
    df.cov()  # 协方差矩阵

    # 排序
    df.sort_values(
        by='列名',  # 排序依据列
        ascending=True,  # True=升序，False=降序
        na_position='last'  # 空值位置：first/last
    )
    df.sort_index(
        ascending=True,
        inplace=False
    )


# ===================== 6. 分组与聚合 (groupby) =====================
def group_aggregate(df):
    # 基础分组
    grouped = df.groupby(
        by='分组列名',  # 分组依据：单列/多列(列表)
        axis=0,  # 0=按行分组
        as_index=True,  # True=分组列作为索引
        dropna=True  # 是否丢弃空值组
    )

    # 分组后聚合
    grouped.sum()
    grouped.agg({
        '年龄': 'mean',  # 年龄列求均值
        '成绩': ['sum', 'max']  # 成绩列同时求和、最大值
    })

    # 遍历分组
    for name, group in grouped:
        print(name, group)


# ===================== 7. 数据合并与连接 =====================
def merge_concat_data(df1, df2):
    # 1. 横向合并（类似SQL join）
    pd.merge(
        left=df1,
        right=df2,
        on='关联列名',  # 关联列（两表共有）
        left_on=None,  # 左表关联列
        right_on=None,  # 右表关联列
        how='inner',  # 连接方式：inner/left/right/outer
        suffixes=('_x', '_y')  # 重复列名后缀
    )

    # 2. 纵向拼接
    pd.concat(
        objs=[df1, df2],  # 要拼接的DataFrame列表
        axis=0,  # 0=纵向拼接，1=横向拼接
        ignore_index=False,  # 是否重置索引
        join='outer'  # 连接方式
    )

    # 3. 横向拼接（简单合并）
    df1.join(df2, how='left')


# ===================== 8. 文件读写 (Excel/CSV) =====================
def io_functions():
    # 1. CSV文件
    # 读取
    pd.read_csv(
        filepath_or_buffer='data.csv',  # 文件路径
        sep=',',  # 分隔符：逗号/制表符/空格
        header=0,  # 表头行号，0=第一行做列名
        index_col=0,  # 哪一列作为索引
        encoding='utf-8',  # 编码：gbk/utf-8
        nrows=100  # 只读取前n行
    )
    # 写入
    pd.DataFrame().to_csv(
        path_or_buf='output.csv',
        index=False,  # 不写入行索引
        encoding='utf-8'
    )

    # 2. Excel文件
    # 读取
    pd.read_excel(
        io='data.xlsx',
        sheet_name='Sheet1',  # 工作表名/序号
        header=0
    )
    # 写入
    pd.DataFrame().to_excel(
        excel_writer='output.xlsx',
        sheet_name='Sheet1',
        index=False
    )


# ===================== 9. 时间序列处理 =====================
def time_series():
    # 生成时间序列
    pd.date_range(
        start='2024-01-01',
        end='2024-01-31',
        periods=None,  # 生成n个时间点
        freq='D',  # 频率：D(天)/H(小时)/M(月)/Y(年)
        tz=None  # 时区
    )

    # 时间列转换
    pd.to_datetime(
        arg=['2024-01-01'],  # 时间字符串/列
        format='%Y-%m-%d',  # 时间格式
        errors='coerce'  # 错误值转为NaT
    )

    # 时间重采样
    pd.DataFrame().resample(
        rule='M',  # 重采样频率
        axis=0
    ).sum()


# ===================== 10. 高级常用函数 =====================
def advanced_functions(df):
    # 1. 数据映射
    df['新列'] = df['原列'].map({'男': 1, '女': 0})  # 字典映射

    # 2. 数据分箱
    pd.cut(
        x=df['年龄'],
        bins=[0, 18, 30, 60],  # 分箱边界
        labels=['未成年', '青年', '中年']  # 分箱标签
    )

    # 3. 遍历行
    for index, row in df.iterrows():
        print(index, row['姓名'])

    # 4. 条件赋值 where
    df.where(
        cond=df['年龄'] > 20,  # 条件
        other=0  # 不满足条件的值
    )


# ===================== 测试运行 =====================
if __name__ == '__main__':
    # 创建测试数据
    test_series, test_df = create_pandas_objects()

    # 打印测试数据
    print("=== Series 示例 ===")
    print(test_series)
    print("\n=== DataFrame 示例 ===")
    print(test_df)

    # 调用函数（按需取消注释学习）
    # view_data_basic(test_df)
    # select_filter_data(test_df)
    # clean_data(test_df)
    # calculate_stats(test_df)