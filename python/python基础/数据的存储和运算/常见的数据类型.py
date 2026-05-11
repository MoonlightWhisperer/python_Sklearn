# ==========================
# Python 常用 9 大数据类型
# ==========================

# 1. 整型 int  —— 整数，正负整数
print("========== 1. 整型 int ==========")
a = 20
b = -66
print(a, type(a))
print(b, type(b))


# 2. 浮点型 float  —— 小数
print("\n========== 2. 浮点型 float ==========")
pi = 3.14
price = 9.9
print(pi, type(pi))
print(price, type(price))


# 3. 字符串 str  —— 文本，单引号/双引号/三引号
print("\n========== 3. 字符串 str ==========")
s1 = 'It\'s a boy'  # 转义字符(\)：把有特殊功能的符号变成“普通符号”
s2 = "Python"
s3 = '''多行
字符串'''
print(s1, type(s1))
print(s2, type(s2))
print(s3)


# 4. 布尔型 bool  —— 只有 True / False
print("\n========== 4. 布尔型 bool ==========")
flag1 = True
flag2 = False
print(flag1, type(flag1))
print(flag2, type(flag2))


# 5. 列表 list  —— 有序、可修改、允许重复
print("\n========== 5. 列表 list ==========")
lst = [10, 20, "张三", 3.14]
print(lst, type(lst))
# 列表可以改值
lst[0] = 99
print("修改后列表：", lst)


# 6. 元组 tuple  —— 有序、不可修改、允许重复
print("\n========== 6. 元组 tuple ==========")
tup = (1, 2, "李四")
print(tup, type(tup))
# 元组不能修改元素，适合存固定数据


# 7. 字典 dict  —— 键值对、无序(逻辑)、可修改
print("\n========== 7. 字典 dict ==========")
dic = {"name": "小明", "age": 18, "gender": "男"}
print(dic, type(dic))
print("取值：", dic["name"])


# 8. 集合 set  —— 无序、不可重复、可去重
print("\n========== 8. 集合 set ==========")
se = {1, 2, 2, 3, 3, 4}
print(se, type(se))  # 自动去重


# 9. 空类型 NoneType  —— 空值，代表什么都没有
print("\n========== 9. 空类型 None ==========")
n = None
print(n, type(n))


# ==========================
# 数据类型分类总结
# 1. 基本类型：int float str bool None
# 2. 容器类型：list tuple dict set
# ==========================