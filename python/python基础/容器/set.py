# ===================== 1. 创建集合 =====================
# 空集合必须用 set()，不能用 {}，{} 是空字典
s1 = set()

# 普通集合（自动去重，无序）
s2 = {10, 20, 20, 30, "Python", "Python", True}
print("集合 s2 =", s2)
print("类型：", type(s2))

# 列表转集合（快速去重）
lst = [1, 2, 2, 3, 3, 3]
s3 = set(lst)
print("列表转集合（去重）：", s3)


# ===================== 2. 集合：无序 + 无重复 =====================
# 1. 没有顺序，不支持下标索引
# print(s2[0])  # 报错！集合不能用索引访问

# 2. 自动去重
s4 = {1, 1, 2, 2, 3}
print("自动去重：", s4)


# ===================== 3. 添加元素 =====================
s = {1, 2, 3}

# add() 添加单个
s.add(4)
print("添加 4 后：", s)

# update() 添加多个
s.update([5, 6, 7])
print("update 添加多个：", s)


# ===================== 4. 删除元素 =====================
s = {1, 2, 3, 4, 5}

# remove() 删除指定元素，不存在则报错
s.remove(3)
print("remove 删除 3：", s)

# discard() 删除指定元素，不存在不报错
s.discard(99)
print("discard 删除 99（安全）：", s)

# pop() 随机删除一个
s.pop()
print("pop 随机删除：", s)

# clear() 清空
s.clear()
print("清空后：", s)


# ===================== 5. 集合运算：并集、交集、差集、对称差集、子集、超集 =====================
a = {1, 2, 3, 4}
b = {3, 4, 5, 6}

# 并集：合并所有不重复元素 |
print("并集 a | b =", a | b)
print("并集 a.union(b) =", a.union(b))

# 交集：共同拥有的元素 &
print("交集 a & b =", a & b)
print("交集 a.intersection(b) =", a.intersection(b))

# 差集：a 有 b 没有 -
print("差集 a - b =", a - b)
print("差集 a.difference(b) =", a.difference(b))

# 对称差集：两边各自独有，都有的不要 ^
print("对称差集 a ^ b =", a ^ b)
print("对称差集 a.symmetric_difference(b) =", a.symmetric_difference(b))

# 子集判断：a 是否是 b 的子集
c = {1,2}
print("c 是 a 的子集：", c.issubset(a))

# 超集判断：a 是否是 c 的超集
print("a 是 c 的超集：", a.issuperset(c))


# ===================== 6. 遍历集合 =====================
s = {"苹果", "香蕉", "橙子"}
for item in s:
    print("遍历：", item)


# ===================== 7. 常用方法 =====================
s = {1, 2, 3, 4}
print("长度 len：", len(s))
print("2 是否在集合中：", 2 in s)