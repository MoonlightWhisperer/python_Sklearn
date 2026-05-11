# ===================== 1. 创建字符串 =====================
# 单引号、双引号、三引号 都可以
s1 = 'hello'
s2 = "python"
s3 = '''多行
字符串'''

print("字符串 s1 =", s1)
print("字符串类型:", type(s1))


# ===================== 2. 字符串索引（取单个字符） =====================
# 索引从 0 开始
s = "abcdef"
print("第 0 个字符:", s[0])
print("第 3 个字符:", s[3])
print("最后一个字符:", s[-1])


# ===================== 3. 字符串切片（取一段） =====================
# 格式：[起始:结束:步长]
print("前3个字符:", s[:3])
print("第1到第4个:", s[1:4])
print("倒着取:", s[::-1])  # 字符串反转


# ===================== 4. 字符串常用查找与判断 =====================
msg = "Hello World Python"

# 查找子串位置
print("find('World'):", msg.find("World"))

# 判断是否以某字符串开头/结尾
print("startswith('Hello'):", msg.startswith("Hello"))
print("endswith('Python'):", msg.endswith("Python"))

# 判断是否全是字母/数字
print("isalpha():", "abc123".isalpha())
print("isdigit():", "12345".isdigit())

# 判断是否包含子串
print("'World' in msg:", "World" in msg)


# ===================== 5. 字符串大小写转换 =====================
print("大写:", msg.upper())
print("小写:", msg.lower())
print("首字母大写:", msg.capitalize())


# ===================== 6. 替换、分割、去空格 =====================
str_test = "  apple-banana-orange  "

# 去两边空格
print("strip():", str_test.strip())

# 替换
print("replace('apple', 'pear'):", str_test.replace("apple", "pear"))

# 分割成列表
print("split('-'):", str_test.strip().split("-"))


# ===================== 7. 字符串拼接 =====================
a = "I"
b = "love"
c = "Python"

# + 拼接
res = a + " " + b + " " + c
print("+ 拼接:", res)

# f-string 拼接（最常用）
res2 = f"{a} {b} {c}!!!"
print("f-string 拼接:", res2)


# ===================== 8. 字符串长度 =====================
print("len(msg):", len(msg))


# ===================== 9. 重要特性：字符串不可变 =====================
# 不能直接修改某个字符，会报错
# s[0] = "A"  # 报错！str 不支持修改