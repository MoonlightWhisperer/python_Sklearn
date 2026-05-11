# ===================== 1. 创建字典 =====================
# 空字典
d1 = {}
d2 = dict()

# 普通字典
stu = {"name": "小明", "age": 18, "gender": "男"}
print("原始字典：", stu)
print("字典类型：", type(stu))

# 用 dict() 创建
d3 = dict(name="小红", age=20)
print("dict()创建：", d3)


# ===================== 2. 取值（查） =====================
# 方式1：键取值，键不存在会报错
print("姓名：", stu["name"])
print("年龄：", stu["age"])

# 方式2：get() 取值，键不存在返回None，不会报错
print("性别：", stu.get("gender"))
print("身高：", stu.get("height"))       # 不存在返回 None
print("身高默认值：", stu.get("height", 175))


# ===================== 3. 新增 / 修改元素 =====================
# 键存在：修改值；键不存在：新增键值对
stu["age"] = 19        # 修改
stu["height"] = 175    # 新增
print("修改新增后：", stu)


# ===================== 4. 删除元素 =====================
# del 删除指定键值对
del stu["gender"]
print("del删除gender：", stu)

# pop() 删除指定键，返回对应值
age = stu.pop("age")
print("pop删除age，拿到值：", age)
print("删除后字典：", stu)

# popitem() 随机删除一组(3.7+删最后一组)
stu.popitem()
print("popitem删除后：", stu)

# clear() 清空字典
# stu.clear()


# ===================== 5. 常用方法 =====================
student = {"name": "小李", "age": 22, "city": "北京"}

# 获取所有键 keys()
print("所有键：", student.keys())

# 获取所有值 values()
print("所有值：", student.values())

# 获取所有键值对 items()
print("所有键值对：", student.items())

# 长度
print("字典长度：", len(student))


# ===================== 6. 字典遍历 =====================
# 遍历所有键
for k in student.keys():
    print("键：", k)

# 遍历所有值
for v in student.values():
    print("值：", v)

# 遍历键值对（最常用）
for k, v in student.items():
    print(f"{k} : {v}")


# ===================== 7. 字典嵌套 =====================
# 列表里面套字典
school = [
    {"name": "小明", "age": 18},
    {"name": "小红", "age": 19}
]
print("嵌套字典：", school)
print("取第二个学生姓名：", school[1]["name"])


# ===================== 8. 字典组包和解包 =====================
# ** 解包字典
d_a = {"a": 1, "b": 2}
d_b = {**d_a, "c": 3}
print("字典解包合并：", d_b)