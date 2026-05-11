# ==============================
# Python 输入与输出 基础语法
# ==============================

# ========== 一、输出 print() ==========
# 1. 直接输出内容
print("Hello Python")
print(123)
print(3.14)

# 2. 一次性输出多个内容，默认空格分隔
name = "张三"
age = 18
print(name, age)

# 3. 自定义分隔符 sep
print(name, age, 175.5, sep="---")

# 4. 自定义结束符 end，默认是换行
print("第一行", end="")
print("第二行（不换行）")


# ========== 二、输入 input() ==========
# 1. 接收键盘输入，默认得到 字符串类型
print("\n---------- 开始输入演示 ----------")
username = input("请输入你的名字：")
print("你输入的名字是：", username)

# 2. 输入数字，需要强制类型转换
# input 拿到的永远是字符串，必须转 int/float
num1 = int(input("请输入第一个整数："))
num2 = int(input("请输入第二个整数："))
print("两数相加结果：", num1 + num2)

# 3. 输入小数
price = float(input("请输入价格："))
print("价格是：", price)


# ========== 三、格式化输出 ==========
# 方式1：f-string 推荐
name2 = "李四"
score = 95
print(f"姓名：{name2}，成绩：{score}")

# 方式2：% 占位符
print("姓名：%s，成绩：%d" % (name2, score))

# 方式3：format
print("姓名：{}，成绩：{}".format(name2, score))