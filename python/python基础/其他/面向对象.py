# ==============================
# 一、类 和 对象
# 类：class 是模板（人）
# 对象：实例化出来的具体实例（张三、李四）
# ==============================

# 1. 定义一个类
class Person:
    # 构造方法：创建对象时自动执行
    # 用来初始化属性
    def __init__(self, name, age):
        self.name = name  # 实例属性
        self.age = age

    # 实例方法
    def say_hello(self):
        print(f"你好，我是 {self.name}，今年 {self.age} 岁")

    def eat(self):
        print(f"{self.name} 在吃饭")

# 2. 创建对象（实例化）
p1 = Person("小明", 18)
p2 = Person("小红", 20)

# 调用属性
print("p1 的名字：", p1.name)
# 调用方法
p1.say_hello()
p2.eat()


# ==============================
# 二、继承
# 子类 继承 父类，拥有父类的属性和方法
# ==============================
print("\n========== 继承 ==========")

class Student(Person):
    # 重写构造方法
    def __init__(self, name, age, stu_id):
        # 调用父类构造
        super().__init__(name, age)
        # 子类自己的属性
        self.stu_id = stu_id

    # 子类自己的方法
    def study(self):
        print(f"{self.name} 学号 {self.stu_id} 在学习")

    # 重写父类方法
    def say_hello(self):
        print(f"大家好！我是学生 {self.name}，学号 {self.stu_id}")

# 创建子类对象
stu = Student("小李", 19, "2025001")
stu.say_hello()
stu.study()
stu.eat()  # 继承父类的方法


# ==============================
# 三、私有属性 和 私有方法（封装）
# 前面加两个下划线 __ 变成私有
# 外部不能直接访问
# ==============================
print("\n========== 封装（私有） ==========")

class Teacher:
    def __init__(self, name, salary):
        self.name = name
        self.__salary = salary  # 私有属性

    # 提供公共方法访问私有属性
    def get_salary(self):
        return self.__salary

t = Teacher("王老师", 8000)
print("老师姓名：", t.name)
# print(t.__salary)  # 报错！不能直接访问
print("老师工资：", t.get_salary())


# ==============================
# 四、总结：面向对象三大特性
# 1. 封装：把属性和方法打包成类，私有变量保护数据
# 2. 继承：子类复用父类代码
# 3. 多态：同一方法，不同子类有不同实现（基础版略）
# ==============================