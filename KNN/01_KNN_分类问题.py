# 1.导包：从sklearn库的邻居模块里，导入K近邻分类器工具
from sklearn.neighbors import KNeighborsClassifier
# from         ：固定语法，用来从库里拿工具
# sklearn      ：Python专门做机器学习的大库
# neighbors    ：库里的「邻居算法」模块
# import       ：固定语法，导入工具
# KNeighborsClassifier ：工具名字=K近邻分类器（专门用来做分类预测）

# 2.准备数据：给机器喂「学习资料」和「待测试的题」
x_train = [[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5], [6, 6, 6]]
# x_train ：训练特征 = 机器的「学习题干」
# 含义：6道题，每道题有3个条件（数字）

y_train = [0, 1, 1, 0, 1, 1]
# y_train ：训练标签 = 机器的「学习答案」
# 含义：对应上面6道题的正确答案（只有0和1两个答案）

x_test = [[9,9,9]]
# x_test ：测试特征 = 给机器出的「新考题」
# 含义：1道新题，3个条件，让机器猜答案

# 3.创建模型对象：造一个KNN预测工具
estimator = KNeighborsClassifier(n_neighbors=3)
# estimator ：模型对象 = 咱们造好的「预测小机器人」
# KNeighborsClassifier() ：调用工具，造机器人
# n_neighbors=3 ：核心参数 = 让机器人看「最近的3个邻居」来猜答案

# 4.模型训练：让小机器人记住学习资料
estimator.fit(x_train, y_train)
# estimator ：咱们的预测小机器人
# fit()      ：训练方法 = 让机器人记住「题干和答案的对应关系」
# x_train    ：喂给机器人的题干
# y_train    ：喂给机器人的答案
# 注意：KNN很懒，只记资料，不做题

# 5.模型预测：让小机器人做新考题
y_predict = estimator.predict(x_test)
# y_predict  ：预测结果 = 机器人算出的「新考题答案」
# estimator ：咱们的预测小机器人
# predict()  ：预测方法 = 让机器人做新题
# x_test     : 给机器人的新考题

# 6.打印结果：把机器人的答案显示出来
print(f'预测值为{y_predict}')
# print()    ：打印方法 = 把结果显示在屏幕上
# y_predict  : 机器人的预测答案