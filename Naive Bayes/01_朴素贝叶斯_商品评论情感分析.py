import numpy as np
import pandas as pd
import jieba
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import CountVectorizer

import warnings
warnings.filterwarnings('ignore')

# ===================== 1. 读取数据 =====================
df = pd.read_csv('./data/book.csv', sep=';', names=['序号', '内容', '评价'], encoding='utf-8')

# ===================== 2. 制作标签：好评=1，差评=0 =====================
df['labels'] = np.where(df['评价'] == "好评", 1, 0)
y = df['labels']

# ===================== 3. 中文分词 =====================
comment_list = [','.join(jieba.lcut(line)) for line in df['内容'].values]

# ===================== 4. 加载停用词 =====================
with open('./data/stopwords.txt', 'r', encoding='utf-8') as src_f:
    stopwords_list = src_f.readlines()
    stopwords_list = [line.strip() for line in stopwords_list]
    stopwords_list = list(set(stopwords_list))

# ===================== 5. 文本转数字矩阵 =====================
transformer = CountVectorizer(stop_words=stopwords_list)
x = transformer.fit_transform(comment_list).toarray()

# ===================== 自动分层划分数据集 =====================
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,        # 30% 测试集
    stratify=y,           # 保持类别比例
    random_state=42
)

# ===================== 6. 训练朴素贝叶斯 =====================
estimator = MultinomialNB()
estimator.fit(x_train, y_train)

# ===================== 7. 预测 & 评估 =====================
y_pred = estimator.predict(x_test)

print("=" * 50)
print("真实标签：", y_test.values)
print("预测标签：", y_pred)
print("=" * 50)
print(f"准确率：{accuracy_score(y_test, y_pred):.2f}")
print("=" * 50)
print("分类报告：")
print(classification_report(y_test, y_pred))