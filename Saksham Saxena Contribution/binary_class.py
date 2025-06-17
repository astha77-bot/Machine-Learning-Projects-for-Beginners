import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt
# %matplotlib inline
 
df = pd.read_csv("binary.csv")
print(df)

# plotting 
plt.scatter(df.age, df.have_insurance, marker = '+' , color = 'red')
# plt.show()
# print(df.shape)
from sklearn.model_selection import train_test_split
x_train , x_test , y_train , y_test =train_test_split(df[['age']], df.have_insurance, train_size = 0.9)
print("\n " , x_test)

from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(x_train, y_train)

dat = model.predict(x_test)
print(dat)

score = model.score(x_test, y_test)
print(score)

score_proba=model.predict_proba(x_test)
print(score_proba)