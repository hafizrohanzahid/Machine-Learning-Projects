import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df=pd.read_csv("Salary_Data.csv")
# print(df)

feature=["YearsExperience"]
X=df[feature]
Y=df["Salary"]

model=LinearRegression()
model.fit(X, Y)

# predictions
predictions=model.predict(X)
# metrices-----
mean=mean_absolute_error(Y, predictions)

plt.scatter(X, Y)
plt.plot(X, predictions)
plt.xlabel("Years of experience")
plt.ylabel("Salary")
plt.title("Salary vs Exspereince (LinearRegression)")
plt.show()

# new data
new_data=[[8.9]]
predicted_salary=model.predict(new_data)
print(predicted_salary)