import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df=pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
# print(df.info())
# print(df.isnull().sum())

X=df.drop["Age","Sleep Duration", "Quality of Sleep", "Physical Activity Level", "Stress Level"]
y=["BMI Category", "Blood Pressure"]

# train test split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# feature scaling
scaler = StandardScaler
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# model training
print("hello world")