import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df=pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
# print(df.info())
# print(df.isnull().sum())

# cleaning Data Set

df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})

df["BMI Category"] = df["BMI Category"].map({
    "Normal": 0,
    "Normal Weight": 0,
    "Overweight": 1,
    "Obese": 2
})

df = pd.get_dummies(df, columns=["Occupation"], dtype=int)

df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True)

df["Systolic"] = df["Systolic"].astype(int)
df["Diastolic"] = df["Diastolic"].astype(int)

df.drop("Blood Pressure", axis=1, inplace=True)

X = df.drop(["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level", "Stress Level"], axis=1)
y=["BMI Category", "Systolic", "Diastolic"]

X = df.drop("Quality of Sleep", axis=1)
y = df["Quality of Sleep"]

# train test split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# model training
model = LogisticRegression()
print(type(model))
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, predictions))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, predictions))
print("\nCalssification Matrix:\n", classification_report(y_test, predictions))
