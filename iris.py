
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# load dataset
df = pd.read_csv("Iris.csv")

#--------------------------------------
# drop columns
#--------------------------------------

df.drop(["Id"], axis=1, inplace=True)

#---------------------------------------
# Check missing values
#---------------------------------------

print("Missing Values:\n", df.isnull().sum())

#----------------------------------------
# Encode categorical variables
#----------------------------------------

df["Species"] = df["Species"].map({
    "Iris-setosa": 0,
    "Iris-versicolor": 1,
    "Iris-virginica": 2
})

#----------------------------------------
# define x and y
#----------------------------------------

X = df.drop("Species", axis=1)
y = df["Species"]

#-----------------------------------------
# Train Test Split
#-----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#------------------------------------------
# feature scaling
#------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#-------------------------------------------
# model training
#-------------------------------------------

model = LogisticRegression()

model.fit(X_train_scaled, y_train)

#--------------------------------------------
# predictions
#--------------------------------------------

predictions = model.predict(X_test_scaled)

#---------------------------------------------
# Evaluate
#---------------------------------------------

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, predictions))

print("\nClassification Report:\n", classification_report(y_test, predictions))
