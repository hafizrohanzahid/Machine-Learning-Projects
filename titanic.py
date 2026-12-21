import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# load dataset
df=pd.read_csv("Titanic_clean.csv")

#--------------------------------------
# drop columns
#--------------------------------------
df.drop(["PassengerId","Name","Ticket","Cabin"],axis=1,inplace=True)


df["Embarked"].fillna(df["Embarked"].mode()[0])

#---------------------------------------
# Encode categorical variables
#----------------------------------------
df["Gender"]=df["Gender"].map({"male":0, "female":1})

df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

#----------------------------------------
# define x and y
#----------------------------------------

X=df.drop("Survived", axis=1)
y=df["Survived"]

#-----------------------------------------
# Train Test Split
#-----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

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
print("\nCalssification Matrix:\n", classification_report(y_test, predictions))

