
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# load dataset
df = pd.read_csv("melb_data_clean.csv")

#--------------------------------------
# drop columns
#--------------------------------------

df.drop([
    "Suburb",
    "Address",
    "Type",
    "Method",
    "SellerG",
    "Date",
    "Distance",
    "Bedroom2",
    "CouncilArea",
    "Regionname",
    "Propertycount"
], axis=1, inplace=True)

#--------------------------------------
# Check missing values
#--------------------------------------

print("Missing Values:\n", df.isnull().sum())

#--------------------------------------
# define x and y
#--------------------------------------

X = df.drop("Price", axis=1)
y = df["Price"]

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

model = LinearRegression()

model.fit(X_train_scaled, y_train)

#--------------------------------------------
# predictions
#--------------------------------------------

predictions = model.predict(X_test_scaled)

#---------------------------------------------
# Evaluate
#---------------------------------------------

print("\nMean Absolute Error:", mean_absolute_error(y_test, predictions))

print("\nMean Squared Error:", mean_squared_error(y_test, predictions))

print("\nRoot Mean Squared Error:", np.sqrt(mean_squared_error(y_test, predictions)))

print("\nR2 Score:", r2_score(y_test, predictions))
