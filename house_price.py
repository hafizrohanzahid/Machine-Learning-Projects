import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# load data
df=pd.read_csv("melb_data_clean.csv")

# select features and target
X=df[['Rooms','Bathroom','Landsize','BuildingArea','YearBuilt']]
y=df['Price']

# split data 80% train 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# scale features
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

# Train model
model=LinearRegression()
model.fit(X_train_scaled, y_train)

# make predictions 
predictions=model.predict(X_test_scaled)

# evaluate 
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: ${mae:,.2f}")
print(f"R² Score: {r2:.3f}")

# show feature importance (coefficient)
# print("\nFeature Importance:")
# for feature, coef in zip(X.columns, model.coef_):
#    print(f"{feature}:{coef,.2f}")

# ploting 
plt.scatter(y_test, predictions, alpha=0.5)
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Actual VS Predicted House Prices")

# Add perfect prediction line
min_price = min(y_test.min().min(), predictions.min())
max_price = max(y_test.max().max(), predictions.max())
plt.plot([min_price, max_price], [min_price, max_price], "r--", label='Perfect Prediction')

plt.legend()
plt.show()
