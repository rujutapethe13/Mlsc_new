import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv("Regression_Smart_Manufacturing_Machine_Efficiency_Dataset_1000(Sheet).csv")

X = data.drop(columns=["Machine Efficiency (%)"])
y = data["Machine Efficiency (%)"]

# 80:10:10 Data Split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Train and Predict
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluation
print("Training:", len(X_train), "Validation:", len(X_val), "Testing:", len(X_test))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Plotting
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
plt.xlabel("Actual Efficiency (%)")
plt.ylabel("Predicted Efficiency (%)")
plt.title("Actual vs Predicted Machine Efficiency")
plt.grid()
plt.show()