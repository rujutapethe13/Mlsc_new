import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("Logistic_Smart_Manufacturing_Machine_Failure_Dataset_1000(MachineFailureDataset).csv")

X = data.drop("Machine Status", axis=1)
Y = data["Machine Status"]

# Split and Train
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", round(accuracy_score(Y_test, Y_pred) * 100, 2), "%")
print(classification_report(Y_test, Y_pred))

# Predict New Machine (Enter values)
new_machine = pd.DataFrame([{
    "Machine Hours": 500,
    "Temperature (°C)": 75,
    "Vibration (mm/s)": 5.5,
    "Pressure (bar)": 3.8,
    "Humidity (%)": 60,
    "Power (kW)": 48
}])

prediction = model.predict(new_machine)
print("Machine Status:", "FAILURE" if prediction[0] == 1 else "NORMAL")