import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- STEP 1: LOAD DATA (USE ONLY ONE OPTION) ---

# Option A: Manual list (from your lab manual)
#X = [[2, 60], [3, 65], [4, 70], [5, 75], [6, 80], [7, 85], [8, 90], [9, 95]]
#y = [0, 0, 0, 1, 1, 1, 1, 1]

# Option B: CSV file (if given a dataset in exam)
df = pd.read_csv('heart.csv')
X = df.drop(columns=['target'])
y = df['target']

# --- STEP 2: EVERYTHING BELOW THIS STAYS THE SAME ---
model = RandomForestClassifier(n_estimators=10)
model.fit(X, y)

# Predict single new input (for Option A)
#pred = model.predict([[5, 80]])
#print("Pass" if pred[0] == 1 else "Fail")

# --- STEP 3: ONLY USE IF GIVEN A CSV FILE (OPTION B) ---
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))