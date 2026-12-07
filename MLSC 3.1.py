import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --- STEP 1: LOAD DATA (USE ONLY ONE OPTION) ---

# Option A: Clean CSV (e.g., heart.csv)
#df = pd.read_csv('heart.csv')
#X = df.drop(columns=['target'])
#y = df['target']

# Option B: CSV with blanks and text (e.g., tested.csv)
df = pd.read_csv('tested.csv')[['Age', 'Sex', 'Survived']].dropna()
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
X = df.drop(columns=['Survived'])
y = df['Survived']

# Option C: Manual dictionary (e.g., Studyhours)
# df = pd.DataFrame({
#     "Studyhours": [2, 3, 4, 6, 7, 8],
#     "Attendance": [55, 60, 65, 80, 85, 90],
#     "Result": [0, 0, 0, 1, 1, 1]
# })
# X = df[['Studyhours', 'Attendance']]
# y = df['Result']

# --- STEP 2: EVERYTHING BELOW THIS STAYS THE SAME ---
X_train, X_test, y_train, y_test = train_test_split(X, y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predictions:", y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))

# --- STEP 3: ONLY ADD IF ASKED TO PREDICT ONE NEW INPUT ---
new_input = pd.DataFrame([[25, 0]], columns=X.columns)  # Age=25, Sex=0 (female)
pred = model.predict(scaler.transform(new_input))
print("Survived" if pred[0] == 1 else "Did not survive")