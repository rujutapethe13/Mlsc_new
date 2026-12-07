import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("bank.csv").dropna()

# Encode categorical columns
for col in df.select_dtypes(include='object'):
    df[col] = LabelEncoder().fit_transform(df[col])

X, y = df.drop("y", axis=1), df["y"]

# Split and Scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply LDA
lda = LinearDiscriminantAnalysis(n_components=1)
X_train_lda = lda.fit_transform(X_train, y_train)
X_test_lda = lda.transform(X_test)

# Train Logistic Regression
model = LogisticRegression()
model.fit(X_train_lda, y_train)
prediction = model.predict(X_test_lda)

# Evaluation
print("Accuracy:", accuracy_score(y_test, prediction))
print(classification_report(y_test, prediction))

# Visualization
plt.scatter(X_train_lda, [0]*len(X_train_lda), c=y_train, cmap='viridis')
plt.xlabel("LDA Component")
plt.title("Linear Discriminant Analysis")
plt.show()
