import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

df = pd.read_csv("AI4I_Style_Predictive_Maintenance_10000_Records.csv").dropna()

# Encode categorical columns
for col in df.select_dtypes(include='object'):
    df[col] = LabelEncoder().fit_transform(df[col])

# Separate features
X = df.drop("Machine_failure", axis=1) #if "Machine_failure" in df else df

# Scaling and PCA
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Results
print("Original Shape:", X.shape)
print("Reduced Shape:", X_pca.shape)
print("Explained Variance:", pca.explained_variance_ratio_)
print("Total Variance:", sum(pca.explained_variance_ratio_))

# Explained Variance Graph
plt.plot(range(1, len(pca.explained_variance_ratio_)+1),
         pca.explained_variance_ratio_, marker='o')
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance")
plt.title("PCA Explained Variance")
plt.grid()
plt.show()

# PCA Projection
if X_pca.shape[1] >= 2:
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA Projection")
    plt.show()