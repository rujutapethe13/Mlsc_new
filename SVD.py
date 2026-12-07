import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

ratings = pd.read_csv("ratings.csv")

# User-Movie Matrix
user_movie = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)
print("Matrix Shape:", user_movie.shape)

# Apply SVD
svd = TruncatedSVD(n_components=50, random_state=42)
reduced = svd.fit_transform(user_movie)

# Reconstruct Matrix and Evaluate
reconstructed = np.dot(reduced, svd.components_)
print("Reconstruction Error:", mean_squared_error(user_movie, reconstructed))
print("Explained Variance:", svd.explained_variance_ratio_.sum())

# Plot Singular Values
plt.plot(svd.singular_values_, marker='o')
plt.xlabel("Component")
plt.ylabel("Singular Value")
plt.title("Singular Values")
plt.grid()
plt.show()

