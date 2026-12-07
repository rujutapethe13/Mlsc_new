import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from minisom import MiniSom

data = pd.read_csv("small_air_quality_som_dataset.csv")
data = data / data.max(axis=0)

# Use (2, 2) and 100 for small direct data; use (5, 5) and 500 for full datasets
som = MiniSom(2, 2, data.shape[1])
som.random_weights_init(data)
som.train(data, 100)

print("Winning Neurons:")
for sample in data:
    print(sample, "->", som.winner(sample))


import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from minisom import MiniSom

data = pd.read_csv("small_air_quality_som_dataset.csv")

# Convert text columns into numbers
for col in data.select_dtypes(include='object'):
    data[col] = LabelEncoder().fit_transform(data[col])

# Remove missing values
data = data.dropna()

# Normalize data
data = MinMaxScaler().fit_transform(data)

# Create and train SOM
som = MiniSom(2, 2, data.shape[1])
som.random_weights_init(data)
som.train(data, 100)

print("Winning Neurons:")
for sample in data:
    print(sample, "->", som.winner(sample))
