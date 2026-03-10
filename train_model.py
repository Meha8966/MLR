import numpy as np
import pickle
from sklearn.linear_model import LinearRegression

# Sample data
X = np.array([
    [1, 2, 3],
    [2, 3, 4],
    [3, 4, 5],
    [4, 5, 6],
    [5, 6, 7]
])

y = np.array([10, 15, 20, 25, 30])

model = LinearRegression()
model.fit(X, y)

with open("mlr_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("mlr_model.pkl created successfully")