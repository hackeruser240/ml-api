import numpy as np
from sklearn.linear_model import LinearRegression

# Example dataset
# Study hours vs exam scores
X = np.array([[2], [4], [6], [8], [10]])
y = np.array([50, 55, 65, 70, 80])

# Train the model
model = LinearRegression()
model.fit(X, y)

# Make predictions
predicted = model.predict(np.array([[7], [12]]))

print("Predicted scores:", predicted)