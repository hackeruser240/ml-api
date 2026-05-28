from flask import Flask, request, jsonify
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Training data
X = np.array([[2], [4], [6], [8], [10]])
y = np.array([50, 55, 65, 70, 80])

# Train model
model = LinearRegression().fit(X, y)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["hours"]
    prediction = model.predict(np.array([[data]]))

    return jsonify({
        "predicted_score": prediction[0]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)