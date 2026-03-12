import joblib
import numpy as np

# load trained model
model = joblib.load("models/model.pkl")

# example sample
sample = np.array([[5.1, 3.5, 1.4, 0.2]])

prediction = model.predict(sample)

print("Prediction:", prediction)
