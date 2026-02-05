import joblib
import numpy as np

# Load trained model
model = joblib.load("../models/sleep_rf_model.pkl")

# 🔴 Live values (later webcam la irundhu varum)
blink_rate = 26
yawn_count = 3
eye_close_time = 4.5

features = np.array([[blink_rate, yawn_count, eye_close_time]])

prediction = model.predict(features)

labels = ["Good", "Moderate", "Poor"]
print("Predicted Sleep Quality:", labels[prediction[0]])
