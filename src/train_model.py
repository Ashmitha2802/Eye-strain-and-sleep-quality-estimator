import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os

# Load augmented dataset
df = pd.read_csv("../data/sleep_data_augmented.csv")

X = df[["blink_rate", "yawn_count", "eye_close_time"]]
y = df["sleep_quality"]

# Proper split (important!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Random Forest with regularization
model = RandomForestClassifier(
    n_estimators=120,
    max_depth=6,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Results
print("✅ Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


os.makedirs("../models", exist_ok=True)

joblib.dump(model, "../models/sleep_rf_model.pkl")
print("✅ Model saved as sleep_rf_model.pkl")