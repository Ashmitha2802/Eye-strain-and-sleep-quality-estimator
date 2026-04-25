import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from catboost import CatBoostClassifier

# LOAD DATA
df = pd.read_csv("data/sleep_data_augmented.csv")

X = df[["blink_rate", "yawn_count", "eye_close_time"]]
y = df["sleep_quality"]

# ENCODE LABELS
le = LabelEncoder()
y_enc = le.fit_transform(y)

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42
)

# BASE MODELS
rf = RandomForestClassifier(n_estimators=150, random_state=42)
gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1)
cat = CatBoostClassifier(
    iterations=200,
    learning_rate=0.1,
    depth=6,
    loss_function="MultiClass",
    verbose=False
)

# HYBRID VOTING MODEL
hybrid_model = VotingClassifier(
    estimators=[
        ("rf", rf),
        ("gb", gb),
        ("cat", cat)
    ],
    voting="soft"
)

# TRAIN
hybrid_model.fit(X_train, y_train)

# EVALUATION
y_pred = hybrid_model.predict(X_test)

print("Hybrid Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=le.classes_))

# CROSS VALIDATION
cv_scores = cross_val_score(hybrid_model, X, y_enc, cv=5)
print("\nCV Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())

# SAVE MODEL
joblib.dump(hybrid_model, "models/sleep_hybrid_model.pkl")
joblib.dump(le, "models/hybrid_label_encoder.pkl")

print("✅ Hybrid model saved successfully")
