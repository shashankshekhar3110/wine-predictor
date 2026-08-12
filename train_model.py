"""
Trains the wine quality classifier and saves the artifacts needed
for deployment: scaler.pkl, model.pkl, feature_columns.pkl

Run this once (locally or in your conda env) with:
    python train_model.py
"""

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load data
wine = pd.read_csv("winequality.csv")

# 2. Turn quality score into binary good/bad label (same as notebook)
bins = (2, 6.5, 8)
group_names = ["bad", "good"]
wine["quality"] = pd.cut(wine["quality"], bins=bins, labels=group_names)
label_encoder = LabelEncoder()
wine["quality"] = label_encoder.fit_transform(wine["quality"])  # bad=0, good=1

X = wine.drop("quality", axis=1)
y = wine["quality"]
feature_columns = list(X.columns)

# 3. Train/test split (kept identical to the notebook for comparable metrics)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=5
)

# 4. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train the Random Forest (best performing model from the comparison)
model = RandomForestClassifier(
    n_estimators=200, criterion="entropy", random_state=0
)
model.fit(X_train_scaled, y_train)

# 6. Report performance
y_pred = model.predict(X_test_scaled)
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

# 7. Refit on ALL data before saving, so the deployed model uses every
#    available row (standard practice once you've picked your model)
scaler_final = StandardScaler()
X_all_scaled = scaler_final.fit_transform(X)
model_final = RandomForestClassifier(
    n_estimators=200, criterion="entropy", random_state=0
)
model_final.fit(X_all_scaled, y)

# 8. Save everything the app needs
joblib.dump(model_final, "model.pkl")
joblib.dump(scaler_final, "scaler.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nSaved model.pkl, scaler.pkl, feature_columns.pkl, label_encoder.pkl")
