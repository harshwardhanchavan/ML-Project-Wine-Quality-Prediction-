"""
Re-creates model.pkl from WineQT.csv using the same steps as training.ipynb.
Usage:  python train_model.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

df = pd.read_csv("WineQT.csv")
df = df.drop(columns=["Id"])

# Clip outliers with the IQR rule (same as the notebook)
for col in df.select_dtypes(include=np.number).columns:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

x = df.drop(columns=["quality"])
y = df["quality"].apply(lambda q: 0 if q <= 5 else (1 if q == 6 else 2))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=42, stratify=y
)

model = RandomForestClassifier(random_state=42, n_jobs=-1)
model.fit(x_train, y_train)

pred = model.predict(x_test)
print(f"Accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
print(classification_report(y_test, pred, target_names=["Low", "Medium", "High"]))

joblib.dump(model, "model.pkl")
print("Saved model.pkl")
