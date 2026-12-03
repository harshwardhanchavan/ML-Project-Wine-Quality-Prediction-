"""Backend: loads the trained model and turns wine measurements into a quality prediction."""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "model.pkl"

# Must match the column names and order used when the model was trained.
FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

# Class labels used in the notebook: quality <= 5 -> 0, == 6 -> 1, >= 7 -> 2
LABELS = {0: "Low Quality", 1: "Medium Quality", 2: "High Quality"}

_model = None


def load_model():
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{MODEL_PATH.name} not found. Put your trained model file next to prediction.py "
                "(or run `python train_model.py` with WineQT.csv present)."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_quality(values: dict) -> dict:
    """
    values: {feature name: number} for every feature in FEATURES.
    Returns the predicted label and the probability of each class.
    """
    missing = [f for f in FEATURES if f not in values]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    model = load_model()
    row = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)

    pred = int(model.predict(row)[0])
    proba = model.predict_proba(row)[0]

    return {
        "class_id": pred,
        "label": LABELS[pred],
        "probabilities": {LABELS[int(c)]: float(p) for c, p in zip(model.classes_, proba)},
    }
