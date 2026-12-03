"""Frontend: Streamlit web interface for the Wine Quality Predictor."""

import pandas as pd
import streamlit as st

from prediction import FEATURES, predict_quality

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="centered")

st.title("🍷 Wine Quality Predictor")
st.write(
    "Enter the chemical properties of a red wine and the model will classify its quality "
    "as **Low**, **Medium** or **High**."
)

# (min, max, default, step) for each input, based on the WineQT dataset
INPUTS = {
    "fixed acidity":        (4.0, 16.0, 7.9, 0.1),
    "volatile acidity":     (0.10, 1.60, 0.52, 0.01),
    "citric acid":          (0.00, 1.00, 0.25, 0.01),
    "residual sugar":       (0.5, 16.0, 2.2, 0.1),
    "chlorides":            (0.010, 0.620, 0.079, 0.001),
    "free sulfur dioxide":  (1.0, 70.0, 13.0, 1.0),
    "total sulfur dioxide": (5.0, 290.0, 37.0, 1.0),
    "density":              (0.9900, 1.0050, 0.9967, 0.0001),
    "pH":                   (2.70, 4.10, 3.31, 0.01),
    "sulphates":            (0.30, 2.00, 0.62, 0.01),
    "alcohol":              (8.0, 15.0, 10.2, 0.1),
}

values = {}
left, right = st.columns(2)
for i, name in enumerate(FEATURES):
    lo, hi, default, step = INPUTS[name]
    col = left if i % 2 == 0 else right
    fmt = "%.4f" if step < 0.001 else ("%.3f" if step < 0.01 else "%.2f" if step < 0.1 else "%.1f")
    values[name] = col.number_input(
        name.title(), min_value=lo, max_value=hi, value=default, step=step, format=fmt
    )

if st.button("Predict Quality", type="primary", use_container_width=True):
    try:
        result = predict_quality(values)
    except FileNotFoundError as e:
        st.error(str(e))
    else:
        label = result["label"]
        if result["class_id"] == 2:
            st.success(f"Predicted quality: **{label}** 🎉")
        elif result["class_id"] == 1:
            st.info(f"Predicted quality: **{label}**")
        else:
            st.warning(f"Predicted quality: **{label}**")

        st.subheader("Model confidence")
        probs = pd.Series(result["probabilities"], name="Probability")
        st.bar_chart(probs)
        st.caption(
            "Low = quality ≤ 5, Medium = quality 6, High = quality ≥ 7 "
            "(Random Forest, ~71% test accuracy)."
        )
