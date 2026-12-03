# 🍷 Wine Quality Prediction

A machine learning web app that predicts whether a red wine is **Low**, **Medium** or **High** quality from its chemical properties.

**Author:** Harshwardhan V. Chavan

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Frontend (Streamlit web interface) |
| `prediction.py` | Backend (loads the model and makes predictions) |
| `model.pkl` | Trained Random Forest model |
| `train_model.py` | Script that re-trains and re-creates `model.pkl` from `WineQT.csv` |
| `training.ipynb` | Original notebook: EDA, outlier treatment, model comparison, tuning |
| `requirements.txt` | Python dependencies |

## About the model

- **Dataset:** WineQT (1,143 red wines, 11 chemical features)
- **Target:** quality grouped into 3 classes: Low (≤ 5), Medium (6), High (≥ 7)
- **Preprocessing:** IQR-based outlier clipping
- **Models compared:** Logistic Regression, KNN, Decision Tree, Random Forest, SVM, Gradient Boosting
- **Final model:** Random Forest, about **71% accuracy** on the held-out test set

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Deploy for free (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app**.
3. Choose this repo, branch `main`, main file `app.py`, then **Deploy**.

## Notes

The model was trained with a specific scikit-learn version. If you see a version warning or error when loading `model.pkl`, run `python train_model.py` (needs `WineQT.csv`) to rebuild it with your installed version.
