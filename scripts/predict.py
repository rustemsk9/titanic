"""
Generate predictions on the hold-out test.csv.

When preprocess_state is provided, this function applies Titanic
feature engineering and category encoding before prediction.
"""

import pandas as pd
from config import TEST_CSV
from preprocessing_feature_engineering import transform_external_titanic


def predict_test_csv(clf, preprocess_state=None):
    """
    Load Titanic test.csv and predict with *clf*.
    Returns (predictions, probabilities, mean_confidence).
    """
    try:
        df = pd.read_csv(TEST_CSV, na_values=["?", ""])
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Titanic test.csv not found at {TEST_CSV}") from exc

    # Drop target column if present.
    if "Survived" in df.columns:
        df = df.drop(columns=["Survived"])

    if preprocess_state is not None:
        df_model = transform_external_titanic(df, preprocess_state)
    else:
        df_model = df

    preds = clf.predict(df_model)
    proba = clf.predict_proba(df_model)
    mean_conf = proba.max(axis=1).mean()

    print(f"Average predicted probability (confidence) on test.csv: {mean_conf:.4f}")
    return preds, proba, mean_conf
