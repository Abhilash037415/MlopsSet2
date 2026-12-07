import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import pandas as pd

from sklearn.metrics import recall_score

from pipeline import (
    load_data,
    preprocess_data,
    train_models,
    evaluate_models
)

def test_data_loading():
    df = load_data.fn()

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (650, 8)
    assert "attrition" in df.columns


def test_preprocessing():
    df = load_data.fn()

    preprocessor, X_train, X_test, y_train, y_test = preprocess_data.fn(df)

    assert len(X_train) == 520
    assert len(X_test) == 130

    transformed = preprocessor.fit_transform(X_train)

    assert transformed.shape[0] == 520


def test_model_training():
    df = load_data.fn()

    preprocessor, X_train, X_test, y_train, y_test = preprocess_data.fn(df)

    models = train_models.fn(preprocessor, X_train, y_train)

    assert "Logistic Regression" in models
    assert "Random Forest" in models

    for model in models.values():
        predictions = model.predict(X_test)
        assert len(predictions) == len(y_test)


def test_model_performance():
    df = load_data.fn()

    preprocessor, X_train, X_test, y_train, y_test = preprocess_data.fn(df)

    models = train_models.fn(preprocessor, X_train, y_train)

    lr_predictions = models["Logistic Regression"].predict(X_test)
    recall = recall_score(y_test, lr_predictions)

    assert recall >= 0.50, "Attrition recall is below the required threshold"

    results = evaluate_models.fn(models, X_test, y_test)

    assert len(results) == 2
    assert os.path.exists("models/best_model.pkl")
