import pandas as pd
import numpy as np
import joblib

from prefect import flow, task
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

@task(name="Data Loading")
def load_data():
    print("Loading employee dataset...")
    df = pd.read_csv("data/set2_employee_attrition.csv")
    print("Dataset shape:", df.shape)
    return df

@task(name="Data Preprocessing")
def preprocess_data(df):
    print("Preprocessing dataset...")

    X = df.drop(columns=["attrition"])
    y = df["attrition"].str.lower().map({"no": 0, "yes": 1})

    numeric_cols = X.select_dtypes(include=np.number).columns
    categorical_cols = X.select_dtypes(exclude=np.number).columns

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return preprocessor, X_train, X_test, y_train, y_test

@task(name="Model Training")
def train_models(preprocessor, X_train, y_train):
    print("Training classification models...")

    classifiers = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        )
    }

    trained_models = {}

    for name, classifier in classifiers.items():
        model = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", classifier)
        ])

        model.fit(X_train, y_train)
        trained_models[name] = model
        print(name, "training completed")

    return trained_models

@task(name="Model Evaluation")
def evaluate_models(trained_models, X_test, y_test):
    print("\nEvaluating models...")

    results = []

    for name, model in trained_models.items():
        predictions = model.predict(X_test)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0)
        }

        results.append(metrics)
        print(metrics)

    results_df = pd.DataFrame(results)
    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    best_name = results_df.sort_values(
        by=["F1-score", "Recall"], ascending=False
    ).iloc[0]["Model"]

    joblib.dump(trained_models[best_name], "models/best_model.pkl")
    print("\nSelected model:", best_name)
    print("Saved to models/best_model.pkl")

    return results_df

@flow(name="Employee Attrition MLOps Pipeline")
def employee_attrition_pipeline():
    df = load_data()

    preprocessor, X_train, X_test, y_train, y_test = preprocess_data(df)

    trained_models = train_models(preprocessor, X_train, y_train)

    results = evaluate_models(trained_models, X_test, y_test)

    return results

if __name__ == "__main__":
    employee_attrition_pipeline()
