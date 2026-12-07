import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("data/set2_employee_attrition.csv")

X = df.drop(columns=["attrition"])
y = df["attrition"].str.lower().map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

mlflow.set_experiment("Employee Attrition Prediction")

models = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl"
}

for name, path in models.items():
    model = joblib.load(path)
    predictions = model.predict(X_test)

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_params(model.named_steps["classifier"].get_params())

        mlflow.log_metrics({
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0)
        })

        mlflow.log_text(
            str(confusion_matrix(y_test, predictions)),
            "confusion_matrix.txt"
        )

        mlflow.sklearn.log_model(
    model,
    name="model",
    serialization_format="cloudpickle"
)

        print(f"Logged {name} to MLflow")

print("\nMLflow experiments completed!")
