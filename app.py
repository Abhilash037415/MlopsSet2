from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Employee Attrition Prediction API")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.pkl"

model = joblib.load(MODEL_PATH)

FEATURES = [
    "age",
    "monthly_salary",
    "years_at_company",
    "overtime",
    "job_satisfaction",
    "commute_distance_km",
    "department"
]


class Employee(BaseModel):
    age: int
    monthly_salary: float
    years_at_company: float
    overtime: str
    job_satisfaction: int
    commute_distance_km: float
    department: str


@app.get("/")
def home():
    return {"message": "Employee Attrition Prediction API is running"}


@app.post("/predict")
def predict_attrition(employee: Employee):
    input_data = pd.DataFrame(
        [employee.model_dump()],
        columns=FEATURES
    )

    prediction = int(model.predict(input_data)[0])

    result = "Yes" if prediction == 1 else "No"

    response = {
        "attrition_prediction": result
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        response["attrition_probability"] = round(
            float(probabilities[1]), 4
        )

    return response
