from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/churn_model.pkl")


@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}


@app.post("/predict")
def predict(data: dict):
    input_data = np.array([
        [
            data["monthly_usage_hours"],
            data["support_calls"],
            data["monthly_bill"]
        ]
    ])

    prediction = model.predict(input_data)[0]

    return {"churn_prediction": int(prediction)}