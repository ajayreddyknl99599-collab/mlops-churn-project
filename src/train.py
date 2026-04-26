import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


data = {
    "monthly_usage_hours": [5, 20, 2, 40, 7, 35, 3, 50, 10, 45],
    "support_calls": [4, 1, 5, 0, 3, 1, 6, 0, 2, 1],
    "monthly_bill": [80, 60, 90, 55, 85, 50, 95, 45, 75, 50],
    "churn": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
}

df = pd.DataFrame(data)

X = df[["monthly_usage_hours", "support_calls", "monthly_bill"]]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(random_state=42)

with mlflow.start_run():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, "model")

    joblib.dump(model, "models/churn_model.pkl")

    print("Model trained successfully")
    print(f"Accuracy: {accuracy}")
    print("Model saved to models/churn_model.pkl")