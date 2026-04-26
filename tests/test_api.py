from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Churn Prediction API is running"


def test_predict():
    response = client.post(
        "/predict",
        json={
            "monthly_usage_hours": 50,
            "support_calls": 4,
            "monthly_bill": 80
        }
    )

    assert response.status_code == 200
    assert "churn_prediction" in response.json()