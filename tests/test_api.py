import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing import RAW_FEATURES

client = TestClient(app)

@pytest.fixture
def valid_transaction():
    return {
        feature: 0.0 for feature in RAW_FEATURES
    }

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
    "status": "ok",
    "model": "Random Forest",
    }

def test_predict_endpoint(valid_transaction):
    response = client.post(
        "/predict",
        json=valid_transaction
    )

    assert response.status_code == 200

    result = response.json()

    assert result['prediction'] in [0, 1]
    assert result['label'] in ['Not Fraud', 'Fraud']
    assert 0 <= result['fraud_probability'] <= 1

def test_predict_missing_feature(valid_transaction):
    del valid_transaction['V1']

    response = client.post(
        "/predict",
        json=valid_transaction
    )

    assert response.status_code == 422
