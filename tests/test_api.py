import pytest
from fastapi.testclient import TestClient
import hashlib

from app.main import MODEL_PATH, app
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


def test_predict_endpoint(valid_transaction, tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DATA_DIR", str(tmp_path))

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


def test_batch_model_version(valid_transaction):

    response = client.post(
        "/predict/batch",
        json=[valid_transaction, valid_transaction],
    )

    assert response.status_code == 200
    expected = "sha256:" + hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert response.headers["X-Model-Version"] == expected

    body = response.json()

    assert body["total_transactions"] == 2
    assert len(body["predictions"]) == 2
