import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_VERSION, app
from app.preprocessing import RAW_FEATURES
from app.monitoring_store import get_database_path

import json
import sqlite3
from contextlib import closing

import logging
from threading import Event

import app.main as api_module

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


def test_monitoring_database_uses_isolated_path(isolated_monitoring_db):
    assert get_database_path() == isolated_monitoring_db


def test_predict_endpoint_records_transaction(
    valid_transaction,
    isolated_monitoring_db,
):
    response = client.post(
        "/predict",
        json=valid_transaction,
    )

    assert response.status_code == 200
    result = response.json()

    assert isolated_monitoring_db.is_file()

    with closing(sqlite3.connect(isolated_monitoring_db)) as connection:
        connection.row_factory = sqlite3.Row
        saved_events = connection.execute(
            "SELECT * FROM prediction_events ORDER BY id"
        ).fetchall()

    assert len(saved_events) == 1

    event = saved_events[0]

    assert json.loads(event["features_json"]) == valid_transaction
    assert event["source"] == "realtime"
    assert event["prediction"] == result["prediction"]
    assert event["fraud_probability"] == result["fraud_probability"]
    assert event["model_version"] == MODEL_VERSION


@pytest.mark.parametrize("batch_size", [1, 3])
def test_batch_endpoint_records_transactions(
    batch_size,
    valid_transaction,
    isolated_monitoring_db,
):
    transactions = []

    for index in range(batch_size):
        transaction = valid_transaction.copy()
        transaction["Amount"] = 10.0 * (index + 1)
        transactions.append(transaction)

    response = client.post(
        "/predict/batch",
        json=transactions,
    )

    assert response.status_code == 200

    result = response.json()
    assert result["total_transactions"] == batch_size
    assert len(result["predictions"]) == batch_size

    assert isolated_monitoring_db.is_file()

    with closing(sqlite3.connect(isolated_monitoring_db)) as connection:
        connection.row_factory = sqlite3.Row
        saved_events = connection.execute(
            "SELECT * FROM prediction_events ORDER BY id"
        ).fetchall()

    assert len(saved_events) == batch_size

    for event, transaction, prediction in zip(
        saved_events, transactions, result["predictions"]
    ):
        assert json.loads(event["features_json"]) == transaction
        assert event["source"] == "batch"
        assert event["prediction"] == prediction["prediction"]
        assert event["fraud_probability"] == prediction["fraud_probability"]
        assert event["model_version"] == MODEL_VERSION


@pytest.mark.parametrize("endpoint", ["/predict", "/predict/batch"])
def test_prediction_survives_monitoring_failure(
    endpoint,
    valid_transaction,
    monkeypatch,
    caplog,
):
    if endpoint == "/predict/batch":
        payload = [valid_transaction]
    else:
        payload = valid_transaction

    failure_flag = Event()
    monkeypatch.setattr(
        api_module,
        "MONITORING_LOGGING_FAILED",
        failure_flag,
    )

    baseline = client.post(endpoint, json=payload)
    assert baseline.status_code == 200
    assert not failure_flag.is_set()

    def fail_to_save(**_kwargs):
        raise sqlite3.OperationalError("Simulasi kegagalan SQLite")

    monkeypatch.setattr(
        api_module,
        "save_prediction_events",
        fail_to_save,
    )

    with caplog.at_level(logging.ERROR, logger=api_module.__name__):
        response = client.post(endpoint, json=payload)

    assert response.status_code == 200
    assert failure_flag.is_set()
    assert "Pencatatan monitoring gagal" in caplog.text

    expected = baseline.json()
    actual = response.json()

    if endpoint == "/predict/batch":
        assert actual["total_transactions"] == 1
        assert len(actual["predictions"]) == 1
        expected = expected["predictions"][0]
        actual = actual["predictions"][0]

    assert actual["prediction"] == expected["prediction"]
    assert actual["label"] == expected["label"]
    assert actual["fraud_probability"] == pytest.approx(
        expected["fraud_probability"]
    )
