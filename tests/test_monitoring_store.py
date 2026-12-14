import sqlite3
from contextlib import closing

from app.monitoring_store import (
    initialize_database,
    load_recent_prediction_events,
    save_prediction_events,
)
import json
from datetime import datetime, timedelta
import pytest


def test_initialize_database_creates_expected_columns(tmp_path, monkeypatch):
    db_path = tmp_path / "monitoring" / "transactions.db"
    monkeypatch.setenv("MONITORING_DB_PATH", str(db_path))

    initialize_database()

    assert db_path.is_file()

    with closing(sqlite3.connect(db_path)) as connection:
        columns = connection.execute(
            "PRAGMA table_info(prediction_events)"
        ).fetchall()

    column_names = [column[1] for column in columns]

    assert column_names == [
        "id",
        "received_at",
        "source",
        "features_json",
        "prediction",
        "fraud_probability",
        "model_version",
    ]


def test_initialize_database_preserves_existing_events(tmp_path, monkeypatch):
    db_path = tmp_path / "transactions.db"
    monkeypatch.setenv("MONITORING_DB_PATH", str(db_path))

    initialize_database()

    features = {"Time": 0.0, "Amount": 100.0}
    features.update({f"V{i}": 0.0 for i in range(1, 29)})

    sample_event = (
        "2026-01-01T00:00:00+00:00",
        "realtime",
        json.dumps(features),
        0,
        0.02,
        "test-model",
    )

    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute(
            """
            INSERT INTO prediction_events (
                received_at, source, features_json,
                prediction, fraud_probability, model_version
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            sample_event,
        )
        connection.commit()

    initialize_database()

    with closing(sqlite3.connect(db_path)) as connection:
        saved_events = connection.execute(
            """
            SELECT received_at, source, features_json,
            prediction, fraud_probability, model_version
            FROM prediction_events
            """
        ).fetchall()

    assert saved_events == [sample_event]


def test_save_prediction_events_stores_one_transaction(tmp_path, monkeypatch):
    db_path = tmp_path / "monitoring" / "transactions.db"
    monkeypatch.setenv("MONITORING_DB_PATH", str(db_path))

    features = {"Time": 0.0, "Amount": 100.0}
    features.update({f"V{i}": 0.0 for i in range(1, 29)})

    prediction_result = {
        "prediction": 0,
        "label": "Not Fraud",
        "fraud_probability": 0.02,
    }

    saved_count = save_prediction_events(
        transactions=[features],
        prediction_results=[prediction_result],
        source="realtime",
        model_version="test-model",
    )

    assert saved_count == 1

    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        saved_events = connection.execute(
            "SELECT * FROM prediction_events"
        ).fetchall()

    assert len(saved_events) == 1

    event = saved_events[0]

    assert json.loads(event["features_json"]) == features
    assert event["source"] == "realtime"
    assert event["prediction"] == prediction_result["prediction"]
    assert event["fraud_probability"] == prediction_result["fraud_probability"]
    assert event["model_version"] == "test-model"

    recorded_at = datetime.fromisoformat(event["received_at"])
    assert recorded_at.utcoffset() == timedelta(0)


def test_save_prediction_events_stores_batch_transactions(tmp_path, monkeypatch):
    db_path = tmp_path / "transactions.db"
    monkeypatch.setenv("MONITORING_DB_PATH", str(db_path))

    transactions = []

    for amount in [10.0, 20.0, 30.0]:
        features = {"Time": 0.0, "Amount": amount}
        features.update({f"V{i}": 0.0 for i in range(1, 29)})
        transactions.append(features)

    prediction_results = [
        {"prediction": 0, "fraud_probability": 0.02},
        {"prediction": 1, "fraud_probability": 0.91},
        {"prediction": 1, "fraud_probability": 0.83},
    ]

    saved_count = save_prediction_events(
        transactions=transactions,
        prediction_results=prediction_results,
        source="batch",
        model_version="test-model",
    )

    assert saved_count == 3

    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        saved_events = connection.execute(
            "SELECT * FROM prediction_events ORDER BY id"
        ).fetchall()

    assert len(saved_events) == 3

    for event, transaction, result in zip(
        saved_events, transactions, prediction_results
    ):
        assert json.loads(event["features_json"]) == transaction
        assert event["prediction"] == result["prediction"]
        assert event["fraud_probability"] == result["fraud_probability"]
        assert event["source"] == "batch"
        assert event["model_version"] == "test-model"


def test_save_prediction_events_rolls_back_failed_batch(tmp_path, monkeypatch):
    db_path = tmp_path / "transactions.db"
    monkeypatch.setenv("MONITORING_DB_PATH", str(db_path))

    transactions = []

    for amount in [10.0, 20.0]:
        features = {"Time": 0.0, "Amount": amount}
        features.update({f"V{i}": 0.0 for i in range(1, 29)})
        transactions.append(features)

    prediction_results = [
        {"prediction": 0, "fraud_probability": 0.02},
        {"prediction": 1, "fraud_probability": 1.5},
    ]

    with pytest.raises(
        sqlite3.IntegrityError,
        match="CHECK constraint failed",
    ):
        save_prediction_events(
            transactions=transactions,
            prediction_results=prediction_results,
            source="batch",
            model_version="test-model",
        )

    with closing(sqlite3.connect(db_path)) as connection:
        event_count = connection.execute(
            "SELECT COUNT(*) FROM prediction_events"
        ).fetchone()[0]

    assert event_count == 0


def test_load_recent_events_returns_empty_when_database_missing(
    isolated_monitoring_db,
):
    assert not isolated_monitoring_db.exists()

    events = load_recent_prediction_events(
        model_version="test-model",
        limit=10,
    )

    assert events == []
    assert not isolated_monitoring_db.exists()


@pytest.mark.parametrize(
    "target_version, limit, expected_amounts",
    [
        ("model-a", 1, [30.0]),
        ("model-a", 2, [20.0, 30.0]),
        ("model-a", 10, [10.0, 20.0, 30.0]),
        ("model-b", 10, [999.0]),
        ("model-c", 10, []),
    ],
)
def test_load_recent_events_filters_and_limits(
    target_version,
    limit,
    expected_amounts,
    isolated_monitoring_db,
):
    template = {"Time": 0.0, "Amount": 0.0}
    template.update({f"V{i}": 0.0 for i in range(1, 29)})

    for amount, version in [
        (10.0, "model-a"),
        (20.0, "model-a"),
        (999.0, "model-b"),
        (30.0, "model-a"),
    ]:
        features = template.copy()
        features["Amount"] = amount

        save_prediction_events(
            transactions=[features],
            prediction_results=[
                {"prediction": 0, "fraud_probability": 0.02}
            ],
            source="realtime",
            model_version=version,
        )

    assert isolated_monitoring_db.is_file()

    events = load_recent_prediction_events(
        model_version=target_version,
        limit=limit,
    )

    assert len(events) == len(expected_amounts)

    for event, amount in zip(events, expected_amounts):
        expected_features = template.copy()
        expected_features["Amount"] = amount

        assert event["features"] == expected_features
        assert event["model_version"] == target_version
        assert event["source"] == "realtime"
        assert event["prediction"] == 0
        assert event["fraud_probability"] == 0.02
        assert "features_json" not in event
