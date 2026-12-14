# Membaca konfigurasi environment
import os
# Mengakses database sqlite3
import sqlite3
# Mengelola lokasi gile
from pathlib import Path
import json
from datetime import datetime, timezone

from contextlib import closing

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DB_PATH = (
    PROJECT_ROOT / "data" / "monitoring" / "transactions.db"
)


def get_database_path() -> Path:
    configured_path = os.getenv("MONITORING_DB_PATH")

    if configured_path:
        return Path(configured_path).expanduser().resolve()

    return DEFAULT_DB_PATH


def initialize_database() -> None:
    db_path = get_database_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                received_at TEXT NOT NULL,
                source TEXT NOT NULL
                    CHECK (source IN ('realtime', 'batch')),
                features_json TEXT NOT NULL,
                prediction INTEGER NOT NULL
                    CHECK (prediction IN (0, 1)),
                fraud_probability REAL NOT NULL
                    CHECK (
                        fraud_probability >= 0
                        AND fraud_probability <= 1
                    ),
                model_version TEXT NOT NULL
            )
            """
        )
        connection.commit()


def save_prediction_events(
    transactions: list[dict],
    prediction_results: list[dict],
    source: str,
    model_version: str,
) -> int:
    if len(transactions) != len(prediction_results):
        raise ValueError("Jumlah transaksi dan hasil prediksi harus sama.")

    if source not in ("realtime", "batch"):
        raise ValueError("Source harus realtime atau batch.")

    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("Model version tidak boleh kosong.")

    if not transactions:
        return 0

    received_at = datetime.now(timezone.utc).isoformat()

    rows = [
        (
            received_at,
            source,
            json.dumps(transaction, allow_nan=False),
            result["prediction"],
            result["fraud_probability"],
            model_version,
        )
        for transaction, result in zip(transactions, prediction_results)
    ]

    initialize_database()

    with closing(sqlite3.connect(get_database_path())) as connection:
        with connection:
            connection.executemany(
                """
                INSERT INTO prediction_events (
                    received_at, source, features_json,
                    prediction, fraud_probability, model_version
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    return len(rows)


def load_recent_prediction_events(
    model_version: str,
    limit: int,
) -> list[dict]:
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("Model version tidak boleh kosong.")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit harus berupa bilangan bulat positif.")

    db_path = get_database_path()

    if not db_path.exists():
        return []

    db_uri = db_path.as_uri() + "?mode=ro"

    with closing(sqlite3.connect(db_uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            """
            SELECT id, received_at, source, features_json,
                   prediction, fraud_probability, model_version
            FROM prediction_events
            WHERE model_version = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (model_version, limit),
        ).fetchall()

    events = []

    for row in reversed(rows):
        event = dict(row)
        event["features"] = json.loads(event.pop("features_json"))
        events.append(event)

    return events
