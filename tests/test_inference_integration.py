"""Uji dengan log sementara, tanpa mengirim transaksi ke server atau DVC."""

import csv
import hashlib

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import batch_inference as offline
from app.main import MODEL_PATH, app
from app.preprocessing import RAW_FEATURES
from app.transaction_log import LOG_COLUMNS, realtime_path


@pytest.fixture
def demo(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_DATA_DIR", str(tmp_path))
    with TestClient(app) as client:
        yield client, {k: 0.0 for k in RAW_FEATURES}


def test_realtime_log_and_batch_are_separate(demo):
    client, raw = demo
    response = client.post("/predict", json=raw)
    assert response.status_code == 200
    version = "sha256:" + hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    assert response.headers["X-Model-Version"] == version
    body = response.json()
    assert body["inference_time_ms"] >= 0
    with realtime_path().open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert list(rows[0]) == LOG_COLUMNS
    assert rows[0]["model_version"] == version
    assert int(rows[0]["prediction"]) == body["prediction"]
    assert rows[0]["label"] == body["label"]

    before = realtime_path().read_bytes()
    batch = client.post("/predict/batch", json=[raw, raw])
    assert batch.status_code == 200
    assert batch.headers["X-Model-Version"] == version
    assert batch.json()["total_transactions"] == 2
    assert "inference_time_ms" not in batch.json()["predictions"][0]
    assert realtime_path().read_bytes() == before


def test_invalid_transaction_is_not_logged(demo):
    client, raw = demo
    assert client.post("/predict", json={**raw, "Amount": -1}).status_code == 400
    assert not realtime_path().exists()


def test_rescore_recovery_and_partial_batch(demo, tmp_path, monkeypatch):
    client, raw = demo
    assert client.post("/predict", json=raw).status_code == 200
    row = pd.read_csv(realtime_path(), dtype=str).iloc[0].to_dict()
    # Sumber sintetis saja. Pertahankan kolom prediksi lama saat rescoring.
    row["model_version"] = "sha256:" + "a" * 64
    rows = pd.DataFrame([row] * 1250)
    rows["Time"] = range(len(rows))
    rows.to_csv(realtime_path(), index=False)
    output = tmp_path / "monitoring" / "batch_predictions.csv"
    state = output.with_name("last_processed_rows.txt")

    def interrupt(*args):
        raise OSError("simulasi proses terhenti")

    with monkeypatch.context() as patch:
        patch.setattr(offline, "save_position", interrupt)
        with pytest.raises(OSError, match="simulasi"):
            offline.rescore()
    assert output.is_file() and not state.exists()
    assert offline.rescore() == 0
    assert state.read_text() == "1000"
    assert len(pd.read_csv(output)) == 1000
    assert offline.rescore(partial=True) == 250
    assert offline.rescore(partial=True) == 0
    result = pd.read_csv(output)
    assert result.shape == (1250, 44)
    assert result["Time"].is_unique
    assert result["model_version"].eq(row["model_version"]).all()
    assert result["batch_model"].eq("sha256:" + hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()).all()
    assert state.read_text() == "1250"


def test_rescore_refuses_changed_history(demo, tmp_path):
    client, raw = demo
    assert client.post("/predict", json=raw).status_code == 200
    assert offline.rescore(partial=True) == 1
    output = tmp_path / "monitoring" / "batch_predictions.csv"
    before = output.read_bytes()
    row = pd.read_csv(realtime_path(), dtype=str)
    row["Amount"] = "150"
    row.to_csv(realtime_path(), index=False)
    with pytest.raises(ValueError, match="Riwayat berubah"):
        offline.rescore(partial=True)
    assert output.read_bytes() == before
