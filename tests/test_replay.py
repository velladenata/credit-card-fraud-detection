"""Tes cepat tanpa CSV asli atau server eksternal."""
import hashlib

import httpx
import pandas as pd
import pytest

from app.preprocessing import MODEL_FEATURES, RAW_FEATURES
from scripts.simulate_transactions import load_pool, predict_batch, prepare_batch


def test_replay_stable_time_and_offset(tmp_path):
    path = tmp_path / "sample.csv"
    data = pd.DataFrame(0.0, index=range(10), columns=MODEL_FEATURES)
    data["Time"] = [9, 1, 2, 3, 4, 5, 9, 6, 7, 8]
    data["Amount"] = [20, 0, 0, 0, 0, 0, 10, 0, 0, 0]
    data["Class"] = [1] + [0] * 9
    data.to_csv(path, index=False)
    source, split, pool = load_pool(path)
    assert source == hashlib.sha256(path.read_bytes()).hexdigest()
    assert split == 8 and pool["Amount"].tolist() == [20, 10]
    batch = prepare_batch(pool, source)
    assert batch.transaction_id.tolist() == [source + ":0", source + ":1"]
    assert "Class" not in batch.columns


def test_last_batch_continues_offsets():
    pool = pd.DataFrame(0.0, index=range(5002), columns=RAW_FEATURES)
    batch = prepare_batch(pool, "a" * 64, batch_id=2)
    assert batch.pool_offset.tolist() == [5000, 5001]


class FakeAPI:
    def __init__(self, second_version):
        self.versions = ["sha256:" + "a" * 64, second_version]
        self.sizes = []

    def post(self, path, json):
        assert path == "/predict/batch"
        assert all(list(row) == RAW_FEATURES for row in json)
        version = self.versions[len(self.sizes)]
        self.sizes.append(len(json))
        item = {"label": "Not Fraud", "prediction": 0, "fraud_probability": 0.02}
        return httpx.Response(
            200, request=httpx.Request("POST", "http://test/predict/batch"),
            headers={"X-Model-Version": version} if version else {},
            json={"total_transactions": len(json), "predictions": [item] * len(json)},
        )


def test_split_requests_and_contract():
    pool = pd.DataFrame(0.0, index=range(501), columns=RAW_FEATURES)
    client = FakeAPI("sha256:" + "a" * 64)
    result = predict_batch(prepare_batch(pool, "b" * 64), client)
    assert client.sizes == [500, 1]
    assert result.shape == (501, 42)
    assert "Class" not in result and result.transaction_id.is_unique


@pytest.mark.parametrize("invalid", [None, "v1", "sha256:" + "c" * 64])
def test_stop_on_invalid_or_changed_version(invalid):
    pool = pd.DataFrame(0.0, index=range(501), columns=RAW_FEATURES)
    with pytest.raises(ValueError, match="X-Model-Version|Versi model"):
        predict_batch(prepare_batch(pool, "b" * 64), FakeAPI(invalid))
