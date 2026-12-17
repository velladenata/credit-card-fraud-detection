"""Tes penyimpanan replay di tmp_path, tanpa menggunakan dataset pengguna."""
import json

import httpx
import pandas as pd
import pytest

from app.preprocessing import RAW_FEATURES
from monitoring.replay_session import prepare_session
from scripts import save_replay as replay


class FakeAPI:
    def __init__(self, change_version=False):
        self.calls = 0
        self.change = change_version

    def post(self, path, json):
        self.calls += 1
        version = "b" if self.change and self.calls > 1 else "a"
        item = {"prediction": 0, "label": "Not Fraud", "fraud_probability": 0.1}
        return httpx.Response(
            200, request=httpx.Request("POST", "http://test" + path),
            headers={"X-Model-Version": "sha256:" + version * 64},
            json={"total_transactions": len(json), "predictions": [item] * len(json)},
        )


SOURCE = "1" * 64


@pytest.fixture
def demo(tmp_path):
    pool = pd.DataFrame(0.0, index=range(501), columns=RAW_FEATURES)
    pool["Amount"] = [n / 3 for n in range(len(pool))]
    return prepare_session("demo_001", tmp_path), pool, FakeAPI()


def test_retry_same_batch_and_new_session(demo, tmp_path):
    session, pool, api = demo
    replay.save_batch(session, SOURCE, pool, 1, api)
    log, features = replay.batch_paths(session, 1)
    state = session / "checkpoints/state.json"
    before = [p.read_bytes() for p in (log, features, state)]
    replay.save_batch(session, SOURCE, pool, 1, api)
    assert api.calls == 2
    assert before == [p.read_bytes() for p in (log, features, state)]
    assert pd.read_csv(log).shape == (501, 42)
    assert pd.read_csv(features).shape == (501, 33)
    assert json.loads(state.read_text())["next_offset"] == 501
    other = prepare_session("demo_002", tmp_path)
    replay.save_batch(other, SOURCE, pool, 1, api)
    assert api.calls == 4


def test_recover_after_log_before_features(demo, monkeypatch):
    session, pool, api = demo
    log, features = replay.batch_paths(session, 1)
    original = replay.atomic_write

    def interrupt(path, write):
        if path == features:
            raise OSError("simulasi berhenti")
        original(path, write)

    with monkeypatch.context() as patch:
        patch.setattr(replay, "atomic_write", interrupt)
        with pytest.raises(OSError, match="simulasi"):
            replay.save_batch(session, SOURCE, pool, 1, api)
    assert log.exists() and not features.exists()
    assert not (session / "checkpoints/state.json").exists()
    replay.save_batch(session, SOURCE, pool, 1, api)
    assert api.calls == 2 and features.exists()


def test_source_change_or_skip_rejected(demo):
    session, pool, api = demo
    with pytest.raises(ValueError, match="melompati"):
        replay.save_batch(session, SOURCE, pool, 2, api)
    replay.save_batch(session, SOURCE, pool, 1, api)
    with pytest.raises(ValueError, match="Dataset berubah"):
        replay.save_batch(session, "2" * 64, pool, 1, api)
    assert api.calls == 2


def test_no_partial_log_when_version_changes(demo):
    session, pool, _ = demo
    with pytest.raises(ValueError, match="Versi model"):
        replay.save_batch(session, SOURCE, pool, 1, FakeAPI(change_version=True))
    assert not list(session.rglob("*.csv"))
    assert not (session / "checkpoints/state.json").exists()


def test_next_batch_and_last_offset(demo):
    session, _, api = demo
    pool = pd.DataFrame(0.0, index=range(5002), columns=RAW_FEATURES)
    for number in [1, 2, 1, 3]:
        replay.save_batch(session, SOURCE, pool, number, api)
    state = json.loads((session / "checkpoints/state.json").read_text())
    assert state["last_batch_id"] == 2 and state["next_offset"] == 5002
    assert api.calls == 11
    second = pd.read_csv(replay.batch_paths(session, 2)[0])
    assert second.pool_offset.tolist() == [5000, 5001]


def test_changed_log_blocks_retry(demo):
    session, pool, api = demo
    replay.save_batch(session, SOURCE, pool, 1, api)
    replay.batch_paths(session, 1)[0].write_text("rusak")
    with pytest.raises(ValueError, match="hilang atau berubah"):
        replay.save_batch(session, SOURCE, pool, 1, api)
    assert api.calls == 2
