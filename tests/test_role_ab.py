# Exercise the same local paths as the replay runner and Role B, offline.

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, MODEL_PATH
from app.preprocessing import RAW_FEATURES, preprocess_transaction
from evaluation.evaluate_model import EXPECTED_LOG_COLUMNS, evaluate
from evaluation.load_labels import build_label_pool, load_inference_log, save_actual_labels
from monitoring.replay_session import current_session
from retraining.run_retraining import run_retraining
from retraining.session import create_replay_workspace
from scripts.save_replay import digest, load_pool, save_batch


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("REPLAY_ID", "demo_001")
    session = current_session()
    dataset = tmp_path / "synthetic.csv"
    raw = pd.DataFrame(
        np.random.default_rng(42).normal(size=(100, len(RAW_FEATURES))),
        columns=RAW_FEATURES,
    )
    raw["Time"] = np.arange(100) // 3
    raw["Amount"] = np.arange(100) + 1
    df = preprocess_transaction(raw)
    df["Class"] = np.arange(100) % 2
    df.to_csv(dataset, index=False)
    source, _, pool = load_pool(dataset)
    with TestClient(app) as client:
        save_batch(session, source, pool, 1, client)
    save_actual_labels(build_label_pool(dataset), session / "labels" / "actual.csv")
    return session, dict(
        processed_dataset_path=dataset, inference_log_paths=None,
        actual_labels_path=None, active_model_path=MODEL_PATH, replay_id=session.name,
    )


def test_replay_to_retraining(replay):
    session, args = replay
    log = session / "incoming" / "logs" / "inference_001.csv"
    checkpoint = session / "checkpoints" / "state.json"
    before = [digest(p) for p in (log, checkpoint, MODEL_PATH)]
    frame = load_inference_log(log)
    assert list(frame) == EXPECTED_LOG_COLUMNS
    labels = build_label_pool(args["processed_dataset_path"])
    assert evaluate(frame, labels)["matched_label_count"] == 20
    first = run_retraining(**args)
    assert first["holdout_prediction_count"] == 10
    assert first["holdout_label_coverage"] == 1
    assert first["promotion_status"] == "not_promoted"
    assert first["decisions"][0]["decision"] == "hold"
    assert run_retraining(**args)["execution_timestamp_utc"] == first["execution_timestamp_utc"]
    assert [digest(p) for p in (log, checkpoint, MODEL_PATH)] == before


def test_split_invalidates_cache(replay):
    _, args = replay
    run_retraining(**args)
    second = run_retraining(**args, replay_training_fraction=0.6)
    assert second["holdout_prediction_count"] == 8


def test_active_model_invalidates_cache(replay, tmp_path):
    _, args = replay
    run_retraining(**args)
    other = tmp_path / "other.joblib"
    other.write_bytes(MODEL_PATH.read_bytes() + b"changed")
    args["active_model_path"] = other
    assert run_retraining(**args)["active_model_version"] == "sha256:" + digest(other)


def test_legacy_log_layout_is_unambiguous(tmp_path):
    old = tmp_path / "demo" / "logs"
    old.mkdir(parents=True)
    (old / "inference_001.csv").touch()
    ws = create_replay_workspace(tmp_path, "demo")
    assert ws.logs == old
    new = ws.incoming / "logs"
    new.mkdir()
    (new / "inference_001.csv").touch()
    with pytest.raises(ValueError, match="Dua folder"):
        create_replay_workspace(tmp_path, "demo")
