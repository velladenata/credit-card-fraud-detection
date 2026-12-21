import json
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, MODEL_PATH
from app.preprocessing import RAW_FEATURES, preprocess_transaction
from monitoring.replay_session import prepare_session
from scripts.evaluate_replay import process
from scripts.save_replay import digest, load_pool, save_batch


@pytest.fixture
def completed(tmp_path):
    session = prepare_session("demo_001", tmp_path)
    dataset = tmp_path / "sample.csv"
    raw = pd.DataFrame(np.random.default_rng(41).normal(size=(100, 30)), columns=RAW_FEATURES)
    raw["Time"] = np.arange(100) // 2
    raw["Amount"] = np.arange(100)
    df = preprocess_transaction(raw)
    df["Class"] = np.arange(100) % 2
    df.to_csv(dataset, index=False)
    source, _, pool = load_pool(dataset)
    with TestClient(app) as client:
        save_batch(session, source, pool, 1, client)
    project = str(uuid4())
    (session / "evidently_project_id.txt").write_text(project)
    folder = session / "evidently_workspace" / project / "snapshots"
    folder.mkdir(parents=True)
    meta = dict(replay_id=session.name, source_id=source, batch_id="1",
                log_sha256=digest(session / "incoming/logs/inference_001.csv"))
    report = folder / "one.json"
    report.write_text(json.dumps(dict(name="incoming_batch_001", metadata=meta)))
    return session, dataset, report


def snapshot(session):
    return {p: digest(p) for p in session.rglob("*") if p.is_file()}


def test_preview_no_writes(completed, capsys):
    session, dataset, _ = completed
    before = snapshot(session)
    process(session, dataset, MODEL_PATH)
    assert "PREVIEW" in capsys.readouterr().out
    assert snapshot(session) == before


def test_wait_for_report(completed, capsys):
    session, dataset, report = completed
    report.unlink()
    assert process(session, dataset, MODEL_PATH, True) is None
    assert "WAIT" in capsys.readouterr().out
    assert not (session / "retraining").exists()


def test_reject_bad_report(completed):
    session, dataset, report = completed
    body = json.loads(report.read_text())
    body["metadata"]["log_sha256"] = "wrong"
    report.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="Identitas"):
        process(session, dataset, MODEL_PATH, True)


def test_protect_existing_labels(completed):
    session, dataset, _ = completed
    other = session / "labels" / "other.csv"
    other.write_text("keep")
    with pytest.raises(ValueError, match="CSV label lain"):
        process(session, dataset, MODEL_PATH, True)
    assert other.read_text() == "keep"


def test_one_worker_and_no_second_fit(completed, monkeypatch):
    session, dataset, _ = completed
    first = process(session, dataset, MODEL_PATH, True)
    assert first["decisions"][0]["decision"] == "hold"
    assert first["promotion_status"] == "not_promoted"
    metadata = json.loads((session / "retraining/artifacts/candidate_metadata.json").read_text())
    assert metadata["hyperparameters"]["n_jobs"] == 1
    before = snapshot(session)
    monkeypatch.setattr("retraining.run_retraining._fit_prepared_candidate",
                        lambda *args: pytest.fail("unexpected retraining"))
    process(session, dataset, MODEL_PATH, True)
    assert snapshot(session) == before
