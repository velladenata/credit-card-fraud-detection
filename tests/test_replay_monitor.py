"""Uji keputusan retry dengan objek sederhana agar CI API tidak memerlukan Evidently."""
from types import SimpleNamespace

import pytest

from monitoring.replay_monitor import next_action, report_index


def index(session, source, reports):
    workspace = SimpleNamespace(
        list_runs=lambda project: list(range(len(reports))),
        get_run=lambda project, i: reports[i],
    )
    return report_index(workspace, "test", session, source, {"1": "hash"})


def report():
    return SimpleNamespace(
        name="incoming_batch_001",
        metadata=dict(source_id="s1", replay_id="demo_001", batch_id="1", log_sha256="hash"),
    )


def test_pending_report_before_next_batch(tmp_path):
    session = tmp_path / "demo_001"
    assert next_action(1, index(session, "s1", []), 56746, 5000) == ("MONITOR", 1)
    done = index(session, "s1", [report()])
    assert next_action(1, done, 56746, 5000) == ("READY", 2)
    assert next_action(1, done, 5000, 5000) == ("DONE", None)


def test_source_session_and_duplicates(tmp_path):
    session = tmp_path / "demo_001"
    with pytest.raises(ValueError, match="Identitas"):
        index(session, "s2", [report()])
    with pytest.raises(ValueError, match="Identitas"):
        index(tmp_path / "demo_002", "s1", [report()])
    with pytest.raises(ValueError, match="terduplikasi"):
        index(session, "s1", [report(), report()])


def test_no_inference_in_monitoring_mode(tmp_path):
    import pandas as pd
    from app.preprocessing import RAW_FEATURES
    from monitoring.replay_session import prepare_session
    from scripts.save_replay import save_batch

    session = prepare_session("demo_001", tmp_path)
    pool = pd.DataFrame(0.0, index=range(5), columns=RAW_FEATURES)
    with pytest.raises(ValueError, match="hanya membaca"):
        save_batch(session, "a" * 64, pool, 1, client=None)
    assert not list(session.rglob("*.csv"))
