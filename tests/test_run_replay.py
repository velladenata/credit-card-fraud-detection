"""Verifikasi pemilihan satu batch tanpa akses jaringan atau Evidently."""
from types import SimpleNamespace

import pytest

from monitoring.replay_session import prepare_session
from scripts import run_replay as runner


@pytest.fixture
def demo(tmp_path, monkeypatch):
    session = prepare_session("demo_001", tmp_path)
    monkeypatch.setattr(runner, "load_pool", lambda path: ("src", 20004, range(5001)))
    monkeypatch.setattr(runner.httpx, "Client", lambda **kw: pytest.fail("API tak diharapkan"))
    return session


def test_preview_keeps_files_unchanged(demo, capsys):
    runner.run_once(demo, None, "http://test")
    assert "READY 001" in capsys.readouterr().out
    assert not [f for f in demo.rglob("*") if f.is_file()]
    with pytest.raises(ValueError, match="urutan"):
        runner.run_once(demo, None, "http://test", True, 2)


def test_recover_log_without_api(demo, monkeypatch):
    log, _ = runner.batch_paths(demo, 1)
    log.touch()
    calls = []
    monkeypatch.setattr(runner, "monitor", lambda session, path, n: calls.append(n))
    runner.run_once(demo, None, "http://test", True)
    assert calls == [1]


def test_pinned_retry_does_not_advance(demo, monkeypatch, capsys):
    (demo / "evidently_project_id.txt").touch()
    monkeypatch.setattr(runner, "open_project", lambda *a: (None, SimpleNamespace(id="p")))
    monkeypatch.setattr(runner, "read_state", lambda *a: (1, {"1": "h"}))
    completed = set()
    monkeypatch.setattr(runner, "report_index", lambda *a: completed)
    assert runner.plan(demo, "src", 5001) == ("MONITOR", 1)
    completed.add(1)
    runner.run_once(demo, None, "http://test", True, 1)
    assert "SKIP 001" in capsys.readouterr().out
    assert runner.plan(demo, "src", 5001) == ("READY", 2)
    assert runner.plan(demo, "src", 5000) == ("DONE", None)
