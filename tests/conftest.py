import pytest


@pytest.fixture(autouse=True)
def isolated_monitoring_db(tmp_path, monkeypatch):
    db_path = tmp_path / "monitoring" / "transactions.db"

    monkeypatch.setenv("MONITORING_DB_PATH", str(db_path))

    return db_path