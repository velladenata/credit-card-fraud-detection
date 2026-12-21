import pytest

from retraining.session import (
    validate_replay_id,
    create_replay_workspace,
    calculate_file_sha256,
    build_session_fingerprint,
)


def test_valid_replay_id():
    assert validate_replay_id("replay_001") == "replay_001"
    assert validate_replay_id("demo-session-02") == "demo-session-02"


@pytest.mark.parametrize(
    "replay_id",
    [
        "",
        "../replay_001",
        "replay/001",
        "replay 001",
        "x" * 65,
    ],
)
def test_invalid_replay_id(replay_id):
    with pytest.raises(ValueError):
        validate_replay_id(replay_id)


def test_create_replay_workspace(tmp_path):
    workspace = create_replay_workspace(
        tmp_path / "replays",
        "replay_001",
    )

    assert workspace.root.is_dir()
    assert workspace.incoming.is_dir()
    assert workspace.logs.is_dir()
    assert workspace.checkpoint.is_dir()
    assert workspace.labels.is_dir()
    assert workspace.evaluation_results.is_dir()
    assert workspace.artifacts.is_dir()
    assert workspace.results.is_dir()


def test_replay_workspaces_are_isolated(tmp_path):
    base = tmp_path / "replays"

    first = create_replay_workspace(base, "replay_001")
    second = create_replay_workspace(base, "replay_002")

    assert first.root != second.root
    assert first.logs != second.logs
    assert first.results != second.results


def test_existing_session_files_are_preserved(tmp_path):
    workspace = create_replay_workspace(
        tmp_path / "replays",
        "replay_001",
    )

    checkpoint_file = workspace.checkpoint / "offset.txt"
    checkpoint_file.write_text("500", encoding="utf-8")

    create_replay_workspace(
        tmp_path / "replays",
        "replay_001",
    )

    assert checkpoint_file.read_text(encoding="utf-8") == "500"


def test_calculate_file_sha256(tmp_path):
    file_path = tmp_path / "dataset.csv"
    file_path.write_bytes(b"sample,dataset\n1,2\n")

    digest = calculate_file_sha256(file_path)

    assert len(digest) == 64
    assert digest.islower()


def test_build_session_fingerprint(tmp_path):
    dataset = tmp_path / "dataset.csv"
    log_1 = tmp_path / "inference_001.csv"
    log_2 = tmp_path / "inference_002.csv"

    dataset.write_bytes(b"dataset")
    log_1.write_bytes(b"batch-one")
    log_2.write_bytes(b"batch-two")

    first = build_session_fingerprint(
        dataset,
        [log_1, log_2],
    )

    second = build_session_fingerprint(
        dataset,
        [log_2, log_1],
    )

    assert first == second
    assert len(first["fingerprint"]) == 64


def test_fingerprint_changes_when_input_changes(tmp_path):
    dataset = tmp_path / "dataset.csv"
    log = tmp_path / "inference.csv"

    dataset.write_bytes(b"dataset-v1")
    log.write_bytes(b"batch-one")

    first = build_session_fingerprint(dataset, [log])

    dataset.write_bytes(b"dataset-v2")

    second = build_session_fingerprint(dataset, [log])

    assert first["fingerprint"] != second["fingerprint"]
