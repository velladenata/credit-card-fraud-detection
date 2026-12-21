from __future__ import annotations

import json

import pytest

from retraining.session import (
    build_label_fingerprint,
    create_replay_workspace,
    load_session_manifest,
    save_session_manifest,
    validate_session_history,
)


def test_label_fingerprint_changes_when_labels_change(tmp_path):
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(
        "transaction_id,actual_label\nid-1,0\n",
        encoding="utf-8",
    )
    first = build_label_fingerprint(labels_path)

    labels_path.write_text(
        "transaction_id,actual_label\nid-1,1\n",
        encoding="utf-8",
    )
    second = build_label_fingerprint(labels_path)

    assert first != second


def test_session_manifest_round_trip(tmp_path):
    workspace = create_replay_workspace(tmp_path / "replays", "demo-01")
    manifest = {
        "manifest_schema_version": 1,
        "replay_id": "demo-01",
        "status": "waiting_labels",
        "label_transaction_ids": [],
    }

    saved_path = save_session_manifest(workspace, manifest)

    assert saved_path.is_file()
    assert load_session_manifest(workspace) == manifest


def test_session_history_accepts_additional_complete_logs():
    previous = {
        "dataset_sha256": "dataset-hash",
        "inference_log_sha256": ["log-1"],
    }
    current = {
        "dataset_sha256": "dataset-hash",
        "inference_log_sha256": ["log-1", "log-2"],
        "fingerprint": "new-fingerprint",
    }

    validate_session_history(previous, current)


def test_session_history_rejects_dataset_change():
    previous = {
        "dataset_sha256": "dataset-old",
        "inference_log_sha256": ["log-1"],
    }
    current = {
        "dataset_sha256": "dataset-new",
        "inference_log_sha256": ["log-1"],
    }

    with pytest.raises(ValueError, match="Dataset berubah"):
        validate_session_history(previous, current)


def test_session_history_rejects_removed_or_modified_log():
    previous = {
        "dataset_sha256": "dataset-hash",
        "inference_log_sha256": ["log-1", "log-2"],
    }
    current = {
        "dataset_sha256": "dataset-hash",
        "inference_log_sha256": ["log-1", "log-3"],
    }

    with pytest.raises(ValueError, match="hilang atau berubah"):
        validate_session_history(previous, current)


def test_manifest_rejects_different_replay_id(tmp_path):
    workspace = create_replay_workspace(tmp_path / "replays", "demo-01")
    (workspace.root / "session_manifest.json").write_text(
        json.dumps({"replay_id": "demo-02"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="tidak cocok"):
        load_session_manifest(workspace)
