import hashlib

import pandas as pd
import pytest

from app.preprocessing import MODEL_FEATURES
from retraining.data_pipeline import prepare_retraining_data


METADATA_COLUMNS = [
    "source_id",
    "pool_offset",
    "transaction_id",
    "batch_id",
    "model_version",
    "predicted_at_utc",
    "prediction",
    "label",
    "fraud_probability",
]


def make_pipeline_fixture(tmp_path):
    dataset_path = tmp_path / "processed.csv"

    # Create a 40-row synthetic processed dataset.
    dataset = pd.DataFrame({
        feature: [
            float(i + j / 1000)
            for i in range(40)
        ]
        for j, feature in enumerate(MODEL_FEATURES)
    })

    dataset["Time"] = [float(i) for i in range(40)]
    dataset["Class"] = [i % 2 for i in range(40)]

    dataset.to_csv(dataset_path, index=False)

    # Calculate source identity from the exact CSV bytes.
    source_id = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    # Original 80/20 split: last 8 rows are replay.
    replay = dataset.iloc[32:].reset_index(drop=True)

    model_version = "sha256:" + ("a" * 64)
    rows = []

    for offset, transaction in replay.iterrows():
        row = {
            feature: transaction[feature]
            for feature in MODEL_FEATURES
        }

        actual_label = int(transaction["Class"])

        row.update({
            "source_id": source_id,
            "pool_offset": offset,
            "transaction_id": f"{source_id}:{offset}",
            "batch_id": 1,
            "model_version": model_version,
            "predicted_at_utc": "2026-12-18T00:00:00Z",
            "prediction": actual_label,
            "label": "Fraud" if actual_label == 1 else "Legitimate",
            "fraud_probability": 0.9 if actual_label == 1 else 0.1,
        })

        rows.append(row)

    inference_log = pd.DataFrame(
        rows,
        columns=list(MODEL_FEATURES) + METADATA_COLUMNS,
    )

    inference_path = tmp_path / "inference_001.csv"
    inference_log.to_csv(inference_path, index=False)

    labels = pd.DataFrame({
        "transaction_id": inference_log["transaction_id"],
        "actual_label": replay["Class"].astype(int),
    })

    labels_path = tmp_path / "actual_labels_001.csv"
    labels.to_csv(labels_path, index=False)

    return (
        dataset_path,
        inference_path,
        labels_path,
        inference_log,
        labels,
    )


def test_pipeline_separates_training_and_holdout(tmp_path):
    dataset_path, inference_path, labels_path, _, _ = (
        make_pipeline_fixture(tmp_path)
    )

    result = prepare_retraining_data(
        processed_dataset_path=dataset_path,
        inference_log_paths=[inference_path],
        actual_labels_path=labels_path,
    )

    X_train = result["X_replay_train"]
    y_train = result["y_replay_train"]
    holdout_log = result["holdout_inference_log"]
    holdout_labels = result["holdout_actual_labels"]

    # First four replay transactions belong to training.
    assert len(X_train) == 4
    assert len(y_train) == 4
    assert X_train["Time"].tolist() == [32.0, 33.0, 34.0, 35.0]

    # Last four replay transactions remain independent.
    assert len(holdout_log) == 4
    assert len(holdout_labels) == 4

    training_ids = set(
        holdout_log["transaction_id"]
    )

    assert training_ids.isdisjoint(
        set(holdout_labels["transaction_id"])
    ) is False

    # Training and holdout IDs must be disjoint.
    replay_training_ids = {
        f"{result['metadata']['source_id']}:{i}"
        for i in range(4)
    }

    holdout_ids = set(holdout_log["transaction_id"])

    assert replay_training_ids.isdisjoint(holdout_ids)


def test_pipeline_reports_holdout_label_coverage(tmp_path):
    dataset_path, inference_path, labels_path, _, labels = (
        make_pipeline_fixture(tmp_path)
    )

    # Only offsets 0-5 have actual labels.
    labels.iloc[:6].to_csv(labels_path, index=False)

    result = prepare_retraining_data(
        processed_dataset_path=dataset_path,
        inference_log_paths=[inference_path],
        actual_labels_path=labels_path,
    )

    assert result["metadata"]["replay_training_labelled_count"] == 4
    assert result["metadata"]["holdout_prediction_count"] == 4
    assert result["metadata"]["holdout_labelled_count"] == 2
    assert result["metadata"]["holdout_label_coverage"] == pytest.approx(0.5)


def test_pipeline_rejects_missing_training_labels(tmp_path):
    dataset_path, inference_path, labels_path, _, labels = (
        make_pipeline_fixture(tmp_path)
    )

    # Only holdout offsets 4-7 have actual labels.
    labels.iloc[4:].to_csv(labels_path, index=False)

    with pytest.raises(ValueError, match="Tidak ada incoming transaction"):
        prepare_retraining_data(
            processed_dataset_path=dataset_path,
            inference_log_paths=[inference_path],
            actual_labels_path=labels_path,
        )


def test_pipeline_rejects_mismatched_source_id(tmp_path):
    dataset_path, inference_path, labels_path, inference_log, _ = (
        make_pipeline_fixture(tmp_path)
    )

    inference_log.loc[0, "source_id"] = "f" * 64
    inference_log.to_csv(inference_path, index=False)

    with pytest.raises(ValueError, match="source_id"):
        prepare_retraining_data(
            processed_dataset_path=dataset_path,
            inference_log_paths=[inference_path],
            actual_labels_path=labels_path,
        )


def test_pipeline_rejects_mismatched_transaction_features(tmp_path):
    dataset_path, inference_path, labels_path, inference_log, _ = (
        make_pipeline_fixture(tmp_path)
    )

    inference_log.loc[0, "V1"] += 100
    inference_log.to_csv(inference_path, index=False)

    with pytest.raises(ValueError, match="Fitur inference log"):
        prepare_retraining_data(
            processed_dataset_path=dataset_path,
            inference_log_paths=[inference_path],
            actual_labels_path=labels_path,
        )


def test_pipeline_rejects_duplicate_pool_offset(tmp_path):
    dataset_path, inference_path, labels_path, inference_log, _ = (
        make_pipeline_fixture(tmp_path)
    )

    inference_log.loc[1, "pool_offset"] = 0
    inference_log.to_csv(inference_path, index=False)

    with pytest.raises(ValueError, match="pool_offset duplikat"):
        prepare_retraining_data(
            processed_dataset_path=dataset_path,
            inference_log_paths=[inference_path],
            actual_labels_path=labels_path,
        )
