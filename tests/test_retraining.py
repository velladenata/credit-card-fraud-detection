import json
import importlib

import joblib
import pandas as pd
import pytest

from app.preprocessing import MODEL_FEATURES
from retraining.compare_models import compare_models, compare_model_group
from retraining.train_candidate import (
    load_historical_training_data,
    train_candidate,
)


def make_processed_dataset(path, rows=20):
    data = {}

    for feature in MODEL_FEATURES:
        data[feature] = [float(i) for i in range(rows)]

    data["Time"] = [float(i) for i in range(rows)]
    data["Class"] = [i % 2 for i in range(rows)]

    df = pd.DataFrame(data)
    df.to_csv(path, index=False)

    return df


def test_load_historical_data_uses_chronological_80_20_split(tmp_path):
    path = tmp_path / "processed.csv"
    make_processed_dataset(path, rows=20)

    X, y, metadata = load_historical_training_data(path)

    assert X.shape == (16, 33)
    assert len(y) == 16
    assert X["Time"].tolist() == list(range(16))

    assert metadata["dataset_rows"] == 20
    assert metadata["historical_training_rows"] == 16
    assert metadata["replay_rows_reserved"] == 4


def test_load_historical_data_preserves_stable_sorting(tmp_path):
    path = tmp_path / "processed.csv"
    df = make_processed_dataset(path, rows=10)

    # Create equal Time values while keeping original row identity in V1.
    df.loc[1, "Time"] = 1.0
    df.loc[2, "Time"] = 1.0
    df.to_csv(path, index=False)

    X, _, _ = load_historical_training_data(path)

    # Equal-Time rows must retain their original order.
    assert X["V1"].tolist()[:3] == [0.0, 1.0, 2.0]


def test_load_historical_data_rejects_missing_feature(tmp_path):
    path = tmp_path / "processed.csv"
    df = make_processed_dataset(path, rows=20)

    df = df.drop(columns=["V1"])
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Kolom dataset tidak lengkap"):
        load_historical_training_data(path)


def test_load_historical_data_rejects_invalid_class(tmp_path):
    path = tmp_path / "processed.csv"
    df = make_processed_dataset(path, rows=20)

    df.loc[0, "Class"] = 2
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Class harus bernilai"):
        load_historical_training_data(path)


def test_train_candidate_saves_separate_artifact_and_metadata(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "processed.csv"
    make_processed_dataset(path, rows=40)

    # Use fewer trees to keep this unit test fast.
    module = importlib.import_module(
        "retraining.train_candidate"
    )

    monkeypatch.setattr(
        module,
        "RANDOM_FOREST_PARAMS",
        {
            "n_estimators": 5,
            "max_depth": 3,
            "min_samples_leaf": 1,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": 1,
        },
    )

    artifact_path = tmp_path / "artifacts" / "candidate.joblib"

    result = train_candidate(
        dataset_path=path,
        output_path=artifact_path,
    )

    metadata_path = artifact_path.with_name(
        "candidate_metadata.json"
    )

    assert artifact_path.exists()
    assert metadata_path.exists()

    candidate = joblib.load(artifact_path)

    assert list(candidate.feature_names_in_) == list(MODEL_FEATURES)

    with metadata_path.open("r", encoding="utf-8") as file:
        saved_metadata = json.load(file)

    assert result["training_mode"] == "historical_only_simulation"
    assert result["incoming_labelled_rows_used"] == 0
    assert result["eligible_for_comparison"] is False
    assert result["promotion_status"] == "not_promoted"
    assert saved_metadata["candidate_model_version"].startswith("sha256:")


def make_comparison_fixture(tmp_path):
    import hashlib

    from sklearn.ensemble import RandomForestClassifier

    # Create two separate models with the same feature contract.
    X_train = pd.DataFrame({
        feature: [
            float(i + j / 100)
            for i in range(20)
        ]
        for j, feature in enumerate(MODEL_FEATURES)
    })

    y_train = pd.Series([0, 1] * 10)

    active_model = RandomForestClassifier(
        n_estimators=5,
        max_depth=3,
        random_state=42,
    ).fit(X_train, y_train)

    candidate_model = RandomForestClassifier(
        n_estimators=5,
        max_depth=3,
        random_state=7,
    ).fit(X_train, y_train)

    active_path = tmp_path / "active.joblib"
    candidate_path = tmp_path / "candidate.joblib"

    joblib.dump(active_model, active_path)
    joblib.dump(candidate_model, candidate_path)

    active_hash = hashlib.sha256(
        active_path.read_bytes()
    ).hexdigest()

    source_id = hashlib.sha256(
        b"comparison-fixture-v1"
    ).hexdigest()

    metadata_columns = [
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

    rows = []

    predictions = [0, 1, 0, 1]
    probabilities = [0.02, 0.92, 0.31, 0.85]

    for i in range(4):
        row = {
            feature: float(i + j / 100)
            for j, feature in enumerate(MODEL_FEATURES)
        }

        row.update({
            "source_id": source_id,
            "pool_offset": i,
            "transaction_id": f"{source_id}:{i}",
            "batch_id": 1,
            "model_version": f"sha256:{active_hash}",
            "predicted_at_utc": "2026-12-18T00:00:00Z",
            "prediction": predictions[i],
            "label": "Fraud" if predictions[i] == 1 else "Legitimate",
            "fraud_probability": probabilities[i],
        })

        rows.append(row)

    inference_log = pd.DataFrame(
        rows,
        columns=list(MODEL_FEATURES) + metadata_columns,
    )

    actual_labels = pd.DataFrame({
        "transaction_id": [
            f"{source_id}:3",
            f"{source_id}:0",
            f"{source_id}:1",
            f"{source_id}:2",
        ],
        "actual_label": [1, 0, 0, 1],
    })

    return (
        inference_log,
        actual_labels,
        active_path,
        candidate_path,
    )


def test_compare_models_uses_same_transactions_and_saves_result(tmp_path):
    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    output = tmp_path / "results" / "comparison_001.json"

    result = compare_models(
        inference_log=inference_log,
        actual_labels=actual_labels,
        active_model_path=active_path,
        candidate_model_path=candidate_path,
        output_path=output,
    )

    assert output.exists()
    assert result["predicted_count"] == 4
    assert result["matched_label_count"] == 4

    # Active metrics must use original API predictions.
    assert result["current_metrics"]["confusion_matrix"] == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }

    assert result["current_metrics"]["f1_score"] == pytest.approx(0.5)

    assert result["candidate_metrics"] is not None
    assert result["comparison_status"] == "candidate_unverified"
    assert result["eligible_for_decision"] is False
    assert result["decision"] == "hold"

    with output.open("r", encoding="utf-8") as file:
        saved = json.load(file)

    assert saved["candidate_model_version"].startswith("sha256:")


def test_compare_models_blocks_demo_version(tmp_path):
    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    inference_log["model_version"] = "demo-v1"

    result = compare_models(
        inference_log=inference_log,
        actual_labels=actual_labels,
        active_model_path=active_path,
        candidate_model_path=candidate_path,
    )

    assert result["comparison_status"] == "simulation_only"
    assert result["current_metrics"] is None
    assert result["candidate_metrics"] is None
    assert result["eligible_for_decision"] is False
    assert result["decision"] == "hold"


def test_compare_models_holds_when_labels_are_incomplete(tmp_path):
    inference_log, actual_labels, _, _ = make_comparison_fixture(
        tmp_path
    )

    result = compare_models(
        inference_log=inference_log,
        actual_labels=actual_labels.iloc[:-1],
        active_model_path=tmp_path / "missing_active.joblib",
        candidate_model_path=tmp_path / "missing_candidate.joblib",
    )

    assert result["comparison_status"] == "waiting_labels"
    assert result["current_metrics"] is None
    assert result["candidate_metrics"] is None
    assert result["decision"] == "hold"


def test_compare_models_rejects_active_version_mismatch(tmp_path):
    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    inference_log["model_version"] = "sha256:" + ("f" * 64)

    with pytest.raises(ValueError, match="tidak cocok"):
        compare_models(
            inference_log=inference_log,
            actual_labels=actual_labels,
            active_model_path=active_path,
            candidate_model_path=candidate_path,
        )

def test_train_candidate_uses_labelled_replay_and_preserves_holdout(
    tmp_path,
    monkeypatch,
):
    import hashlib

    # 1. Create a synthetic processed dataset with 40 transactions.
    dataset_path = tmp_path / "processed.csv"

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

    source_id = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    # 2. Create inference logs for the final 20% (8 rows).
    replay = dataset.iloc[32:].reset_index(drop=True)
    metadata_columns = [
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

    rows = []

    for offset, transaction in replay.iterrows():
        actual = int(transaction["Class"])

        row = {
            feature: float(transaction[feature])
            for feature in MODEL_FEATURES
        }

        row.update({
            "source_id": source_id,
            "pool_offset": offset,
            "transaction_id": f"{source_id}:{offset}",
            "batch_id": 1,
            "model_version": "demo-v1",
            "predicted_at_utc": "2026-12-18T00:00:00Z",
            "prediction": actual,
            "label": "Fraud" if actual == 1 else "Legitimate",
            "fraud_probability": 0.9 if actual == 1 else 0.1,
        })

        rows.append(row)

    inference_path = tmp_path / "inference_001.csv"

    pd.DataFrame(
        rows,
        columns=list(MODEL_FEATURES) + metadata_columns,
    ).to_csv(inference_path, index=False)

    # 3. Create actual labels for all replay transactions.
    labels_path = tmp_path / "actual_labels_001.csv"

    pd.DataFrame({
        "transaction_id": [
            f"{source_id}:{i}" for i in range(8)
        ],
        "actual_label": replay["Class"].astype(int),
    }).to_csv(labels_path, index=False)

    # 4. Reduce model size to keep the test lightweight.
    module = importlib.import_module(
        "retraining.train_candidate"
    )

    monkeypatch.setattr(
        module,
        "RANDOM_FOREST_PARAMS",
        {
            "n_estimators": 5,
            "max_depth": 3,
            "min_samples_leaf": 1,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": 1,
        },
    )

    # 5. Train candidate using historical and labelled replay.
    artifact_path = tmp_path / "candidate" / "candidate.joblib"

    result = train_candidate(
        dataset_path=dataset_path,
        output_path=artifact_path,
        inference_log_paths=[inference_path],
        actual_labels_path=labels_path,
        replay_training_fraction=0.5,
    )

    # 6. Verify training and holdout separation.
    assert result["training_mode"] == (
        "historical_plus_labelled_replay"
    )

    assert result["historical_training_rows"] == 32
    assert result["incoming_labelled_rows_used"] == 4
    assert result["training_rows_total"] == 36

    assert result["replay_metadata"]["holdout_prediction_count"] == 4
    assert result["replay_metadata"]["holdout_labelled_count"] == 4
    assert result["replay_metadata"]["holdout_label_coverage"] == 1.0

    assert result["data_lineage_verified"] is True
    assert result["independent_evaluation_status"] == "simulation_only"
    assert result["eligible_for_comparison"] is False
    assert result["promotion_status"] == "not_promoted"

    # 7. Verify candidate artifact and metadata exist.
    assert artifact_path.exists()

    metadata_path = artifact_path.with_name(
        "candidate_metadata.json"
    )

    assert metadata_path.exists()

    candidate = joblib.load(artifact_path)

    assert list(candidate.feature_names_in_) == list(MODEL_FEATURES)



def test_compare_models_accepts_verified_independent_holdout(tmp_path):
    import hashlib

    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    candidate_hash = hashlib.sha256(
        candidate_path.read_bytes()
    ).hexdigest()

    source_id = inference_log["source_id"].iloc[0]

    metadata = {
        "candidate_model_version": f"sha256:{candidate_hash}",
        "training_mode": "historical_plus_labelled_replay",
        "data_lineage_verified": True,
        "incoming_labelled_rows_used": 4,
        "independent_evaluation_status": "ready_for_comparison",
        "eligible_for_comparison": True,
        "replay_metadata": {
            "source_id": source_id,
            "replay_training_boundary": 0,
            "holdout_prediction_count": 4,
            "holdout_labelled_count": 4,
            "holdout_label_coverage": 1.0,
        },
    }

    metadata_path = candidate_path.with_name(
        "candidate_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = compare_models(
        inference_log=inference_log,
        actual_labels=actual_labels,
        active_model_path=active_path,
        candidate_model_path=candidate_path,
    )

    assert result["comparison_status"] == "comparison_completed"
    assert result["eligible_for_decision"] is True
    assert result["decision"] == "pending_policy"


def test_compare_models_rejects_training_holdout_overlap(tmp_path):
    import hashlib

    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    candidate_hash = hashlib.sha256(
        candidate_path.read_bytes()
    ).hexdigest()

    source_id = inference_log["source_id"].iloc[0]

    metadata = {
        "candidate_model_version": f"sha256:{candidate_hash}",
        "training_mode": "historical_plus_labelled_replay",
        "data_lineage_verified": True,
        "incoming_labelled_rows_used": 4,
        "independent_evaluation_status": "ready_for_comparison",
        "eligible_for_comparison": True,
        "replay_metadata": {
            "source_id": source_id,
            "replay_training_boundary": 2,
            "holdout_prediction_count": 4,
            "holdout_labelled_count": 4,
            "holdout_label_coverage": 1.0,
        },
    }

    candidate_path.with_name(
        "candidate_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="overlap"):
        compare_models(
            inference_log=inference_log,
            actual_labels=actual_labels,
            active_model_path=active_path,
            candidate_model_path=candidate_path,
        )


def test_compare_model_group_combines_batches_with_same_version(tmp_path):
    import hashlib

    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    # Split four transactions into two separate batches.
    batch_1 = inference_log.iloc[:2].copy()
    batch_1["batch_id"] = 1

    batch_2 = inference_log.iloc[2:].copy()
    batch_2["batch_id"] = 2

    candidate_hash = hashlib.sha256(
        candidate_path.read_bytes()
    ).hexdigest()

    source_id = inference_log["source_id"].iloc[0]

    metadata = {
        "candidate_model_version": f"sha256:{candidate_hash}",
        "training_mode": "historical_plus_labelled_replay",
        "data_lineage_verified": True,
        "incoming_labelled_rows_used": 4,
        "independent_evaluation_status": "ready_for_comparison",
        "eligible_for_comparison": True,
        "replay_metadata": {
            "source_id": source_id,
            "replay_training_boundary": 0,
            "holdout_prediction_count": 4,
            "holdout_labelled_count": 4,
            "holdout_label_coverage": 1.0,
        },
    }

    candidate_path.with_name(
        "candidate_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = compare_model_group(
        inference_logs=[batch_1, batch_2],
        actual_labels=actual_labels,
        active_model_path=active_path,
        candidate_model_path=candidate_path,
    )

    assert result["batch_ids"] == [1, 2]
    assert result["predicted_count"] == 4
    assert result["matched_label_count"] == 4
    assert result["label_coverage"] == pytest.approx(1.0)

    assert result["current_metrics"]["confusion_matrix"] == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }

    assert result["comparison_status"] == "comparison_completed"
    assert result["eligible_for_decision"] is True
    assert result["decision"] == "pending_policy"


def test_compare_model_group_rejects_mixed_versions(tmp_path):
    inference_log, actual_labels, active_path, candidate_path = (
        make_comparison_fixture(tmp_path)
    )

    batch_1 = inference_log.iloc[:2].copy()
    batch_1["batch_id"] = 1

    batch_2 = inference_log.iloc[2:].copy()
    batch_2["batch_id"] = 2
    batch_2["model_version"] = "sha256:" + ("f" * 64)

    with pytest.raises(ValueError, match="tidak boleh mencampur"):
        compare_model_group(
            inference_logs=[batch_1, batch_2],
            actual_labels=actual_labels,
            active_model_path=active_path,
            candidate_model_path=candidate_path,
        )
