import hashlib
import importlib
import json

import joblib
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from app.preprocessing import MODEL_FEATURES
from retraining.run_retraining import run_retraining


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


def make_runner_fixture(tmp_path):
    dataset_path = tmp_path / "processed.csv"

    # 80 transactions: 64 historical + 16 replay.
    dataset = pd.DataFrame({
        feature: [
            float(i + j / 1000)
            for i in range(80)
        ]
        for j, feature in enumerate(MODEL_FEATURES)
    })

    dataset["Time"] = [float(i) for i in range(80)]
    dataset["Class"] = [i % 2 for i in range(80)]

    dataset.to_csv(dataset_path, index=False)

    source_id = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    # Build active model using historical data only.
    historical = dataset.iloc[:64]

    active_model = RandomForestClassifier(
        n_estimators=5,
        max_depth=3,
        random_state=42,
    )

    active_model.fit(
        historical.loc[:, MODEL_FEATURES],
        historical["Class"],
    )

    active_path = tmp_path / "active.joblib"
    joblib.dump(active_model, active_path)

    active_hash = hashlib.sha256(
        active_path.read_bytes()
    ).hexdigest()

    active_version = f"sha256:{active_hash}"

    # Generate four inference log files.
    replay = dataset.iloc[64:].reset_index(drop=True)
    inference_paths = []

    for batch_id in range(1, 5):
        rows = []

        start = (batch_id - 1) * 4
        end = start + 4

        batch = replay.iloc[start:end]

        X_batch = batch.loc[:, MODEL_FEATURES]

        predictions = active_model.predict(X_batch)
        probabilities = active_model.predict_proba(X_batch)

        fraud_column = list(active_model.classes_).index(1)

        for index, (_, transaction) in enumerate(batch.iterrows()):
            offset = start + index
            actual = int(transaction["Class"])

            row = {
                feature: float(transaction[feature])
                for feature in MODEL_FEATURES
            }

            row.update({
                "source_id": source_id,
                "pool_offset": offset,
                "transaction_id": f"{source_id}:{offset}",
                "batch_id": batch_id,
                "model_version": active_version,
                "predicted_at_utc": "2026-12-18T00:00:00Z",
                "prediction": int(predictions[index]),
                "label": (
                    "Fraud" if predictions[index] == 1
                    else "Legitimate"
                ),
                "fraud_probability": float(
                    probabilities[index, fraud_column]
                ),
            })

            rows.append(row)

        inference_path = tmp_path / f"inference_{batch_id:03d}.csv"

        pd.DataFrame(
            rows,
            columns=list(MODEL_FEATURES) + METADATA_COLUMNS,
        ).to_csv(inference_path, index=False)

        inference_paths.append(inference_path)

    # All 16 replay transactions have actual labels.
    labels_path = tmp_path / "actual_labels.csv"

    pd.DataFrame({
        "transaction_id": [
            f"{source_id}:{i}"
            for i in range(16)
        ],
        "actual_label": replay["Class"].astype(int),
    }).to_csv(labels_path, index=False)

    return (
        dataset_path,
        inference_paths,
        labels_path,
        active_path,
    )


def test_run_retraining_end_to_end(tmp_path, monkeypatch):
    (
        dataset_path,
        inference_paths,
        labels_path,
        active_path,
    ) = make_runner_fixture(tmp_path)

    # Keep the candidate model small for testing.
    training_module = importlib.import_module(
        "retraining.train_candidate"
    )

    monkeypatch.setattr(
        training_module,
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

    candidate_path = (
        tmp_path / "artifacts" / "candidate_model.joblib"
    )

    results_dir = tmp_path / "results"

    original_active_hash = hashlib.sha256(
        active_path.read_bytes()
    ).hexdigest()

    result = run_retraining(
        processed_dataset_path=dataset_path,
        inference_log_paths=inference_paths,
        actual_labels_path=labels_path,
        active_model_path=active_path,
        candidate_output_path=candidate_path,
        output_dir=results_dir,
        replay_training_fraction=0.5,
    )

    # Candidate training verification.
    assert candidate_path.exists()
    assert result["candidate_training_mode"] == (
        "historical_plus_labelled_replay"
    )
    assert result["training_rows_total"] == 72
    assert result["incoming_labelled_rows_used"] == 8
    assert result["candidate_eligible_for_comparison"] is True

    # Two original batches form the independent comparison group.
    assert result["comparison_group_count"] == 1

    comparison = result["comparisons"][0]

    assert comparison["batch_ids"] == [3, 4]
    assert comparison["predicted_count"] == 8
    assert comparison["matched_label_count"] == 8
    assert comparison["label_coverage"] == pytest.approx(1.0)
    assert comparison["comparison_status"] == "comparison_completed"
    assert comparison["eligible_for_decision"] is True

    # Decision is held because 8 rows < 1,000 required.
    decision = result["decisions"][0]

    assert decision["decision"] == "hold"
    assert decision["holdout_rows"] == 8
    assert decision["human_approval_required"] is True
    assert decision["promotion_action"] == "none"

    # Active artifact must remain unchanged.
    final_active_hash = hashlib.sha256(
        active_path.read_bytes()
    ).hexdigest()

    assert final_active_hash == original_active_hash

    # Verify JSON outputs.
    assert (results_dir / "retraining_summary.json").exists()

    comparison_files = list(results_dir.glob("comparison_*.json"))
    decision_files = list(results_dir.glob("decision_*.json"))

    assert len(comparison_files) == 1
    assert len(decision_files) == 1

    with (results_dir / "retraining_summary.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_summary = json.load(file)

    assert saved_summary["promotion_status"] == "not_promoted"
    assert saved_summary["promotion_action"] == "none"
