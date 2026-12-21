import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from app.preprocessing import MODEL_FEATURES
from retraining.data_pipeline import prepare_retraining_data


DEFAULT_DATASET = Path("data/processed/creditcard_processed.csv")
DEFAULT_OUTPUT = Path("retraining/artifacts/candidate_model.joblib")

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_leaf": 1,
    "class_weight": "balanced_subsample",
    "random_state": 42,
    "n_jobs": -1,
}


def load_historical_training_data(
    dataset_path: str | Path = DEFAULT_DATASET,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """
    Load only the historical 80% training area.
    The final 20% remains reserved for replay and evaluation.
    """
    path = Path(dataset_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Historical dataset tidak ditemukan: {path}"
        )

    with path.open("rb") as stream:
        dataset_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    df = pd.read_csv(path, encoding="utf-8")

    if df.empty:
        raise ValueError("Historical dataset kosong.")

    if not df.columns.is_unique:
        raise ValueError("Dataset memiliki nama kolom duplikat.")

    expected_columns = list(MODEL_FEATURES) + ["Class"]
    missing_columns = [
        column for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom dataset tidak lengkap: {missing_columns}"
        )

    if df["Time"].isna().any():
        raise ValueError("Time tidak boleh memiliki nilai kosong.")

    df["Time"] = pd.to_numeric(df["Time"], errors="coerce")

    if df["Time"].isna().any() or not np.isfinite(df["Time"]).all():
        raise ValueError("Time harus berisi angka finite.")

    df["Class"] = pd.to_numeric(df["Class"], errors="coerce")

    if df["Class"].isna().any() or not df["Class"].isin([0, 1]).all():
        raise ValueError("Class harus bernilai 0 atau 1.")

    df["Class"] = df["Class"].astype(int)

    if not df["Time"].is_monotonic_increasing:
        df = df.sort_values("Time", kind="stable")

    dataset_rows = len(df)
    split_index = int(dataset_rows * 0.8)
    training_df = df.iloc[:split_index]
    # Preserve feature names and the same float64 values at this public boundary.
    features = {}
    for column in MODEL_FEATURES:
        values = pd.to_numeric(training_df[column], errors="coerce")
        if values.isna().any():
            raise ValueError("Model features mengandung nilai kosong atau non-numeric.")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError("Model features mengandung nilai non-finite.")
        features[column] = values.to_numpy(copy=True)
    X = pd.DataFrame(features, copy=False)
    y = training_df["Class"].astype(int).reset_index(drop=True)
    del df, training_df, values, features

    if y.nunique() != 2:
        raise ValueError(
            "Historical training data harus memiliki kelas 0 dan 1."
        )

    metadata = {
        "source_dataset": str(path),
        "source_dataset_sha256": dataset_sha256,
        "dataset_rows": dataset_rows,
        "historical_training_rows": split_index,
        "replay_rows_reserved": dataset_rows - split_index,
        "historical_fraud_count": int(y.sum()),
        "historical_legitimate_count": int((y == 0).sum()),
        "feature_count": len(MODEL_FEATURES),
        "feature_order": list(MODEL_FEATURES),
    }

    return X, y, metadata


def train_candidate(
    dataset_path: str | Path = DEFAULT_DATASET,
    output_path: str | Path = DEFAULT_OUTPUT,
    inference_log_paths: list[str | Path] | None = None,
    actual_labels_path: str | Path | None = None,
    replay_training_fraction: float = 0.5,
) -> dict[str, Any]:
    """
    Train a separate candidate using:
      - Historical 80% with historical Class labels.
      - Labelled replay training area, when supplied.

    Independent comparison holdout is never included in training.
    No model is registered or promoted.
    """
    has_logs = inference_log_paths is not None
    has_labels = actual_labels_path is not None

    if has_logs != has_labels:
        raise ValueError(
            "Inference logs dan actual labels harus diberikan bersama."
        )

    if has_logs and not inference_log_paths:
        raise ValueError("Inference log tidak boleh berupa daftar kosong.")

    prepared = None
    if has_logs:
        prepared = prepare_retraining_data(
            processed_dataset_path=dataset_path,
            inference_log_paths=inference_log_paths,
            actual_labels_path=actual_labels_path,
            replay_training_fraction=replay_training_fraction,
        )

    return _fit_prepared_candidate(dataset_path, output_path, prepared)


def _fit_prepared_candidate(dataset_path, output_path, prepared):
    """Reuse the validated replay split while keeping the holdout separate."""
    X_historical, y_historical, dataset_metadata = load_historical_training_data(dataset_path)
    historical_rows = len(X_historical)
    if prepared is not None:
        if prepared["metadata"]["source_id"] != dataset_metadata["source_dataset_sha256"]:
            raise ValueError("Dataset berubah setelah validasi replay.")
        X_replay = prepared["X_replay_train"]
        y_replay = prepared["y_replay_train"]
        replay_metadata = prepared["metadata"]

        # RandomForestClassifier fits float32 features. Build one named matrix
        # directly, after validation, without an intermediate float64 concat.
        matrix = np.empty((historical_rows + len(X_replay), len(MODEL_FEATURES)),
                          dtype=np.float32, order="F")
        for i, feature in enumerate(MODEL_FEATURES):
            matrix[:historical_rows, i] = X_historical[feature].to_numpy()
            matrix[historical_rows:, i] = X_replay[feature].to_numpy()
        X = pd.DataFrame(matrix, columns=MODEL_FEATURES, copy=False)

        y = pd.concat(
            [y_historical, y_replay],
            ignore_index=True,
        )

        training_mode = "historical_plus_labelled_replay"
        incoming_labelled_rows = len(X_replay)
        incoming_labelled_fraud = int(y_replay.sum())
        data_lineage_verified = bool(
            replay_metadata["data_lineage_verified"]
        )

        holdout_coverage = replay_metadata["holdout_label_coverage"]
        holdout_labels = prepared["holdout_actual_labels"]

        model_versions = replay_metadata["model_versions"]

        if holdout_coverage < 1.0:
            independent_status = "waiting_labels"

        elif holdout_labels["actual_label"].nunique() < 2:
            independent_status = "insufficient_classes"

        elif "unknown" in model_versions:
            independent_status = "unknown_version"

        elif "demo-v1" in model_versions:
            independent_status = "simulation_only"

        elif not all(
            re.fullmatch(r"sha256:[0-9a-f]{64}", version)
            for version in model_versions
        ):
            independent_status = "invalid_model_version"

        else:
            independent_status = "ready_for_comparison"

    else:
        X = X_historical
        y = y_historical

        replay_metadata = None
        training_mode = "historical_only_simulation"
        incoming_labelled_rows = 0
        incoming_labelled_fraud = 0
        data_lineage_verified = False
        independent_status = "pending"

    if y.nunique() != 2:
        raise ValueError(
            "Gabungan training data harus memiliki kelas 0 dan 1."
        )

    del X_historical, y_historical
    model = RandomForestClassifier(**RANDOM_FOREST_PARAMS)

    print("Training candidate model...")
    print("Training mode:", training_mode)
    print("Training rows:", len(X))
    print("Historical rows:", historical_rows)
    print("Incoming labelled rows:", incoming_labelled_rows)
    print("Fraud rows:", int(y.sum()))
    print("Features:", len(MODEL_FEATURES))

    model.fit(X, y)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temporary = target.with_name(target.name + ".tmp")

    try:
        joblib.dump(model, temporary)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()

    artifact_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()

    training_timestamp = (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )

    result = {
        "candidate_model_version": f"sha256:{artifact_sha256}",
        "candidate_artifact": str(target),
        "model_type": type(model).__name__,
        "algorithm": "Random Forest",
        "training_mode": training_mode,
        "training_timestamp_utc": training_timestamp,
        "hyperparameters": RANDOM_FOREST_PARAMS,
        **dataset_metadata,
        "training_rows_total": len(X),
        "training_fraud_count": int(y.sum()),
        "training_legitimate_count": int((y == 0).sum()),
        "incoming_labelled_rows_used": incoming_labelled_rows,
        "incoming_labelled_fraud_count": incoming_labelled_fraud,
        "data_lineage_verified": data_lineage_verified,
        "independent_evaluation_status": independent_status,
        "eligible_for_comparison": (
            training_mode == "historical_plus_labelled_replay"
            and data_lineage_verified
            and independent_status == "ready_for_comparison"
        ),
        "promotion_status": "not_promoted",
        "replay_metadata": replay_metadata,
    }

    metadata_path = target.with_name("candidate_metadata.json")
    metadata_temporary = metadata_path.with_name(
        metadata_path.name + ".tmp"
    )

    try:
        with metadata_temporary.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        metadata_temporary.replace(metadata_path)
    finally:
        if metadata_temporary.exists():
            metadata_temporary.unlink()

    print("\nCandidate training completed.")
    print("Artifact:", target)
    print("Model version:", result["candidate_model_version"])
    print("Independent evaluation:", independent_status)
    print("Eligible for comparison:", result["eligible_for_comparison"])
    print("Promotion status:", result["promotion_status"])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a separate fraud detection candidate model."
    )

    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    parser.add_argument(
        "--inference-log",
        type=Path,
        action="append",
        default=None,
        help="Inference log CSV. Can be specified multiple times.",
    )

    parser.add_argument(
        "--actual-labels",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--replay-training-fraction",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--historical-only",
        action="store_true",
        help="Explicitly allow historical-only simulation training.",
    )

    args = parser.parse_args()

    if args.historical_only:
        if args.inference_log or args.actual_labels:
            parser.error(
                "--historical-only tidak boleh digabung dengan "
                "incoming data arguments."
            )
    elif not args.inference_log or not args.actual_labels:
        parser.error(
            "Untuk retraining, berikan --inference-log dan "
            "--actual-labels. Untuk simulasi, gunakan --historical-only."
        )

    train_candidate(
        dataset_path=args.dataset,
        output_path=args.output,
        inference_log_paths=args.inference_log,
        actual_labels_path=args.actual_labels,
        replay_training_fraction=args.replay_training_fraction,
    )


if __name__ == "__main__":
    main()
