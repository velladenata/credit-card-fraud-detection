import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.preprocessing import MODEL_FEATURES
from evaluation.load_labels import (
    load_inference_log,
    load_actual_labels,
)


def prepare_retraining_data(
    processed_dataset_path: str | Path,
    inference_log_paths: list[str | Path],
    actual_labels_path: str | Path,
    replay_training_fraction: float = 0.5,
) -> dict[str, Any]:
    """
    Prepare historical, incoming training, and independent
    comparison data without allowing holdout leakage.

    Replay split:
        First 50%  -> candidate training
        Last 50%   -> independent comparison

    All matching is based on transaction_id and pool_offset.
    """

    dataset_path = Path(processed_dataset_path)

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {dataset_path}"
        )

    if not inference_log_paths:
        raise ValueError("Minimal satu inference log diperlukan.")

    if not 0 < replay_training_fraction < 1:
        raise ValueError(
            "replay_training_fraction harus berada antara 0 dan 1."
        )

    # --------------------------------------------------------
    # 1. Verify exact source dataset identity
    # --------------------------------------------------------

    source_id = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    dataset = pd.read_csv(
        dataset_path,
        encoding="utf-8",
    )

    required_columns = list(MODEL_FEATURES) + ["Class"]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset kehilangan kolom: {missing_columns}"
        )

    if dataset["Time"].isna().any():
        raise ValueError("Time pada dataset tidak boleh kosong.")

    dataset["Time"] = pd.to_numeric(
        dataset["Time"],
        errors="coerce",
    )

    if (
        dataset["Time"].isna().any()
        or not np.isfinite(dataset["Time"]).all()
    ):
        raise ValueError("Time harus berupa angka finite.")

    class_values = pd.to_numeric(
        dataset["Class"],
        errors="coerce",
    )

    if class_values.isna().any() or not class_values.isin([0, 1]).all():
        raise ValueError("Class historis harus bernilai 0 atau 1.")

    dataset["Class"] = class_values.astype(int)

    # Stable sorting preserves original order for tied Time values.
    dataset = dataset.sort_values(
        "Time",
        kind="stable",
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 2. Reconstruct historical and replay areas
    # --------------------------------------------------------

    historical_end = int(len(dataset) * 0.8)

    historical = dataset.iloc[:historical_end].copy()
    replay_pool = dataset.iloc[historical_end:].reset_index(drop=True)

    if replay_pool.empty:
        raise ValueError("Replay pool kosong.")

    replay_split = int(
        len(replay_pool) * replay_training_fraction
    )

    if replay_split <= 0 or replay_split >= len(replay_pool):
        raise ValueError(
            "Replay pool tidak cukup untuk training dan holdout."
        )

    # --------------------------------------------------------
    # 3. Load and combine inference logs from multiple batches
    # --------------------------------------------------------

    inference_logs = []

    for log_path in inference_log_paths:
        inference_logs.append(
            load_inference_log(log_path)
        )

    logs = pd.concat(
        inference_logs,
        ignore_index=True,
    )

    if logs.empty:
        raise ValueError("Gabungan inference log kosong.")

    if logs["source_id"].nunique() != 1:
        raise ValueError(
            "Semua inference log harus berasal dari satu source_id."
        )

    if logs["source_id"].iloc[0] != source_id:
        raise ValueError(
            "source_id inference log tidak cocok dengan SHA-256 dataset."
        )

    # Every batch must contain exactly one model version.
    versions_per_batch = (
        logs.groupby(
            ["source_id", "batch_id"],
        )["model_version"]
        .nunique()
    )

    if (versions_per_batch != 1).any():
        raise ValueError(
            "Satu batch tidak boleh memiliki model version campuran."
        )

    # --------------------------------------------------------
    # 4. Validate transaction identities and pool offsets
    # --------------------------------------------------------

    offsets = pd.to_numeric(
        logs["pool_offset"],
        errors="coerce",
    )

    if offsets.isna().any() or not np.isfinite(offsets).all():
        raise ValueError("pool_offset harus berupa integer.")

    if not np.equal(offsets, np.floor(offsets)).all():
        raise ValueError("pool_offset harus berupa integer.")

    logs["pool_offset"] = offsets.astype(int)

    if (
        (logs["pool_offset"] < 0)
        | (logs["pool_offset"] >= len(replay_pool))
    ).any():
        raise ValueError(
            "pool_offset berada di luar batas replay pool."
        )

    if logs["pool_offset"].duplicated().any():
        raise ValueError(
            "pool_offset duplikat ditemukan pada inference logs."
        )

    expected_ids = (
        source_id
        + ":"
        + logs["pool_offset"].astype(str)
    )

    if not logs["transaction_id"].astype(str).equals(
        expected_ids.reset_index(drop=True)
    ):
        raise ValueError(
            "transaction_id tidak sesuai source_id dan pool_offset."
        )

    if logs["transaction_id"].duplicated().any():
        raise ValueError("transaction_id inference log harus unik.")

    # --------------------------------------------------------
    # 5. Verify logged features against source transactions
    # --------------------------------------------------------

    logged_features = logs.loc[:, MODEL_FEATURES].copy()

    for column in MODEL_FEATURES:
        logged_features[column] = pd.to_numeric(
            logged_features[column],
            errors="coerce",
        )

    logged_values = logged_features.to_numpy(dtype=float)

    if (
        not np.isfinite(logged_values).all()
        or np.isnan(logged_values).any()
    ):
        raise ValueError(
            "Inference log memiliki fitur non-numeric atau non-finite."
        )

    expected_features = (
        replay_pool
        .iloc[logs["pool_offset"].to_numpy()][MODEL_FEATURES]
        .to_numpy(dtype=float)
    )

    if not np.allclose(
        logged_values,
        expected_features,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError(
            "Fitur inference log tidak cocok dengan transaksi sumber."
        )

    # --------------------------------------------------------
    # 6. Load labels and match using transaction_id
    # --------------------------------------------------------

    labels = load_actual_labels(actual_labels_path)

    if not labels["transaction_id"].astype(str).str.startswith(
        source_id + ":"
    ).all():
        raise ValueError(
            "Actual labels mengandung source_id berbeda."
        )

    matched = logs.merge(
        labels,
        on="transaction_id",
        how="inner",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # 7. Partition labelled replay data
    # --------------------------------------------------------

    training_rows = matched[
        matched["pool_offset"] < replay_split
    ].copy()

    holdout_logs = logs[
        logs["pool_offset"] >= replay_split
    ].copy()

    holdout_ids = set(
        holdout_logs["transaction_id"]
    )

    holdout_labels = labels[
        labels["transaction_id"].isin(holdout_ids)
    ].copy()

    if training_rows.empty:
        raise ValueError(
            "Tidak ada incoming transaction berlabel aktual "
            "di replay training area. Candidate tidak boleh "
            "dilatih menggunakan prediction sebagai pengganti label."
        )

    # --------------------------------------------------------
    # 8. Build training and independent holdout outputs
    # --------------------------------------------------------

    X_replay_train = training_rows.loc[
        :,
        MODEL_FEATURES,
    ].reset_index(drop=True)

    y_replay_train = (
        training_rows["actual_label"]
        .astype(int)
        .reset_index(drop=True)
    )

    holdout_prediction_count = len(holdout_logs)
    holdout_label_count = len(holdout_labels)

    holdout_coverage = (
        holdout_label_count / holdout_prediction_count
        if holdout_prediction_count
        else 0.0
    )

    training_ids = set(
        training_rows["transaction_id"]
    )

    holdout_transaction_ids = set(
        holdout_logs["transaction_id"]
    )

    if training_ids.intersection(holdout_transaction_ids):
        raise RuntimeError(
            "Data leakage: transaction ID muncul di training dan holdout."
        )

    return {
        "X_replay_train": X_replay_train,
        "y_replay_train": y_replay_train,
        "holdout_inference_log": holdout_logs.reset_index(drop=True),
        "holdout_actual_labels": holdout_labels.reset_index(drop=True),
        "metadata": {
            "source_id": source_id,
            "dataset_rows": len(dataset),
            "historical_training_rows": len(historical),
            "replay_pool_rows": len(replay_pool),
            "replay_training_boundary": replay_split,
            "replay_training_fraction": replay_training_fraction,
            "replay_training_prediction_count": int(
                (logs["pool_offset"] < replay_split).sum()
            ),
            "replay_training_labelled_count": len(training_rows),
            "replay_training_fraud_count": int(
                y_replay_train.sum()
            ),
            "holdout_prediction_count": holdout_prediction_count,
            "holdout_labelled_count": holdout_label_count,
            "holdout_label_coverage": float(holdout_coverage),
            "batch_ids": sorted(
                logs["batch_id"].astype(int).unique().tolist()
            ),
            "model_versions": sorted(
                logs["model_version"].unique().tolist()
            ),
            "data_lineage_verified": True,
        },
    }
