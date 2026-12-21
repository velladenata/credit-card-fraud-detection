import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.evaluate_model import (
    EXPECTED_LOG_COLUMNS,
    EXPECTED_LABEL_COLUMNS,
)


def _require_exact_columns(
    df: pd.DataFrame,
    expected_columns: list[str],
    description: str,
) -> None:
    if list(df.columns) != expected_columns:
        raise ValueError(
            f"Kolom {description} tidak sesuai kontrak. "
            f"Expected: {expected_columns}; "
            f"Received: {list(df.columns)}"
        )


def _validate_labels(labels: pd.DataFrame) -> None:
    _require_exact_columns(
        labels,
        EXPECTED_LABEL_COLUMNS,
        "actual labels",
    )

    if labels["transaction_id"].isna().any():
        raise ValueError("transaction_id tidak boleh kosong.")

    if labels["transaction_id"].duplicated().any():
        raise ValueError("transaction_id pada labels harus unik.")

    actual = pd.to_numeric(
        labels["actual_label"],
        errors="coerce",
    )

    if actual.isna().any() or not actual.isin([0, 1]).all():
        raise ValueError("actual_label harus bernilai 0 atau 1.")


def build_label_pool(
    processed_csv_path: str | Path,
) -> pd.DataFrame:
    """
    Build label pool from the final 20% of the chronologically
    sorted processed dataset.

    Transaction IDs follow:
        SHA256(exact CSV bytes):pool_offset
    """
    path = Path(processed_csv_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Processed dataset tidak ditemukan: {path}"
        )

    with path.open("rb") as file:
        source_id = hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()

    try:
        df = pd.read_csv(
            path,
            encoding="utf-8",
            usecols=["Time", "Class"],
        )
    except ValueError as exc:
        raise ValueError(
            "Dataset harus memiliki kolom Time dan Class."
        ) from exc

    if df.empty:
        raise ValueError("Processed dataset kosong.")

    if df[["Time", "Class"]].isna().any().any():
        raise ValueError("Time dan Class tidak boleh kosong.")

    time_values = pd.to_numeric(
        df["Time"],
        errors="coerce",
    )

    if time_values.isna().any() or not np.isfinite(time_values).all():
        raise ValueError("Time harus berisi angka finite.")

    class_values = pd.to_numeric(
        df["Class"],
        errors="coerce",
    )

    if class_values.isna().any() or not class_values.isin([0, 1]).all():
        raise ValueError("Class harus bernilai 0 atau 1.")

    df["Time"] = time_values
    df["Class"] = class_values.astype(int)

    df = df.sort_values(
        "Time",
        kind="stable",
    ).reset_index(drop=True)

    pool_start = int(len(df) * 0.8)
    pool = df.iloc[pool_start:].reset_index(drop=True)

    return pd.DataFrame({
        "transaction_id": [
            f"{source_id}:{offset}"
            for offset in range(len(pool))
        ],
        "actual_label": pool["Class"].astype(int),
    })


def load_inference_log(
    log_path: str | Path,
) -> pd.DataFrame:
    path = Path(log_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Inference log tidak ditemukan: {path}"
        )

    log = pd.read_csv(path, encoding="utf-8")

    if log.empty:
        raise ValueError("Inference log kosong.")

    _require_exact_columns(
        log,
        EXPECTED_LOG_COLUMNS,
        "inference log",
    )

    return log


def load_actual_labels(
    labels_path: str | Path,
) -> pd.DataFrame:
    path = Path(labels_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Actual labels tidak ditemukan: {path}"
        )

    labels = pd.read_csv(
        path,
        encoding="utf-8",
    )

    _validate_labels(labels)

    return labels


def select_labels_for_log(
    label_pool: pd.DataFrame,
    inference_log: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select labels matching the transactions in one inference log.

    Matching is based exclusively on transaction_id.
    """
    _validate_labels(label_pool)

    _require_exact_columns(
        inference_log,
        EXPECTED_LOG_COLUMNS,
        "inference log",
    )

    if inference_log["transaction_id"].isna().any():
        raise ValueError(
            "Inference log memiliki transaction_id kosong."
        )

    if inference_log["transaction_id"].duplicated().any():
        raise ValueError(
            "Inference log memiliki transaction_id duplikat."
        )

    transaction_ids = set(
        inference_log["transaction_id"].astype(str)
    )

    selected = label_pool[
        label_pool["transaction_id"].astype(str).isin(
            transaction_ids
        )
    ].copy()

    return selected[EXPECTED_LABEL_COLUMNS].reset_index(drop=True)


def save_actual_labels(
    labels: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save actual labels atomically as a UTF-8 CSV."""
    _validate_labels(labels)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temporary = target.with_name(
        target.name + ".tmp"
    )

    try:
        labels.to_csv(
            temporary,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()

    return target
