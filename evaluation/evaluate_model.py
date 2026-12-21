import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.preprocessing import MODEL_FEATURES


# ============================================================
# Data contract
# ============================================================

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

EXPECTED_LOG_COLUMNS = list(MODEL_FEATURES) + METADATA_COLUMNS
EXPECTED_LABEL_COLUMNS = ["transaction_id", "actual_label"]

SOURCE_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SHA256_VERSION_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


# ============================================================
# Validation helpers
# ============================================================

def _require_exact_columns(
    df: pd.DataFrame,
    expected: list[str],
    name: str,
) -> None:
    if list(df.columns) != expected:
        missing = sorted(set(expected) - set(df.columns))
        unexpected = sorted(set(df.columns) - set(expected))

        raise ValueError(
            f"{name} memiliki schema tidak sesuai. "
            f"Missing: {missing}; unexpected: {unexpected}. "
            "Urutan kolom juga harus mengikuti data contract."
        )


def _validate_integer_column(
    df: pd.DataFrame,
    column: str,
    minimum: int,
) -> None:
    try:
        values = pd.to_numeric(df[column], errors="raise")
        numeric = values.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Kolom {column} harus berisi bilangan bulat."
        ) from exc

    if (
        not np.isfinite(numeric).all()
        or not np.equal(numeric, np.floor(numeric)).all()
        or (numeric < minimum).any()
    ):
        raise ValueError(
            f"Kolom {column} harus berupa bilangan bulat "
            f"dengan nilai minimum {minimum}."
        )

    df[column] = values.astype("int64")


def _validate_binary_column(
    df: pd.DataFrame,
    column: str,
) -> None:
    try:
        values = pd.to_numeric(df[column], errors="raise")
        numeric = values.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Kolom {column} harus berisi nilai 0 atau 1."
        ) from exc

    if (
        not np.isfinite(numeric).all()
        or not np.isin(numeric, [0, 1]).all()
    ):
        raise ValueError(
            f"Kolom {column} hanya boleh berisi 0 atau 1."
        )

    df[column] = values.astype("int64")


# ============================================================
# Main evaluation function
# ============================================================

def evaluate(
    log: pd.DataFrame,
    labels: pd.DataFrame,
) -> dict[str, Any]:
    """
    Evaluate predictions from one inference batch against actual labels.

    Matching is performed exclusively through transaction_id.
    The function does not generate or modify model predictions.
    """

    if not isinstance(log, pd.DataFrame):
        raise TypeError("log harus berupa pandas DataFrame.")

    if not isinstance(labels, pd.DataFrame):
        raise TypeError("labels harus berupa pandas DataFrame.")

    if log.empty:
        raise ValueError("Inference log tidak boleh kosong.")

    _require_exact_columns(
        log,
        EXPECTED_LOG_COLUMNS,
        "Inference log",
    )

    _require_exact_columns(
        labels,
        EXPECTED_LABEL_COLUMNS,
        "Actual labels",
    )

    log = log.copy()
    labels = labels.copy()

    if log.isna().any().any():
        raise ValueError(
            "Inference log mengandung nilai kosong."
        )

    # --------------------------------------------------------
    # Validate model features
    # --------------------------------------------------------

    for column in MODEL_FEATURES:
        try:
            values = pd.to_numeric(log[column], errors="raise")
            numeric = values.to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Feature {column} harus berupa angka."
            ) from exc

        if not np.isfinite(numeric).all():
            raise ValueError(
                f"Feature {column} mengandung nilai non-finite."
            )

        log[column] = values

    # --------------------------------------------------------
    # Validate source identity and transaction identity
    # --------------------------------------------------------

    if not log["source_id"].map(
        lambda value: isinstance(value, str)
        and SOURCE_ID_PATTERN.fullmatch(value) is not None
    ).all():
        raise ValueError(
            "source_id harus berupa SHA-256 64 karakter "
            "heksadesimal lowercase."
        )

    if log["source_id"].nunique() != 1:
        raise ValueError(
            "Satu inference batch hanya boleh memiliki satu source_id."
        )

    source_id = str(log["source_id"].iloc[0])

    _validate_integer_column(
        log,
        "pool_offset",
        minimum=0,
    )

    if log["pool_offset"].duplicated().any():
        raise ValueError(
            "pool_offset duplikat ditemukan dalam inference batch."
        )

    expected_transaction_ids = (
        source_id
        + ":"
        + log["pool_offset"].astype(str)
    )

    if not log["transaction_id"].equals(
        expected_transaction_ids.rename("transaction_id")
    ):
        raise ValueError(
            "transaction_id tidak sesuai dengan "
            "kombinasi source_id dan pool_offset."
        )

    if log["transaction_id"].duplicated().any():
        raise ValueError(
            "transaction_id duplikat ditemukan dalam inference log."
        )

    # --------------------------------------------------------
    # Validate batch identity
    # --------------------------------------------------------

    _validate_integer_column(
        log,
        "batch_id",
        minimum=1,
    )

    if log["batch_id"].nunique() != 1:
        raise ValueError(
            "Satu evaluasi hanya boleh memproses satu batch_id."
        )

    batch_id = int(log["batch_id"].iloc[0])

    # --------------------------------------------------------
    # Validate model identity
    # --------------------------------------------------------

    if not log["model_version"].map(
        lambda value: isinstance(value, str)
        and bool(value.strip())
    ).all():
        raise ValueError(
            "model_version harus berupa string yang tidak kosong."
        )

    if log["model_version"].nunique() != 1:
        raise ValueError(
            "Model version campuran ditemukan dalam satu batch."
        )

    model_version = str(log["model_version"].iloc[0])

    valid_version = (
        model_version in {"demo-v1", "unknown"}
        or SHA256_VERSION_PATTERN.fullmatch(model_version) is not None
    )

    if not valid_version:
        raise ValueError(
            "model_version harus menggunakan format SHA-256, "
            "demo-v1 untuk fixture, atau unknown."
        )

    # --------------------------------------------------------
    # Validate inference metadata
    # --------------------------------------------------------

    if not log["label"].map(
        lambda value: isinstance(value, str)
        and bool(value.strip())
    ).all():
        raise ValueError(
            "Kolom label harus berisi string yang tidak kosong."
        )

    try:
        timestamps = pd.to_datetime(
            log["predicted_at_utc"],
            utc=True,
            errors="coerce",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "predicted_at_utc tidak valid."
        ) from exc

    if timestamps.isna().any():
        raise ValueError(
            "predicted_at_utc mengandung timestamp tidak valid."
        )

    _validate_binary_column(log, "prediction")

    try:
        probabilities = pd.to_numeric(
            log["fraud_probability"],
            errors="raise",
        )
        probability_values = probabilities.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "fraud_probability harus berupa angka."
        ) from exc

    if (
        not np.isfinite(probability_values).all()
        or (
            (probability_values < 0)
            | (probability_values > 1)
        ).any()
    ):
        raise ValueError(
            "fraud_probability harus berada dalam rentang 0 sampai 1."
        )

    log["fraud_probability"] = probabilities.astype(float)

    # --------------------------------------------------------
    # Validate actual labels
    # --------------------------------------------------------

    if labels["transaction_id"].isna().any():
        raise ValueError(
            "Actual labels mengandung transaction_id kosong."
        )

    if labels["transaction_id"].duplicated().any():
        raise ValueError(
            "Duplikasi transaction_id ditemukan pada actual labels."
        )

    source_prefix = f"{source_id}:"

    if not labels["transaction_id"].map(
        lambda value: isinstance(value, str)
        and value.startswith(source_prefix)
        and value[len(source_prefix):].isdigit()
    ).all():
        raise ValueError(
            "Actual labels mengandung transaction_id "
            "yang tidak sesuai dengan source_id."
        )

    # Empty label file is allowed: it represents delayed labels.
    if not labels.empty:
        _validate_binary_column(labels, "actual_label")

    # --------------------------------------------------------
    # Match labels to predictions
    # --------------------------------------------------------

    matched_labels = labels[
        labels["transaction_id"].isin(log["transaction_id"])
    ]

    merged = log.merge(
        matched_labels,
        on="transaction_id",
        how="left",
        validate="one_to_one",
    )

    predicted_count = len(log)
    matched_count = int(merged["actual_label"].notna().sum())

    label_coverage = matched_count / predicted_count

    fraud_actual_count = int(
        merged["actual_label"].eq(1).sum()
    )

    # --------------------------------------------------------
    # Initialize evaluation result
    # --------------------------------------------------------

    confusion = None

    metrics = {
        "precision": None,
        "recall": None,
        "f1_score": None,
        "average_precision": None,
    }

    # --------------------------------------------------------
    # Evaluate only when all predicted transactions are labeled
    # --------------------------------------------------------

    if model_version == "unknown":
        # Model identity is unknown: never use this batch
        # for model-version comparison or promotion.
        status = "unknown_version"

    elif matched_count < predicted_count:
        status = "waiting_labels"

    else:
        y_true = merged["actual_label"].astype(int)
        y_pred = merged["prediction"].astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()

        confusion = {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

        metrics["precision"] = float(
            precision_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        )

        metrics["recall"] = float(
            recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        )

        metrics["f1_score"] = float(
            f1_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        )

        has_both_classes = y_true.nunique() == 2

        if has_both_classes:
            metrics["average_precision"] = float(
                average_precision_score(
                    y_true,
                    merged["fraud_probability"],
                )
            )

        if not has_both_classes:
            status = "insufficient_classes"
        else:
            status = "evaluated"

    # --------------------------------------------------------
    # Build JSON-compatible result
    # --------------------------------------------------------

    evaluation_timestamp = (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )

    return {
        "source_id": source_id,
        "batch_id": batch_id,
        "model_version": model_version,
        "evaluation_timestamp_utc": evaluation_timestamp,
        "predicted_count": predicted_count,
        "matched_label_count": matched_count,
        "unmatched_prediction_count": predicted_count - matched_count,
        "label_coverage": float(label_coverage),
        "fraud_actual_count": fraud_actual_count,
        "confusion_matrix": confusion,
        "metrics": metrics,
        "status": status,
        "eligible_for_comparison": status == "evaluated" and model_version != "demo-v1",
    }
