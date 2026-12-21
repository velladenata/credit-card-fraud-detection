import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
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
from evaluation.evaluate_model import evaluate


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact tidak ditemukan: {path}")

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_model(model: Any, model_name: str) -> None:
    if not hasattr(model, "predict"):
        raise ValueError(f"{model_name} tidak memiliki predict().")

    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{model_name} tidak memiliki predict_proba().")

    feature_names = getattr(model, "feature_names_in_", None)

    if feature_names is not None:
        if list(feature_names) != list(MODEL_FEATURES):
            raise ValueError(
                f"Urutan fitur {model_name} tidak sesuai MODEL_FEATURES."
            )


def _positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(X))

    classes = list(getattr(model, "classes_", []))

    if 1 not in classes:
        raise ValueError(
            "Model tidak memiliki kelas fraud (Class=1)."
        )

    fraud_column = classes.index(1)
    result = probabilities[:, fraud_column]

    if not np.isfinite(result).all():
        raise ValueError("Model menghasilkan probabilitas non-finite.")

    if ((result < 0) | (result > 1)).any():
        raise ValueError("Probabilitas model harus berada di rentang 0-1.")

    return result


def _calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    average_precision = None

    if y_true.nunique() == 2:
        average_precision = float(
            average_precision_score(y_true, y_probability)
        )

    return {
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "average_precision": average_precision,
    }


def _load_candidate_metadata(candidate_path: Path) -> dict[str, Any]:
    metadata_path = candidate_path.with_name("candidate_metadata.json")

    if not metadata_path.is_file():
        return {
            "training_mode": "unverified",
            "data_lineage_verified": False,
            "incoming_labelled_rows_used": 0,
            "independent_evaluation_status": "pending",
            "eligible_for_comparison": False,
            "replay_metadata": None,
        }

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    expected_version = f"sha256:{_sha256_file(candidate_path)}"

    if metadata.get("candidate_model_version") != expected_version:
        raise ValueError(
            "Candidate metadata tidak cocok dengan artifact candidate."
        )

    return {
        "training_mode": metadata.get("training_mode", "unverified"),
        "data_lineage_verified": metadata.get(
            "data_lineage_verified", False
        ),
        "incoming_labelled_rows_used": metadata.get(
            "incoming_labelled_rows_used", 0
        ),
        "independent_evaluation_status": metadata.get(
            "independent_evaluation_status", "pending"
        ),
        "eligible_for_comparison": metadata.get(
            "eligible_for_comparison", False
        ),
        "replay_metadata": metadata.get("replay_metadata"),
    }


def _save_json_atomic(result: dict[str, Any], output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temporary = target.with_name(target.name + ".tmp")

    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        temporary.replace(target)

    finally:
        if temporary.exists():
            temporary.unlink()

    return target


def compare_models(
    inference_log: pd.DataFrame,
    actual_labels: pd.DataFrame,
    active_model_path: str | Path,
    candidate_model_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Compare active API predictions with candidate predictions
    on exactly the same fully-labelled transactions.

    This function never promotes or replaces a model.
    """
    active_path = Path(active_model_path)
    candidate_path = Path(candidate_model_path)

    # Evaluate and validate the original FastAPI predictions first.
    active_evaluation = evaluate(
        inference_log,
        actual_labels,
    )

    active_version = active_evaluation["model_version"]

    result = {
        "source_id": active_evaluation["source_id"],
        "batch_id": active_evaluation["batch_id"],
        "current_model_version": active_version,
        "candidate_model_version": None,
        "evaluation_period_utc": None,
        "predicted_count": active_evaluation["predicted_count"],
        "matched_label_count": active_evaluation["matched_label_count"],
        "label_coverage": active_evaluation["label_coverage"],
        "current_metrics": None,
        "candidate_metrics": None,
        "candidate_training_mode": None,
        "comparison_status": active_evaluation["status"],
        "eligible_for_decision": False,
        "decision": "hold",
        "reason": None,
    }

    # Incomplete labels or unknown model identity must stop comparison.
    if active_evaluation["status"] != "evaluated":
        result["reason"] = (
            "Comparison ditahan karena label belum lengkap, "
            "model version tidak diketahui, atau kelas aktual tidak memadai."
        )

        if output_path is not None:
            _save_json_atomic(result, output_path)

        return result

    active_hash = _sha256_file(active_path)
    candidate_hash = _sha256_file(candidate_path)

    expected_active_version = f"sha256:{active_hash}"

    if active_version != expected_active_version:
        if active_version == "demo-v1":
            result["comparison_status"] = "simulation_only"
            result["reason"] = (
                "Inference log menggunakan demo-v1, bukan identitas "
                "artifact active model yang terverifikasi."
            )

            if output_path is not None:
                _save_json_atomic(result, output_path)

            return result

        raise ValueError(
            "Model version pada inference log tidak cocok dengan "
            "SHA-256 active model artifact."
        )

    active_model = joblib.load(active_path)
    candidate_model = joblib.load(candidate_path)

    _validate_model(active_model, "Active model")
    _validate_model(candidate_model, "Candidate model")

    # Match labels to the original inference log by transaction_id.
    matched = inference_log.merge(
        actual_labels,
        on="transaction_id",
        how="inner",
        validate="one_to_one",
    )

    if len(matched) != active_evaluation["matched_label_count"]:
        raise ValueError(
            "Jumlah transaksi hasil matching tidak konsisten."
        )

    X = matched.loc[:, MODEL_FEATURES].copy()
    y_true = matched["actual_label"].astype(int)

    # Current model metrics use original FastAPI predictions.
    current_prediction = matched["prediction"].astype(int)
    current_probability = matched["fraud_probability"].astype(float)

    current_metrics = _calculate_metrics(
        y_true,
        current_prediction.to_numpy(),
        current_probability.to_numpy(),
    )

    # Candidate model scores exactly the same feature rows.
    candidate_prediction = np.asarray(candidate_model.predict(X))
    candidate_probability = _positive_probability(candidate_model, X)

    if not np.isin(candidate_prediction, [0, 1]).all():
        raise ValueError("Candidate menghasilkan prediksi di luar 0 dan 1.")

    candidate_metrics = _calculate_metrics(
        y_true,
        candidate_prediction.astype(int),
        candidate_probability,
    )

    timestamps = pd.to_datetime(
        matched["predicted_at_utc"],
        utc=True,
    )

    candidate_metadata = _load_candidate_metadata(candidate_path)

    replay_metadata = candidate_metadata.get("replay_metadata") or {}

    candidate_verified = (
        candidate_metadata["training_mode"]
        == "historical_plus_labelled_replay"
        and candidate_metadata["data_lineage_verified"] is True
        and candidate_metadata["incoming_labelled_rows_used"] > 0
        and candidate_metadata["independent_evaluation_status"]
        == "ready_for_comparison"
        and candidate_metadata["eligible_for_comparison"] is True
        and bool(replay_metadata)
    )

    if candidate_verified:
        if replay_metadata.get("source_id") != active_evaluation["source_id"]:
            raise ValueError(
                "Candidate dan comparison holdout memiliki source_id berbeda."
            )

        boundary = replay_metadata.get("replay_training_boundary")

        if not isinstance(boundary, int) or isinstance(boundary, bool):
            raise ValueError(
                "replay_training_boundary tidak valid pada candidate metadata."
            )

        if (inference_log["pool_offset"] < boundary).any():
            raise ValueError(
                "Comparison holdout overlap dengan area training candidate."
            )

        if replay_metadata.get("holdout_label_coverage") != 1.0:
            candidate_verified = False

    if candidate_verified:
        comparison_status = "comparison_completed"
        eligible_for_decision = True
        decision = "pending_policy"
        reason = (
            "Identitas model dan data lineage terverifikasi. "
            "Kedua model dievaluasi pada transaksi holdout yang sama. "
            "Hasil siap diperiksa oleh retraining decision policy. "
            "Tidak ada promosi otomatis."
        )
    else:
        comparison_status = "candidate_unverified"
        eligible_for_decision = False
        decision = "hold"
        reason = (
            "Metrik berhasil dihitung, tetapi metadata candidate atau "
            "independent holdout belum memenuhi seluruh persyaratan. "
            "Candidate tidak boleh digunakan untuk keputusan promosi."
        )

    result.update({
        "candidate_model_version": f"sha256:{candidate_hash}",
        "evaluation_period_utc": {
            "start": timestamps.min().isoformat(),
            "end": timestamps.max().isoformat(),
        },
        "current_metrics": current_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_training_mode": candidate_metadata["training_mode"],
        "comparison_status": comparison_status,
        "eligible_for_decision": eligible_for_decision,
        "decision": decision,
        "reason": reason,
    })

    if output_path is not None:
        _save_json_atomic(result, output_path)

    return result



def compare_model_group(
    inference_logs: list[pd.DataFrame],
    actual_labels: pd.DataFrame,
    active_model_path: str | Path,
    candidate_model_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Compare active and candidate models over multiple batches
    sharing the same source_id and model_version.

    Original batch IDs are preserved in the result.
    """
    if not inference_logs:
        raise ValueError("Minimal satu inference log diperlukan.")

    logs = pd.concat(inference_logs, ignore_index=True)

    if logs.empty:
        raise ValueError("Gabungan inference logs kosong.")

    if logs["source_id"].nunique() != 1:
        raise ValueError(
            "Grouped comparison hanya menerima satu source_id."
        )

    if logs["model_version"].nunique() != 1:
        raise ValueError(
            "Grouped comparison tidak boleh mencampur model version."
        )

    if logs["transaction_id"].duplicated().any():
        raise ValueError(
            "transaction_id duplikat ditemukan antar batch."
        )

    if logs["pool_offset"].duplicated().any():
        raise ValueError(
            "pool_offset duplikat ditemukan antar batch."
        )

    batch_ids = sorted(logs["batch_id"].astype(int).unique().tolist())
    source_id = str(logs["source_id"].iloc[0])
    active_version = str(logs["model_version"].iloc[0])

    active_path = Path(active_model_path)
    candidate_path = Path(candidate_model_path)

    result = {
        "source_id": source_id,
        "batch_id": batch_ids[0] if len(batch_ids) == 1 else None,
        "batch_ids": batch_ids,
        "current_model_version": active_version,
        "candidate_model_version": None,
        "predicted_count": int(len(logs)),
        "matched_label_count": 0,
        "label_coverage": 0.0,
        "evaluation_period_utc": None,
        "current_metrics": None,
        "candidate_metrics": None,
        "candidate_training_mode": None,
        "comparison_status": "pending",
        "eligible_for_decision": False,
        "decision": "hold",
        "reason": None,
    }

    # Validate each batch independently before aggregation.
    batch_evaluations = []

    for batch_id in batch_ids:
        batch_log = logs[
            logs["batch_id"].astype(int) == batch_id
        ].copy()

        batch_result = evaluate(batch_log, actual_labels)
        batch_evaluations.append(batch_result)

    matched_count = sum(
        item["matched_label_count"]
        for item in batch_evaluations
    )

    result["matched_label_count"] = int(matched_count)
    result["label_coverage"] = (
        float(matched_count / len(logs))
        if len(logs)
        else 0.0
    )

    if any(item["status"] == "unknown_version" for item in batch_evaluations):
        result["comparison_status"] = "unknown_version"
        result["reason"] = (
            "Model version tidak diketahui. Group comparison ditahan."
        )

        if output_path is not None:
            _save_json_atomic(result, output_path)

        return result

    if active_version == "demo-v1":
        result["comparison_status"] = "simulation_only"
        result["reason"] = (
            "Inference log menggunakan demo-v1, bukan identitas "
            "artifact active model yang terverifikasi."
        )

        if output_path is not None:
            _save_json_atomic(result, output_path)

        return result

    if any(
        item["status"] == "waiting_labels"
        for item in batch_evaluations
    ):
        result["comparison_status"] = "waiting_labels"
        result["reason"] = (
            "Satu atau lebih batch belum memiliki actual labels lengkap."
        )

        if output_path is not None:
            _save_json_atomic(result, output_path)

        return result

    if any(
        item["status"] not in {"evaluated", "insufficient_classes"}
        for item in batch_evaluations
    ):
        result["comparison_status"] = "evaluation_blocked"
        result["reason"] = (
            "Satu atau lebih batch tidak memenuhi validasi evaluasi."
        )

        if output_path is not None:
            _save_json_atomic(result, output_path)

        return result

    # The active model identity must match the actual loaded artifact.
    active_hash = _sha256_file(active_path)
    candidate_hash = _sha256_file(candidate_path)

    if active_version != f"sha256:{active_hash}":
        raise ValueError(
            "Model version inference log tidak cocok dengan "
            "SHA-256 active model artifact."
        )

    active_model = joblib.load(active_path)
    candidate_model = joblib.load(candidate_path)

    _validate_model(active_model, "Active model")
    _validate_model(candidate_model, "Candidate model")

    # Merge labels once for the entire group.
    matched = logs.merge(
        actual_labels,
        on="transaction_id",
        how="inner",
        validate="one_to_one",
    )

    if len(matched) != len(logs):
        raise ValueError(
            "Grouped comparison membutuhkan actual labels lengkap."
        )

    # Verify that every candidate comparison transaction is outside
    # the candidate training area.
    candidate_metadata = _load_candidate_metadata(candidate_path)
    replay_metadata = candidate_metadata.get("replay_metadata") or {}

    candidate_verified = (
        candidate_metadata["training_mode"]
        == "historical_plus_labelled_replay"
        and candidate_metadata["data_lineage_verified"] is True
        and candidate_metadata["incoming_labelled_rows_used"] > 0
        and candidate_metadata["independent_evaluation_status"]
        == "ready_for_comparison"
        and candidate_metadata["eligible_for_comparison"] is True
        and bool(replay_metadata)
    )

    if candidate_verified:
        if replay_metadata.get("source_id") != source_id:
            raise ValueError(
                "Candidate dan comparison holdout memiliki source_id berbeda."
            )

        boundary = replay_metadata.get("replay_training_boundary")

        if not isinstance(boundary, int) or isinstance(boundary, bool):
            raise ValueError(
                "replay_training_boundary tidak valid."
            )

        if (logs["pool_offset"] < boundary).any():
            raise ValueError(
                "Comparison holdout overlap dengan area training candidate."
            )

        if replay_metadata.get("holdout_label_coverage") != 1.0:
            candidate_verified = False

    X = matched.loc[:, MODEL_FEATURES].copy()
    y_true = matched["actual_label"].astype(int)

    # Active predictions are the original predictions recorded by FastAPI.
    current_metrics = _calculate_metrics(
        y_true,
        matched["prediction"].astype(int).to_numpy(),
        matched["fraud_probability"].astype(float).to_numpy(),
    )

    # Candidate predicts the same transactions.
    candidate_prediction = np.asarray(candidate_model.predict(X))

    if not np.isin(candidate_prediction, [0, 1]).all():
        raise ValueError(
            "Candidate menghasilkan prediksi di luar 0 dan 1."
        )

    candidate_probability = _positive_probability(
        candidate_model,
        X,
    )

    candidate_metrics = _calculate_metrics(
        y_true,
        candidate_prediction.astype(int),
        candidate_probability,
    )

    timestamps = pd.to_datetime(
        matched["predicted_at_utc"],
        utc=True,
    )

    if candidate_verified:
        comparison_status = "comparison_completed"
        eligible_for_decision = True
        decision = "pending_policy"
        reason = (
            "Grouped comparison selesai. Semua batch menggunakan source_id "
            "dan model_version yang sama. Hasil siap diperiksa oleh "
            "decision policy."
        )
    else:
        comparison_status = "candidate_unverified"
        eligible_for_decision = False
        decision = "hold"
        reason = (
            "Metrik berhasil dihitung, tetapi candidate belum memenuhi "
            "persyaratan data lineage atau independent holdout."
        )

    result.update({
        "candidate_model_version": f"sha256:{candidate_hash}",
        "evaluation_period_utc": {
            "start": timestamps.min().isoformat(),
            "end": timestamps.max().isoformat(),
        },
        "current_metrics": current_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_training_mode": candidate_metadata["training_mode"],
        "comparison_status": comparison_status,
        "eligible_for_decision": eligible_for_decision,
        "decision": decision,
        "reason": reason,
    })

    if output_path is not None:
        _save_json_atomic(result, output_path)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare active and candidate fraud detection models."
    )

    parser.add_argument("--inference-log", type=Path, required=True)
    parser.add_argument("--actual-labels", type=Path, required=True)
    parser.add_argument("--active-model", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    inference_log = pd.read_csv(args.inference_log, encoding="utf-8")
    actual_labels = pd.read_csv(args.actual_labels, encoding="utf-8")

    result = compare_models(
        inference_log=inference_log,
        actual_labels=actual_labels,
        active_model_path=args.active_model,
        candidate_model_path=args.candidate_model,
        output_path=args.output,
    )

    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
