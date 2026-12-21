import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_POLICY = {
    "min_holdout_rows": 1000,
    "min_fraud_cases": 30,
    "min_f1_improvement": 0.01,
    "max_recall_drop": 0.01,
    "max_precision_drop": 0.02,
    "max_average_precision_drop": 0.01,
}


def _validate_metric(
    metrics: dict[str, Any],
    metric_name: str,
) -> float:
    value = metrics.get(metric_name)

    if value is None:
        raise ValueError(
            f"Metric {metric_name} tidak tersedia."
        )

    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Metric {metric_name} harus berupa angka."
        ) from exc

    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(
            f"Metric {metric_name} harus finite dan berada antara 0-1."
        )

    return value


def _hold_result(
    comparison: dict[str, Any],
    reason: str,
    policy: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "policy_version": "v1-provisional",
        "source_id": comparison.get("source_id"),
        "batch_id": comparison.get("batch_id"),
        "current_model_version": comparison.get(
            "current_model_version"
        ),
        "candidate_model_version": comparison.get(
            "candidate_model_version"
        ),
        "decision": "hold",
        "reason": reason,
        "eligible_for_decision": False,
        "human_approval_required": True,
        "promotion_action": "none",
        "policy_thresholds": policy.copy(),
        **extra,
    }


def decide_retraining(
    comparison: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate a completed model comparison.

    Possible decisions:
        recommend_candidate_for_review
        keep_current
        hold

    This policy never promotes or replaces an active model.
    """
    thresholds = {
        **DEFAULT_POLICY,
        **(policy or {}),
    }

    if thresholds["min_holdout_rows"] < 1:
        raise ValueError("min_holdout_rows harus minimal 1.")

    if thresholds["min_fraud_cases"] < 1:
        raise ValueError("min_fraud_cases harus minimal 1.")

    for key in [
        "min_f1_improvement",
        "max_recall_drop",
        "max_precision_drop",
        "max_average_precision_drop",
    ]:
        value = float(thresholds[key])

        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Policy threshold {key} tidak valid.")

        thresholds[key] = value

    # --------------------------------------------------------
    # 1. Validate comparison eligibility
    # --------------------------------------------------------

    if comparison.get("comparison_status") != "comparison_completed":
        return _hold_result(
            comparison,
            "Model comparison belum selesai atau belum terverifikasi.",
            thresholds,
        )

    if comparison.get("eligible_for_decision") is not True:
        return _hold_result(
            comparison,
            "Comparison belum memenuhi persyaratan data lineage.",
            thresholds,
        )

    if comparison.get("label_coverage") != 1.0:
        return _hold_result(
            comparison,
            "Actual labels belum lengkap.",
            thresholds,
        )

    # --------------------------------------------------------
    # 2. Validate holdout sample size
    # --------------------------------------------------------

    try:
        holdout_rows = int(comparison["matched_label_count"])
    except (KeyError, TypeError, ValueError):
        return _hold_result(
            comparison,
            "Jumlah matched labels tidak valid.",
            thresholds,
        )

    if holdout_rows < thresholds["min_holdout_rows"]:
        return _hold_result(
            comparison,
            "Jumlah transaksi independent holdout belum mencukupi.",
            thresholds,
            holdout_rows=holdout_rows,
        )

    current = comparison.get("current_metrics")
    candidate = comparison.get("candidate_metrics")

    if not isinstance(current, dict) or not isinstance(candidate, dict):
        return _hold_result(
            comparison,
            "Metrik active atau candidate tidak tersedia.",
            thresholds,
        )

    current_cm = current.get("confusion_matrix")
    candidate_cm = candidate.get("confusion_matrix")

    if not isinstance(current_cm, dict) or not isinstance(candidate_cm, dict):
        return _hold_result(
            comparison,
            "Confusion matrix tidak tersedia.",
            thresholds,
        )

    for matrix in [current_cm, candidate_cm]:
        if any(
            not isinstance(matrix.get(key), int)
            or isinstance(matrix.get(key), bool)
            or matrix[key] < 0
            for key in ["tn", "fp", "fn", "tp"]
        ):
            raise ValueError("Confusion matrix tidak valid.")

        if sum(matrix.values()) != holdout_rows:
            raise ValueError(
                "Jumlah confusion matrix tidak sesuai holdout rows."
            )

    fraud_cases = current_cm["tp"] + current_cm["fn"]
    legitimate_cases = current_cm["tn"] + current_cm["fp"]

    candidate_fraud_cases = (
        candidate_cm["tp"] + candidate_cm["fn"]
    )
    candidate_legitimate_cases = (
        candidate_cm["tn"] + candidate_cm["fp"]
    )

    if (
        candidate_fraud_cases != fraud_cases
        or candidate_legitimate_cases != legitimate_cases
    ):
        raise ValueError(
            "Confusion matrix active dan candidate tidak menggunakan "
            "distribusi actual labels holdout yang sama."
        )

    if fraud_cases < thresholds["min_fraud_cases"]:
        return _hold_result(
            comparison,
            "Jumlah actual fraud pada holdout belum mencukupi.",
            thresholds,
            holdout_rows=holdout_rows,
            holdout_fraud_cases=fraud_cases,
            holdout_legitimate_cases=legitimate_cases,
        )

    if legitimate_cases == 0:
        return _hold_result(
            comparison,
            "Holdout tidak memiliki kelas legitimate.",
            thresholds,
            holdout_rows=holdout_rows,
            holdout_fraud_cases=fraud_cases,
        )

    # --------------------------------------------------------
    # 3. Read and validate metrics
    # --------------------------------------------------------

    metric_names = [
        "precision",
        "recall",
        "f1_score",
        "average_precision",
    ]

    current_metrics = {
        name: _validate_metric(current, name)
        for name in metric_names
    }

    candidate_metrics = {
        name: _validate_metric(candidate, name)
        for name in metric_names
    }

    improvements = {
        name: candidate_metrics[name] - current_metrics[name]
        for name in metric_names
    }

    # --------------------------------------------------------
    # 4. Apply adoption criteria
    # --------------------------------------------------------

    f1_improved = (
        improvements["f1_score"]
        >= thresholds["min_f1_improvement"]
    )

    recall_acceptable = (
        improvements["recall"]
        >= -thresholds["max_recall_drop"]
    )

    precision_acceptable = (
        improvements["precision"]
        >= -thresholds["max_precision_drop"]
    )

    average_precision_acceptable = (
        improvements["average_precision"]
        >= -thresholds["max_average_precision_drop"]
    )

    requirements = {
        "f1_improved": f1_improved,
        "recall_acceptable": recall_acceptable,
        "precision_acceptable": precision_acceptable,
        "average_precision_acceptable": (
            average_precision_acceptable
        ),
    }

    passed = all(requirements.values())

    if passed:
        decision = "recommend_candidate_for_review"
        reason = (
            "Candidate memenuhi seluruh ambang kebijakan awal. "
            "Candidate direkomendasikan untuk human review, "
            "bukan promosi otomatis."
        )
    else:
        decision = "keep_current"
        reason = (
            "Candidate tidak memenuhi seluruh persyaratan peningkatan "
            "performa. Active model tetap dipertahankan."
        )

    return {
        "policy_version": "v1-provisional",
        "source_id": comparison.get("source_id"),
        "batch_id": comparison.get("batch_id"),
        "current_model_version": comparison.get(
            "current_model_version"
        ),
        "candidate_model_version": comparison.get(
            "candidate_model_version"
        ),
        "decision": decision,
        "reason": reason,
        "eligible_for_decision": True,
        "human_approval_required": True,
        "promotion_action": "none",
        "holdout_rows": holdout_rows,
        "holdout_fraud_cases": fraud_cases,
        "holdout_legitimate_cases": legitimate_cases,
        "label_coverage": comparison["label_coverage"],
        "current_metrics": current_metrics,
        "candidate_metrics": candidate_metrics,
        "metric_improvements": improvements,
        "requirements": requirements,
        "policy_thresholds": thresholds,
    }


def save_decision_result(
    result: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Save decision output atomically as JSON."""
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
