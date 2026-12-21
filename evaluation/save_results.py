import json
from pathlib import Path
from typing import Any


def save_evaluation_result(
    result: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """
    Save an evaluation result as an atomic JSON file.
    """
    required_fields = {
        "source_id",
        "batch_id",
        "model_version",
        "evaluation_timestamp_utc",
        "predicted_count",
        "matched_label_count",
        "unmatched_prediction_count",
        "label_coverage",
        "fraud_actual_count",
        "confusion_matrix",
        "metrics",
        "status",
        "eligible_for_comparison",
    }

    missing_fields = required_fields - set(result.keys())

    if missing_fields:
        raise ValueError(
            f"Evaluation result missing fields: {sorted(missing_fields)}"
        )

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
