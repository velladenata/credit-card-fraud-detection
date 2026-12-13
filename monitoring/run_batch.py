
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import Workspace


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = (
    ROOT / "data" / "processed" / "creditcard_processed.csv"
)

WORKSPACE_PATH = ROOT / "monitoring" / "evidently_workspace"

PROJECT_ID_PATH = (
    ROOT / "monitoring" / "evidently_project_id.txt"
)

OUTPUT_DIR = ROOT / "monitoring" / "reports"

HISTORY_PATH = OUTPUT_DIR / "monitoring_history.csv"

FEATURE_HISTORY_PATH = (
    OUTPUT_DIR / "feature_drift_history.csv"
)

REFERENCE_FRACTION = 0.80


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def calculate_file_hash(path):
    """Calculate SHA256 hash of an incoming CSV file."""

    hasher = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def load_reference_data():
    """Load the original reference dataset."""

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(REFERENCE_PATH)

    df = pd.read_csv(REFERENCE_PATH)

    df = df.sort_values("Time").reset_index(drop=True)

    if "Class" not in df.columns:
        raise ValueError("Class column not found in reference data.")

    features = df.drop(columns=["Class"])

    split_index = int(
        len(features) * REFERENCE_FRACTION
    )

    reference = features.iloc[:split_index].copy()

    return reference



def load_incoming_data(path, reference):
    """Load and validate one incoming batch."""

    incoming = pd.read_csv(path)

    # 1. Check empty dataset
    if incoming.empty:
        raise ValueError("Incoming batch is empty.")

    # 2. Validate optional target column
    if "Class" in incoming.columns:

        labels = pd.to_numeric(
            incoming["Class"],
            errors="coerce"
        )

        if labels.isna().any():
            raise ValueError(
                "Class contains missing or invalid values."
            )

        if not labels.isin([0, 1]).all():
            raise ValueError(
                "Class must contain only 0 or 1."
            )

        incoming = incoming.drop(columns=["Class"])

    # 3. Check feature schema
    missing = set(reference.columns) - set(incoming.columns)
    extra = set(incoming.columns) - set(reference.columns)

    if missing or extra:
        raise ValueError(
            f"Feature mismatch. Missing: {missing}; Extra: {extra}"
        )

    # 4. Keep exactly the same feature order
    incoming = incoming[reference.columns].copy()

    # 5. Validate numeric data and missing values
    for column in incoming.columns:

        incoming[column] = pd.to_numeric(
            incoming[column],
            errors="coerce"
        )

        if incoming[column].isna().any():
            raise ValueError(
                f"Missing or invalid values found in {column}."
            )

    # 6. Check infinity values
    values = incoming.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Incoming batch contains Infinity values."
        )

    # 7. Check duplicate rows
    duplicate_count = incoming.duplicated().sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate rows."
        )

    # 8. Validate Time
    if "Time" not in incoming.columns:
        raise ValueError("Time column not found.")

    if (incoming["Time"] < 0).any():
        raise ValueError("Time cannot be negative.")

    # 9. Sort chronologically
    incoming = incoming.sort_values(
        "Time"
    ).reset_index(drop=True)

    print("\nInput Data Validation:")
    print("Schema validation : PASSED")
    print("Missing values    : PASSED")
    print("Numeric validation: PASSED")
    print("Infinity check    : PASSED")
    print("Duplicate check   : PASSED")

    return incoming


def extract_drift_results(json_path, batch_id):
    """Extract overall and individual feature drift metrics."""

    with open(json_path, "r", encoding="utf-8") as file:
        report_data = json.load(file)

    metrics = report_data.get("metrics", [])

    overall = next(
        (
            metric for metric in metrics
            if metric.get("metric_name", "").startswith(
                "DriftedColumnsCount"
            )
        ),
        None
    )

    if overall is None:
        raise ValueError("DriftedColumnsCount not found.")

    overall_value = overall["value"]
    threshold = float(overall["config"]["drift_share"])

    drifted_count = int(overall_value["count"])
    share = float(overall_value["share"])

    feature_records = []
    drifted_features = []

    for metric in metrics:

        if not metric.get("metric_name", "").startswith("ValueDrift("):
            continue

        config = metric["config"]

        feature = config["column"]
        score = float(metric["value"])
        feature_threshold = float(config["threshold"])

        detected = score > feature_threshold

        if detected:
            drifted_features.append(feature)

        feature_records.append({
            "batch_id": batch_id,
            "feature": feature,
            "drift_score": score,
            "threshold": feature_threshold,
            "drift_status": (
                "DETECTED" if detected else "NOT_DETECTED"
            ),
            "stat_test": config.get("method", "Unknown")
        })

    summary = {
        "batch_id": batch_id,
        "run_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "drift_status": (
            "DETECTED" if share > threshold else "NOT_DETECTED"
        ),
        "drifted_columns": drifted_count,
        "total_columns": len(feature_records),
        "drift_share": share,
        "drift_share_percent": round(share * 100, 2),
        "dataset_drift_threshold": threshold,
        "drifted_features": "; ".join(drifted_features)
    }

    return summary, feature_records


# ==========================================
# MAIN BATCH MONITORING
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Run Data Drift Monitoring for one incoming batch."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to incoming transaction CSV."
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Unique batch ID, for example batch_007."
    )

    args = parser.parse_args()

    batch_id = args.name

    # Validate batch name
    if not batch_id.replace("_", "").isalnum():
        raise ValueError("Invalid batch ID.")

    input_path = Path(args.file)

    if not input_path.is_absolute():
        input_path = ROOT / input_path

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    html_path = OUTPUT_DIR / f"{batch_id}.html"
    json_path = OUTPUT_DIR / f"{batch_id}.json"

    # Check previous monitoring history
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            "Monitoring history not found. Run initial monitoring first."
        )

    history = pd.read_csv(HISTORY_PATH)

    if batch_id in history["batch_id"].astype(str).values:
        raise ValueError(
            f"{batch_id} has already been processed."
        )

    # Check duplicate file content
    file_hash = calculate_file_hash(input_path)

    if "input_sha256" in history.columns:
        previous_hashes = (
            history["input_sha256"].dropna().astype(str).values
        )

        if file_hash in previous_hashes:
            raise ValueError(
                "This incoming file has already been processed."
            )

    # Load fixed reference data
    reference = load_reference_data()

    # Load one incoming batch
    current = load_incoming_data(input_path, reference)

    print("=" * 50)
    print("INCREMENTAL DATA DRIFT MONITORING")
    print("=" * 50)

    print(f"Batch ID: {batch_id}")
    print(f"Reference rows: {len(reference)}")
    print(f"Incoming rows: {len(current)}")

    # Run Evidently
    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        current_data=current,
        reference_data=reference
    )

    # Save individual reports
    snapshot.save_html(str(html_path))
    snapshot.save_json(str(json_path))

    # Extract actual results
    summary, feature_records = extract_drift_results(
        json_path,
        batch_id
    )

    summary.update({
        "reference_rows": len(reference),
        "current_rows": len(current),
        "html_report": html_path.name,
        "json_report": json_path.name,
        "input_sha256": file_hash
    })

    # Add run to Evidently Workspace
    if not PROJECT_ID_PATH.exists():
        raise FileNotFoundError(PROJECT_ID_PATH)

    project_id = PROJECT_ID_PATH.read_text(
        encoding="utf-8"
    ).strip()

    workspace = Workspace(str(WORKSPACE_PATH))

    workspace.add_run(
        project_id=project_id,
        run=snapshot,
        include_data=False,
        name=batch_id
    )

    # Append summary history
    updated_history = pd.concat(
        [history, pd.DataFrame([summary])],
        ignore_index=True
    )

    updated_history.to_csv(
        HISTORY_PATH,
        index=False
    )

    # Append feature history
    new_features = pd.DataFrame(feature_records)

    if FEATURE_HISTORY_PATH.exists():
        old_features = pd.read_csv(FEATURE_HISTORY_PATH)

        new_features = pd.concat(
            [old_features, new_features],
            ignore_index=True
        )

    new_features.to_csv(
        FEATURE_HISTORY_PATH,
        index=False
    )

    print("\n" + "=" * 50)
    print("BATCH MONITORING COMPLETED")
    print("=" * 50)

    print(f"Batch: {batch_id}")
    print(f"Dataset drift: {summary['drift_status']}")
    print(
        f"Drifted features: "
        f"{summary['drifted_columns']}/"
        f"{summary['total_columns']}"
    )
    print(f"Drift share: {summary['drift_share_percent']}%")
    print(f"HTML report: {html_path}")
    print("Workspace: updated successfully")


if __name__ == "__main__":
    main()
