
from pathlib import Path
from datetime import datetime, timezone
import json
import math

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import Workspace


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "creditcard_processed.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "monitoring" / "reports"

WORKSPACE_PATH = (
    PROJECT_ROOT
    / "monitoring"
    / "evidently_workspace"
)

PROJECT_ID_PATH = (
    PROJECT_ROOT
    / "monitoring"
    / "evidently_project_id.txt"
)

REFERENCE_FRACTION = 0.80
BATCH_SIZE = 10_000


# ==========================================
# EXTRACT DRIFT RESULTS FROM JSON
# ==========================================

def extract_drift_results(json_path, batch_id):

    with open(json_path, "r", encoding="utf-8") as file:
        report_data = json.load(file)

    metrics = report_data.get("metrics", [])

    # Find overall dataset drift metric
    overall_metric = next(
        (
            metric for metric in metrics
            if metric.get("metric_name", "").startswith(
                "DriftedColumnsCount"
            )
        ),
        None
    )

    if overall_metric is None:
        raise ValueError(
            f"DriftedColumnsCount not found in {json_path}"
        )

    overall_value = overall_metric["value"]
    overall_config = overall_metric["config"]

    drifted_count = int(overall_value["count"])
    drift_share = float(overall_value["share"])

    dataset_threshold = float(
        overall_config.get("drift_share", 0.5)
    )

    total_features = 0
    drifted_features = []

    feature_records = []

    # Extract individual feature drift metrics
    for metric in metrics:

        metric_name = metric.get("metric_name", "")

        if not metric_name.startswith("ValueDrift("):
            continue

        config = metric["config"]

        column = config["column"]
        score = float(metric["value"])
        threshold = float(config["threshold"])

        is_drifted = score > threshold

        total_features += 1

        if is_drifted:
            drifted_features.append(column)

        feature_records.append({
            "batch_id": batch_id,
            "feature": column,
            "drift_score": score,
            "threshold": threshold,
            "drift_status": (
                "DETECTED" if is_drifted else "NOT_DETECTED"
            ),
            "stat_test": config.get("method", "Unknown")
        })

    if total_features == 0:
        raise ValueError(
            f"No ValueDrift metrics found in {json_path}"
        )

    # Determine overall dataset drift
    dataset_drift = drift_share > dataset_threshold

    summary = {
        "batch_id": batch_id,
        "run_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "drift_status": (
            "DETECTED" if dataset_drift else "NOT_DETECTED"
        ),
        "drifted_columns": drifted_count,
        "total_columns": total_features,
        "drift_share": drift_share,
        "drift_share_percent": round(
            drift_share * 100, 2
        ),
        "dataset_drift_threshold": dataset_threshold,
        "drifted_features": "; ".join(
            drifted_features
        )
    }

    return summary, feature_records


# ==========================================
# BATCH DATA DRIFT MONITORING
# ==========================================

def main():

    print("=" * 50)
    print("STARTING BATCH DATA DRIFT MONITORING")
    print("=" * 50)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"\nDataset loaded: {df.shape}")

    if "Time" not in df.columns:
        raise ValueError("Time column not found.")

    if "Class" not in df.columns:
        raise ValueError("Class column not found.")

    # Sort transactions chronologically
    df = df.sort_values("Time").reset_index(drop=True)

    # Remove target column from input features
    features = df.drop(columns=["Class"])

    # Split reference and current data
    split_index = int(
        len(features) * REFERENCE_FRACTION
    )

    reference_data = features.iloc[:split_index].copy()
    current_pool = features.iloc[split_index:].copy()

    total_batches = math.ceil(
        len(current_pool) / BATCH_SIZE
    )

    print(f"\nReference data: {len(reference_data)}")
    print(f"Current pool: {len(current_pool)}")
    print(f"Total batches: {total_batches}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Connect to existing Evidently Workspace
    if not PROJECT_ID_PATH.exists():
        raise FileNotFoundError(
            "Evidently Project ID file not found."
        )

    workspace = Workspace(str(WORKSPACE_PATH))

    project_id = PROJECT_ID_PATH.read_text(
        encoding="utf-8"
    ).strip()

    print(f"\nConnected to Evidently Project: {project_id}")

    history = []
    feature_history = []

    # Process each batch
    for batch_number, start in enumerate(
        range(0, len(current_pool), BATCH_SIZE),
        start=1
    ):

        end = start + BATCH_SIZE

        current_batch = current_pool.iloc[start:end].copy()

        batch_id = f"batch_{batch_number:03d}"

        print("\n" + "-" * 50)
        print(f"Monitoring {batch_id}")
        print(f"Transactions: {len(current_batch)}")

        # Run Evidently
        report = Report([
            DataDriftPreset()
        ])

        snapshot = report.run(
            current_data=current_batch,
            reference_data=reference_data
        )

        # Send snapshot to Evidently Workspace
        workspace.add_run(
            project_id=project_id,
            run=snapshot,
            include_data=False,
            name=batch_id
        )

        print(f"{batch_id} uploaded to Evidently Workspace.")

        # Save individual reports
        html_path = OUTPUT_DIR / f"{batch_id}.html"
        json_path = OUTPUT_DIR / f"{batch_id}.json"

        snapshot.save_html(str(html_path))
        snapshot.save_json(str(json_path))

        # Extract actual drift results
        summary, feature_records = extract_drift_results(
            json_path,
            batch_id
        )

        summary["reference_rows"] = len(reference_data)
        summary["current_rows"] = len(current_batch)
        summary["html_report"] = html_path.name
        summary["json_report"] = json_path.name

        history.append(summary)
        feature_history.extend(feature_records)

        # Display batch results
        print(f"Dataset drift: {summary['drift_status']}")
        print(
            f"Drifted features: "
            f"{summary['drifted_columns']}/"
            f"{summary['total_columns']}"
        )
        print(
            f"Drift share: "
            f"{summary['drift_share_percent']}%"
        )

        print(f"{batch_id} completed.")

    # Save summary history
    history_df = pd.DataFrame(history)

    history_path = OUTPUT_DIR / "monitoring_history.csv"

    history_df.to_csv(
        history_path,
        index=False
    )

    # Save detailed feature history
    feature_df = pd.DataFrame(feature_history)

    feature_path = OUTPUT_DIR / "feature_drift_history.csv"

    feature_df.to_csv(
        feature_path,
        index=False
    )

    print("\n" + "=" * 50)
    print("BATCH MONITORING COMPLETED")
    print("=" * 50)

    print(f"Total batches: {len(history_df)}")
    print(f"Summary history: {history_path}")
    print(f"Feature history: {feature_path}")

    print("\nMonitoring Summary:")
    print(
        history_df[
            [
                "batch_id",
                "drift_status",
                "drifted_columns",
                "drift_share_percent"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
