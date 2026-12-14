import re
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from app.preprocessing import MODEL_FEATURES
from monitoring.data_drift import load_monitoring_data, split_monitoring_data
from monitoring.dashboard import get_or_create_project, configure_dashboard

INCOMING_DIR = Path(__file__).resolve().parent / "incoming"
FILE_PATTERN = re.compile(r"^batch_(\d+)_simulated\.csv$")
REPORT_PATTERN = re.compile(r"^incoming_batch_(\d+)$")

def get_processed_batches(workspace, project_id):
    """Get incoming batches that already have saved reports."""
    processed = set()

    for run_id in workspace.list_runs(project_id):
        snapshot = workspace.get_run(project_id, run_id)

        if snapshot:
            match = REPORT_PATTERN.fullmatch(snapshot.name or "")
            if match:
                processed.add(int(match.group(1)))

    return processed

def load_incoming_data(path):
    """Load and validate incoming CSV data."""
    data = pd.read_csv(path)

    if set(data.columns) != set(MODEL_FEATURES):
        raise ValueError(f"Invalid columns in {path.name}.")

    data = data[MODEL_FEATURES]

    if data.empty or data.isna().any().any():
        raise ValueError(f"Empty data or missing values in {path.name}.")

    if not all(pd.api.types.is_numeric_dtype(data[col]) for col in MODEL_FEATURES):
        raise ValueError(f"Non-numeric features found in {path.name}.")

    return data

def main():
    print("=" * 60)
    print("AUTOMATED INCOMING DATA DRIFT MONITORING")
    print("=" * 60)

    workspace, project = get_or_create_project()
    processed = get_processed_batches(workspace, project.id)

    incoming_files = []

    for path in INCOMING_DIR.glob("batch_*_simulated.csv"):
        match = FILE_PATTERN.fullmatch(path.name)
        if match:
            incoming_files.append((int(match.group(1)), path))

    incoming_files.sort(key=lambda item: item[0])

    reference, _ = split_monitoring_data(load_monitoring_data())
    new_reports = 0

    for batch_number, path in incoming_files:
        if batch_number in processed:
            continue

        report_id = f"incoming_batch_{batch_number:03d}"

        print(f"\nProcessing: {path.name}")

        current = load_incoming_data(path)

        report = Report([DataDriftPreset()])
        snapshot = report.run(
            current_data=current,
            reference_data=reference,
        )

        workspace.add_run(
            project_id=project.id,
            run=snapshot,
            include_data=False,
            name=report_id,
        )

        processed.add(batch_number)
        new_reports += 1

        print(f"Saved: {report_id}")

    if new_reports:
        configure_dashboard(project)

    print("\n" + "=" * 60)
    print("INCOMING MONITORING COMPLETED")
    print("=" * 60)
    print(f"New reports: {new_reports}")
    print(f"Total incoming reports: {len(processed)}")
    print("Dashboard:", "Updated" if new_reports else "Unchanged")

    if new_reports == 0:
        print("No new incoming batches to process.")

if __name__ == "__main__":
    main()