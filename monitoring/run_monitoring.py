import math
import re

from monitoring.data_drift import (
    BATCH_SIZE,
    analyze_batch,
    load_monitoring_data,
    split_monitoring_data,
)
from monitoring.dashboard import (
    configure_dashboard,
    get_or_create_project,
)

BATCH_PATTERN = re.compile(r"^batch_(\d+)$")

def get_available_batch_count() -> int:
    """Calculate the number of available batches."""
    data = load_monitoring_data()
    _, current_pool = split_monitoring_data(data)

    if current_pool.empty:
        return 0

    return math.ceil(len(current_pool) / BATCH_SIZE)

def get_processed_batches(workspace, project_id) -> set[int]:
    """Read previously processed batch numbers from Evidently reports."""
    processed_batches = set()

    run_ids = workspace.list_runs(project_id)

    for run_id in run_ids:
        snapshot = workspace.get_run(project_id, run_id)

        if snapshot is None:
            continue

        match = BATCH_PATTERN.fullmatch(snapshot.name or "")

        if not match:
            print(
                "WARNING: Ignoring report with unrecognized name:",
                snapshot.name,
            )
            continue

        batch_number = int(match.group(1))

        if batch_number in processed_batches:
            raise RuntimeError(
                f"Duplicate report found for batch {batch_number}."
            )

        processed_batches.add(batch_number)

    return processed_batches

def find_next_batch(
    available_batches: int,
    processed_batches: set[int],
):
    """Return the first available batch that has not been processed."""
    for batch_number in range(1, available_batches + 1):
        if batch_number not in processed_batches:
            return batch_number

    return None

def main():
    print("=" * 60)
    print("AUTOMATED DATA DRIFT MONITORING")
    print("=" * 60)

    # Connect to the existing simplified Evidently workspace.
    workspace, project = get_or_create_project()

    # Calculate available batches from the current dataset.
    available_batches = get_available_batch_count()

    if available_batches == 0:
        raise RuntimeError("No monitoring batches are available.")

    # Read previously saved reports.
    processed_batches = get_processed_batches(
        workspace,
        project.id,
    )

    print(f"Available batches : {available_batches}")
    print(f"Processed batches : {len(processed_batches)}")

    existing_names = [
        f"batch_{number:03d}"
        for number in sorted(processed_batches)
    ]
    print(f"Existing reports  : {existing_names}")

    # Select the first missing batch.
    next_batch = find_next_batch(
        available_batches,
        processed_batches,
    )

    if next_batch is None:
        configure_dashboard(project)

        print("\nAll available batches have been processed.")
        print("No new report was generated.")
        return

    print(f"\nNext batch       : batch_{next_batch:03d}")

    # Analyze the selected batch.
    batch_id, snapshot = analyze_batch(next_batch)

    expected_batch_id = f"batch_{next_batch:03d}"

    if batch_id != expected_batch_id:
        raise ValueError(
            f"Unexpected batch ID: {batch_id}. "
            f"Expected: {expected_batch_id}."
        )

    if snapshot is None:
        raise ValueError("The monitoring snapshot is empty.")

    # Save the new snapshot into the existing workspace.
    workspace.add_run(
        project_id=project.id,
        run=snapshot,
        include_data=False,
        name=batch_id,
    )

    # Update the dashboard panels.
    configure_dashboard(project)

    print("\n" + "=" * 60)
    print("AUTOMATED MONITORING COMPLETED")
    print("=" * 60)
    print(f"Processed batch : {batch_id}")
    print(f"Project         : {project.name}")
    print(f"Total reports   : {len(processed_batches) + 1}")
    print("Dashboard       : Updated")

if __name__ == "__main__":
    main()