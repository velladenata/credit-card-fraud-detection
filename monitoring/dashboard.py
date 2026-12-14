# Create and update the simplified Evidently data-drift dashboard.
from pathlib import Path
import argparse
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import counter_panel, line_plot_panel
from evidently.ui.workspace import Workspace

if __package__:
    from .data_drift import analyze_batch
else:
    from data_drift import analyze_batch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONITORING_DIR = PROJECT_ROOT / "monitoring"

# Keep the simplified implementation completely separate from the old one.
WORKSPACE_PATH = MONITORING_DIR / "evidently_workspace_simple"
PROJECT_ID_PATH = MONITORING_DIR / "evidently_project_id_simple.txt"

PROJECT_NAME = "Credit Card Fraud - Simplified Data Drift Monitoring"
PROJECT_DESCRIPTION = (
    "Simplified monitoring dashboard for changes in credit-card transaction "
    "feature distributions. Each monitoring batch is compared against the "
    "same reference data."
)

# ---------------------------------------------------------------------------
# Workspace and project
# ---------------------------------------------------------------------------

def get_or_create_project():

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)

    if WORKSPACE_PATH.exists():
        workspace = Workspace(str(WORKSPACE_PATH))
    else:
        workspace = Workspace.create(str(WORKSPACE_PATH))

    if PROJECT_ID_PATH.exists():
        project_id = PROJECT_ID_PATH.read_text(encoding="utf-8").strip()
        if not project_id:
            raise ValueError(
                f"Project ID file is empty: {PROJECT_ID_PATH}. "
                "Do not delete or replace the old workspace; inspect this "
                "new simplified workspace before repairing its ID file."
            )

        project = workspace.get_project(project_id)
        return workspace, project

    # Create a project only when this simplified project has no saved ID.
    project = workspace.create_project(PROJECT_NAME)
    project.description = PROJECT_DESCRIPTION
    project.save()

    PROJECT_ID_PATH.write_text(str(project.id), encoding="utf-8")
    return workspace, project

# ---------------------------------------------------------------------------
# Dashboard configuration
# ---------------------------------------------------------------------------

def configure_dashboard(project):

    dashboard = project.dashboard

    # This clears panels only in the new simplified project.
    dashboard.clear_dashboard()

    drift_share = PanelMetric(
        legend="Drift share",
        metric="DriftedColumnsCount",
        metric_labels={"value_type": "share"},
    )

    drift_count = PanelMetric(
        legend="Drifted features",
        metric="DriftedColumnsCount",
        metric_labels={"value_type": "count"},
    )

    dashboard.add_panel(
        counter_panel(
            title="Latest Drift Share",
            values=[drift_share],
            description=(
                "Proportion of monitored features detected as drifted. "
                "For example, 0.60 represents 60%."
            ),
            size="half",
            aggregation="last",
        )
    )

    dashboard.add_panel(
        counter_panel(
            title="Latest Drifted Features",
            values=[drift_count],
            description=(
                "Number of monitored features whose distributions were "
                "detected as drifted in the latest report."
            ),
            size="half",
            aggregation="last",
        )
    )

    dashboard.add_panel(
        line_plot_panel(
            title="Drift Share Across Monitoring Batches",
            values=[drift_share],
            description=(
                "Drift-share trend across saved monitoring reports. "
                "The horizontal axis uses report timestamps, not the "
                "transaction Time feature."
            ),
            size="full",
        )
    )

    project.save()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze one historical batch and update the simplified "
            "Evidently dashboard."
        )
    )
    parser.add_argument(
        "--batch",
        type=int,
        required=True,
        help="Batch number (starts at 1), for example: --batch 1",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.batch < 1:
        raise ValueError("Batch number must be 1 or greater.")

    expected_batch_id = f"batch_{args.batch:03d}"

    print("=" * 60)
    print("SIMPLIFIED DATA DRIFT DASHBOARD")
    print("=" * 60)
    print(f"Requested batch : {args.batch}")
    print(f"Workspace       : {WORKSPACE_PATH}")

    # It must not create a workspace or store the snapshot itself.
    batch_id, snapshot = analyze_batch(args.batch)

    if batch_id != expected_batch_id:
        raise ValueError(
            "Unexpected batch ID returned by analyze_batch(): "
            f"expected '{expected_batch_id}', received '{batch_id}'."
        )

    if snapshot is None:
        raise ValueError("analyze_batch() returned an empty snapshot.")

    # Store the returned snapshot in the dedicated simplified workspace.
    workspace, project = get_or_create_project()
    workspace.add_run(
        project_id=project.id,
        run=snapshot,
        include_data=False,
        name=batch_id,
    )

    # Refresh only this simplified project's dashboard panels.
    configure_dashboard(project)

    print("\n" + "=" * 60)
    print("DASHBOARD UPDATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Project         : {project.name}")
    print(f"Project ID      : {project.id}")
    print(f"Saved batch     : {batch_id}")
    print(f"Workspace       : {WORKSPACE_PATH}")
    print("Dashboard panels: 3")
    print("\nStart the Evidently UI with:")
    print(
        "evidently ui --workspace "
        f"{WORKSPACE_PATH.relative_to(PROJECT_ROOT).as_posix()} --port 8080"
    )
    print("Then open http://localhost:8080")


if __name__ == "__main__":
    main()