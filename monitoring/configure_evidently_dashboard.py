
from pathlib import Path

import pandas as pd

from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import (
    counter_panel,
    line_plot_panel,
    bar_plot_panel,
    text_panel,
)
from evidently.ui.workspace import Workspace


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

HISTORY_PATH = (
    PROJECT_ROOT
    / "monitoring"
    / "reports"
    / "monitoring_history.csv"
)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 50)
    print("UPDATING EVIDENTLY DASHBOARD")
    print("=" * 50)

    # 1. Load project ID
    if not PROJECT_ID_PATH.exists():
        raise FileNotFoundError("Project ID not found.")

    project_id = PROJECT_ID_PATH.read_text(
        encoding="utf-8"
    ).strip()

    # 2. Load monitoring history
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            "Monitoring history CSV not found."
        )

    history = pd.read_csv(HISTORY_PATH)

    if history.empty:
        raise ValueError("Monitoring history is empty.")

    latest = history.iloc[-1]

    # 3. Read latest monitoring results
    latest_batch = latest["batch_id"]
    latest_share = float(latest["drift_share"])
    latest_percent = float(
        latest["drift_share_percent"]
    )
    latest_count = int(latest["drifted_columns"])
    total_features = int(latest["total_columns"])

    threshold = float(
        latest["dataset_drift_threshold"]
    )

    latest_status = latest["drift_status"]

    # 4. Open existing workspace
    workspace = Workspace(str(WORKSPACE_PATH))

    project = workspace.get_project(project_id)

    dashboard = project.dashboard

    print(f"\nProject: {project.name}")
    print(f"Latest batch: {latest_batch}")
    print(f"Latest drift share: {latest_percent}%")

    # 5. Clear old dashboard panels only
    dashboard.clear_dashboard()

    print("\nOld dashboard panels cleared.")

    # 6. Define drift metrics
    drift_share = PanelMetric(
        legend="Drift share",
        metric="DriftedColumnsCount",
        metric_labels={
            "value_type": "share"
        }
    )

    drift_count = PanelMetric(
        legend="Drifted features",
        metric="DriftedColumnsCount",
        metric_labels={
            "value_type": "count"
        }
    )

    # 7. Add interpretation and threshold panel
    dashboard.add_panel(
        text_panel(
            title="Monitoring Interpretation & Threshold",
            description=(
                f"Dataset drift threshold: {threshold:.2f} "
                f"({threshold:.0%}). "
                f"Latest batch: {latest_batch}. "
                f"Drifted features: {latest_count}/{total_features}. "
                f"Drift share: {latest_share:.2f} "
                f"({latest_percent:.2f}%). "
                f"Current status: {latest_status}. "
                "Drift share is a proportion from 0 to 1; "
                "for example, 0.70 means approximately 70%."
            ),
            size="full",
        )
    )

    # 8. Latest drift share counter
    dashboard.add_panel(
        counter_panel(
            title="Latest Drift Share",
            values=[drift_share],
            description=(
                "Proportion of drifted features (0-1 scale). "
                "For example, 0.70 means 70%."
            ),
            size="half",
            aggregation="last",
        )
    )

    # 9. Latest drifted features counter
    dashboard.add_panel(
        counter_panel(
            title="Latest Drifted Features",
            values=[drift_count],
            description=(
                f"Number of drifted features out of "
                f"{total_features} monitored features."
            ),
            size="half",
            aggregation="last",
        )
    )

    # 10. Drift share trend
    dashboard.add_panel(
        line_plot_panel(
            title="Drift Share Across Monitoring Batches",
            values=[drift_share],
            description=(
                "Changes in the proportion of drifted features "
                "across chronological monitoring runs. "
                "The horizontal axis represents report timestamps."
            ),
            size="full",
        )
    )

    # 11. Drifted feature count trend
    dashboard.add_panel(
        bar_plot_panel(
            title="Drifted Features per Monitoring Batch",
            values=[drift_count],
            description=(
                "Number of features experiencing drift "
                "in each monitoring run."
            ),
            size="full",
        )
    )

    # 12. Save project
    project.save()

    print("\n" + "=" * 50)
    print("DASHBOARD UPDATED SUCCESSFULLY")
    print("=" * 50)

    print("Total dashboard panels: 4 + 1")
    print(f"Latest batch: {latest_batch}")
    print(f"Drift share: {latest_percent}%")
    print(f"Drifted features: {latest_count}/{total_features}")


if __name__ == "__main__":
    main()
