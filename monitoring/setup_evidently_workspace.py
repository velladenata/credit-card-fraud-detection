
from pathlib import Path
from evidently.ui.workspace import Workspace


# Lokasi repository
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Lokasi workspace Evidently
WORKSPACE_PATH = (
    PROJECT_ROOT
    / "monitoring"
    / "evidently_workspace"
)

# Buat local workspace
workspace = Workspace.create(
    str(WORKSPACE_PATH)
)

# Buat project monitoring
project = workspace.create_project(
    "Credit Card Fraud - Data Drift Monitoring"
)

project.description = (
    "Monitoring perubahan distribusi data "
    "pada proyek Credit Card Fraud Detection."
)

project.save()

# Simpan Project ID agar dapat digunakan
# oleh script monitoring berikutnya
project_id_path = (
    PROJECT_ROOT
    / "monitoring"
    / "evidently_project_id.txt"
)

project_id_path.write_text(
    str(project.id),
    encoding="utf-8"
)

print("=" * 50)
print("EVIDENTLY WORKSPACE CREATED")
print("=" * 50)

print(f"Workspace: {WORKSPACE_PATH}")
print(f"Project name: {project.name}")
print(f"Project ID: {project.id}")
