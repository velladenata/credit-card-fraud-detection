"""Laporan drift per sesi. Satu proses penulis untuk setiap sesi.

    python -m monitoring.replay_monitor --batch-id 1
    python -m monitoring.replay_monitor --batch-id 1 --dashboard
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.preprocessing import MODEL_FEATURES
from monitoring.replay_session import current_session
from scripts.save_replay import atomic_write, batch_paths, digest, read_state, save_batch
from scripts.simulate_transactions import DATASET, load_pool


def open_project(session, source):
    from evidently.ui.workspace import Workspace

    workspace = Workspace(str(session / "evidently_workspace"))
    marker = session / "evidently_project_id.txt"
    description = f"replay_id={session.name} | source_id={source}"
    projects = workspace.list_projects()
    if len(projects) > 1:
        raise ValueError("Workspace sesi memiliki lebih dari satu project.")
    if projects:
        project = projects[0]
        if project.description != description:
            raise ValueError("Project Evidently berasal dari sesi atau dataset berbeda.")
    elif marker.exists():
        raise ValueError("Workspace kosong tetapi ID project sudah ada. Periksa lokasi.")
    else:
        project = workspace.create_project(f"Fraud replay - {session.name}", description=description)
    if marker.exists():
        if marker.read_text(encoding="utf-8").strip() != str(project.id):
            raise ValueError("ID project berbeda. Periksa lokasi workspace.")
    else:
        atomic_write(marker, lambda f: f.write(str(project.id)))
    return workspace, project


def report_index(workspace, project_id, session, source, hashes):
    """Baca laporan yang benar-benar tersimpan, termasuk setelah proses terhenti."""
    numbers = set()
    for run_id in workspace.list_runs(project_id):
        run = workspace.get_run(project_id, run_id)
        if run is None:
            raise ValueError("Laporan tidak bisa dibaca.")
        match = re.fullmatch(r"incoming_batch_(\d+)", run.name or "")
        if not match:
            raise ValueError("Ada laporan di luar format replay pada project ini.")
        n = int(match.group(1))
        meta = run.metadata
        if (meta.get("source_id") != source or meta.get("replay_id") != session.name
                or meta.get("batch_id") != str(n) or str(n) not in hashes
                or meta.get("log_sha256") != hashes[str(n)]):
            raise ValueError(f"Identitas laporan batch {n} tidak sesuai checkpoint.")
        if n in numbers:
            raise ValueError(f"Laporan batch {n} terduplikasi. Periksa workspace.")
        numbers.add(n)
    return numbers


def next_action(last, completed, pool_size, next_offset):
    """Prioritaskan laporan tertunda sebelum mengambil batch prediksi baru."""
    for n in range(1, last + 1):
        if n not in completed:
            return "MONITOR", n
    if next_offset >= pool_size:
        return "DONE", None
    return "READY", last + 1


def monitor(session, csv_path, number, dashboard=False):
    if number < 1:
        raise ValueError("Nomor batch dimulai dari 1.")
    source, split, pool = load_pool(csv_path)
    log_path, input_path = batch_paths(session, number)
    if not log_path.is_file():
        raise ValueError(f"Log batch {number} belum ada. Tidak memanggil API.")
    # client=None mencegah prediksi. Bila perlu, pulihkan CSV fitur dari log lengkap.
    save_batch(session, source, pool, number, client=None)
    state = session / "checkpoints" / "state.json"
    last, hashes = read_state(state, session, source, len(pool))
    workspace, project = open_project(session, source)
    completed = report_index(workspace, project.id, session, source, hashes)
    report_name = f"incoming_batch_{number:03d}"
    print("Sesi:", session.name, "| Project ID:", project.id)
    print("Laporan:", report_name)
    new = 0

    if number in completed:
        print("Laporan sudah tersedia. Analisis dilewati.")
    else:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        from monitoring.run_incoming_monitoring import load_incoming_data
        from monitoring.data_drift import split_monitoring_data

        reference, _ = split_monitoring_data(pd.read_csv(csv_path, usecols=MODEL_FEATURES))
        reference = reference[MODEL_FEATURES]
        current = load_incoming_data(input_path)
        if len(reference) != split or digest(csv_path) != source:
            raise ValueError("Dataset berubah saat menyiapkan reference.")
        if not all(np.isfinite(df.to_numpy(dtype=float)).all() for df in (reference, current)):
            raise ValueError("Ada fitur yang tidak valid.")
        print("Reference:", reference.shape, "| Current:", current.shape)
        metadata = dict(replay_id=session.name, source_id=source, batch_id=str(number),
                        log_sha256=hashes[str(number)])
        snapshot = Report([DataDriftPreset()]).run(
            reference_data=reference, current_data=current, metadata=metadata,
        )
        for metric in snapshot.dict()["metrics"]:
            if metric["metric_name"].startswith("DriftedColumnsCount"):
                value = metric["value"]
                print(f"Fitur drift: {int(value['count'])}/{len(MODEL_FEATURES)} "
                      f"({value['share']:.2%})")
        workspace.add_run(project_id=project.id, run=snapshot, include_data=False,
                          name=report_name)
        completed = report_index(workspace, project.id, session, source, hashes)
        if number not in completed:
            raise ValueError("Penyimpanan laporan belum terkonfirmasi.")
        new = 1

    if dashboard:
        from monitoring.dashboard import configure_dashboard
        configure_dashboard(project)
        print("Panel dashboard replay diperbarui.")
    print(f"Laporan baru: {new} | Total: {len(completed)}")
    from scripts.simulate_transactions import BATCH_SIZE
    action, n = next_action(last, completed, len(pool), min(last * BATCH_SIZE, len(pool)))
    print("Status berikutnya:", action, f"{n:03d}" if n else "")
    print("Tidak ada batch baru yang dikirim ke API.")
    return new


def main():
    parser = argparse.ArgumentParser(description="Monitor satu batch yang memiliki log.")
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--csv", type=Path, default=DATASET)
    parser.add_argument("--dashboard", action="store_true",
                        help="Susun ulang panel bawaan di project khusus replay ini.")
    args = parser.parse_args()
    monitor(current_session(), args.csv, args.batch_id, args.dashboard)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Monitoring dihentikan: {exc}") from exc
