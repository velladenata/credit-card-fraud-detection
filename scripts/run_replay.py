"""Jalankan maksimal satu batch per proses. Gunakan satu penulis per sesi.

    python -m scripts.run_replay
    python -m scripts.run_replay --run --batch-id 2
    python -m scripts.run_replay --run

Tanpa --run hanya tampilkan rencana. Dengan --batch-id, pengulangan perintah
yang sudah selesai tidak akan memproses batch berikutnya. Untuk Jenkins,
aktifkan disableConcurrentBuilds dan jangan jalankan bersamaan secara manual.
"""
import argparse
import os
from pathlib import Path

import httpx

from monitoring.replay_monitor import monitor, next_action, open_project, report_index
from monitoring.replay_session import current_session
from scripts.save_replay import batch_paths, read_state, save_batch
from scripts.simulate_transactions import BATCH_SIZE, DATASET, load_pool


def plan(session, source, pool_size, requested=None):
    state = session / "checkpoints" / "state.json"
    last, hashes = read_state(state, session, source, pool_size)
    folder = session / "evidently_workspace"
    marker = session / "evidently_project_id.txt"
    completed = set()
    if marker.exists() or any(folder.iterdir()):
        workspace, project = open_project(session, source)
        completed = report_index(workspace, project.id, session, source, hashes)

    offset = min(last * BATCH_SIZE, pool_size)
    action, number = next_action(last, completed, pool_size, offset)
    if requested is not None:
        if requested in completed:
            return "SKIP", requested
        if requested != number:
            expected = f"{number:03d}" if number is not None else "DONE"
            raise ValueError(f"Batch tidak sesuai urutan. Status berikutnya: {expected}")
    if action == "READY":
        log, features = batch_paths(session, number)
        if log.is_file():
            # Pulih jika proses terhenti setelah log ditulis, sebelum checkpoint.
            return "MONITOR", number
        if features.exists():
            raise ValueError("CSV fitur ditemukan tanpa log pasangannya. Periksa sesi.")
    return action, number


def run_once(session, csv, api_url, execute=False, requested=None):
    source, _, pool = load_pool(csv)
    action, number = plan(session, source, len(pool), requested)
    print(f"Sesi: {session.name} | Replay pool: {len(pool)}")
    if action == "DONE":
        print("DONE - Semua batch sudah dilaporkan. Request API: 0")
        return
    print(f"Rencana: {action} {number:03d}")
    if action == "SKIP":
        print("Laporan sudah ada. Request API: 0")
        return
    if not execute:
        print("Preview selesai. Request API: 0. Log, checkpoint dan laporan tetap.")
        return
    if action == "READY":
        with httpx.Client(base_url=api_url, timeout=60.0, trust_env=False) as client:
            save_batch(session, source, pool, number, client)
    else:
        print("Lanjutkan monitoring dari log tersimpan. Request API: 0")
    # Tahap 7 memvalidasi ulang log, memulihkan CSV dan melewati laporan lama.
    monitor(session, csv, number)


def main():
    parser = argparse.ArgumentParser(description="Replay dan monitoring satu batch.")
    parser.add_argument("--run", action="store_true", help="Jalankan rencana satu kali.")
    parser.add_argument("--batch-id", type=int, help="Batasi eksekusi ke nomor ini.")
    parser.add_argument("--csv", type=Path, default=DATASET)
    parser.add_argument("--api-url", default=os.getenv("FRAUD_API_URL", "http://127.0.0.1:8001"))
    args = parser.parse_args()
    if args.batch_id is not None and args.batch_id < 1:
        parser.error("--batch-id harus positif")
    run_once(current_session(), args.csv, args.api_url, args.run, args.batch_id)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, httpx.HTTPError) as exc:
        raise SystemExit(f"Replay dihentikan: {exc}") from exc
