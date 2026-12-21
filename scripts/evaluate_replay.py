"""Evaluate a completed offline replay. No API calls or model promotion."""
import argparse
import json
import os
from pathlib import Path
from uuid import UUID

from evaluation.evaluate_model import evaluate
from evaluation.load_labels import (
    build_label_pool, load_actual_labels, load_inference_log, save_actual_labels,
)
from evaluation.save_results import save_evaluation_result
from retraining.run_retraining import run_retraining
from retraining.train_candidate import RANDOM_FOREST_PARAMS
from scripts.save_replay import batch_paths, digest, read_state
from scripts.simulate_transactions import BATCH_SIZE, DATASET

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "fraud_detection_model.joblib"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def report_numbers(session, source, hashes):
    # Read only the snapshots of the existing Evidently 0.7.23 project.
    marker = session / "evidently_project_id.txt"
    if not marker.is_file():
        return set()
    project = str(UUID(marker.read_text(encoding="utf-8").strip()))
    folder = session / "evidently_workspace" / project / "snapshots"
    found = set()
    for path in folder.glob("*.json"):
        with path.open(encoding="utf-8") as stream:
            report = json.load(stream)
        meta = report["metadata"]
        n = int(meta["batch_id"])
        require(n not in found and str(n) in hashes
                and report["name"] == f"incoming_batch_{n:03d}"
                and meta["replay_id"] == session.name and meta["source_id"] == source
                and meta["log_sha256"] == hashes[str(n)],
                f"Identitas laporan {n:03d} tidak cocok atau duplikat.")
        found.add(n)
    return found


def process(session, dataset, model, execute=False):
    state = session / "checkpoints" / "state.json"
    if not state.is_file():
        print("WAIT | checkpoint belum tersedia.")
        return None
    original_state = digest(state)
    source = digest(dataset)
    version = "sha256:" + digest(model)
    labels = build_label_pool(dataset)
    size = len(labels)
    last, hashes = read_state(state, session, source, size)
    total = (size + BATCH_SIZE - 1) // BATCH_SIZE
    if last < total:
        print(f"WAIT | batch {last}/{total}. Belum menjalankan evaluasi.")
        return None
    reports = report_numbers(session, source, hashes)
    if len(reports) < total:
        print(f"WAIT | laporan {len(reports)}/{total}. Tunggu monitoring selesai.")
        return None

    paths = [batch_paths(session, n)[0] for n in range(1, total + 1)]
    require(set(paths) == set(paths[0].parent.glob("inference_*.csv")),
            "Ada file inference di luar checkpoint.")
    require(not any((session / "logs").glob("inference_*.csv")), "Ada dua folder log aktif.")
    evaluated = []
    for n, path in enumerate(paths, 1):
        frame = load_inference_log(path)
        lo = (n - 1) * BATCH_SIZE
        hi = min(n * BATCH_SIZE, size)
        require(frame.pool_offset.tolist() == list(range(lo, hi))
                and frame.batch_id.eq(n).all() and frame.model_version.eq(version).all()
                and frame.source_id.eq(source).all(), f"Log atau versi model berbeda di batch {n}.")
        result = evaluate(frame, labels.iloc[lo:hi].reset_index(drop=True))
        require(result["label_coverage"] == 1.0, "Label belum lengkap.")
        evaluated.append(result)
    label_path = session / "labels" / "actual_from_replay.csv"
    # This demo explicitly derives delayed labels from the held-back Class column.
    require(not (set(label_path.parent.glob("*.csv")) - {label_path}),
            "Ada CSV label lain. Periksa sesi sebelum memakai label simulasi.")
    if label_path.exists():
        require(load_actual_labels(label_path).equals(labels), "Label yang ada berbeda.")
    require(digest(state) == original_state and digest(dataset) == source, "Sumber berubah.")
    boundary = size // 2
    print(f"READY | {session.name} | {total} batch | {len(reports)} laporan | {size} transaksi")
    print(f"Holdout: {size - boundary} | fraud aktual: {int(labels.actual_label.iloc[boundary:].sum())}")
    if not execute:
        print("PREVIEW | 0 request API. Tidak menulis hasil atau melatih model.")
        return None

    if not label_path.exists():
        save_actual_labels(labels, label_path)
    results = session / "evaluation" / "results"
    for result in evaluated:
        dest = results / f"batch_{result['batch_id']:03d}.json"
        if dest.exists():
            old = json.loads(dest.read_text(encoding="utf-8"))
            for key in set(old) | set(result):
                if key != "evaluation_timestamp_utc":
                    require(old.get(key) == result.get(key), f"Hasil berbeda di {dest}.")
        else:
            save_evaluation_result(result, dest)
    del labels, evaluated, frame
    # Single-process CLI. Share this setting with the runner's cache key.
    previous = RANDOM_FOREST_PARAMS["n_jobs"]
    try:
        RANDOM_FOREST_PARAMS["n_jobs"] = 1
        summary = run_retraining(
            processed_dataset_path=dataset, inference_log_paths=paths,
            actual_labels_path=label_path, active_model_path=model,
            replay_id=session.name, session_base_dir=session.parent,
            replay_training_fraction=0.5,
        )
    finally:
        RANDOM_FOREST_PARAMS["n_jobs"] = previous
    require(summary["status"] == "completed" and summary["promotion_status"] == "not_promoted"
            and summary["promotion_action"] == "none" and summary["active_model_version"] == version
            and summary["holdout_label_coverage"] == 1.0
            and summary["holdout_prediction_count"] == size - boundary
            and summary["incoming_labelled_rows_used"] == boundary
            and len(summary["decisions"]) == 1
            and summary["comparisons"][0]["comparison_status"] == "comparison_completed",
            "Periksa ringkasan retraining sebelum melanjutkan.")
    require(digest(state) == original_state and "sha256:" + digest(model) == version
            and digest(dataset) == source and read_state(state, session, source, size) == (last, hashes),
            "Dataset, checkpoint, log atau model berubah.")
    decision = summary["decisions"][0]
    print("Keputusan:", decision["decision"], "|", decision["reason"])
    print("PASS | Model aktif tetap. Tidak ada promosi.")
    print("Ringkasan:", session / "retraining/results/retraining_summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Tulis evaluasi dan jalankan retraining.")
    args = parser.parse_args()
    replay_id = os.getenv("REPLAY_ID", "demo_001")
    require(replay_id == "demo_001", "Job ini hanya untuk demo_001.")
    root = Path(os.getenv("RUNTIME_ROOT", ROOT / "runtime"))
    dataset = Path(os.getenv("REPLAY_CSV", DATASET))
    process(root / replay_id, dataset, MODEL, args.run)


if __name__ == "__main__":
    main()
