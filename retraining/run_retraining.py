import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.load_labels import (
    load_inference_log,
    load_actual_labels,
)
from retraining.data_pipeline import prepare_retraining_data
from retraining.train_candidate import RANDOM_FOREST_PARAMS, _fit_prepared_candidate
from retraining.compare_models import compare_model_group
from retraining.decision_policy import (
    DEFAULT_POLICY,
    decide_retraining,
    save_decision_result,
)
from retraining.session import (
    build_session_fingerprint,
    build_label_fingerprint,
    create_replay_workspace,
    load_session_manifest,
    save_session_manifest,
    validate_session_history,
)


def _write_json(
    result: dict[str, Any],
    output_path: str | Path,
) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temporary = target.with_name(target.name + ".tmp")

    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        temporary.replace(target)

    finally:
        if temporary.exists():
            temporary.unlink()

    return target


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Artifact tidak ditemukan: {path}")

    return hashlib.sha256(path.read_bytes()).hexdigest()



def _require_path_within(
    path: str | Path,
    directory: str | Path,
    description: str,
) -> Path:
    """Require a session input/output path to stay inside its owned folder."""
    resolved = Path(path).resolve()
    root = Path(directory).resolve()

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"{description} harus berada di dalam folder session: {root}"
        ) from exc

    return resolved


def _resolve_session_labels_path(
    supplied_path: str | Path | None,
    labels_dir: Path,
) -> Path | None:
    """Resolve one labels CSV in the active replay session."""
    if supplied_path is not None:
        return _require_path_within(
            supplied_path,
            labels_dir,
            "Actual labels",
        )

    candidates = sorted(labels_dir.glob("*.csv"))

    if not candidates:
        return None

    if len(candidates) > 1:
        raise ValueError(
            "Ditemukan lebih dari satu CSV label pada session. "
            "Tentukan satu file menggunakan --actual-labels."
        )

    return candidates[0]


def _read_labels_or_empty(
    labels_path: Path | None,
) -> pd.DataFrame:
    """Load labels if present; an absent or header-only file means waiting."""
    if labels_path is None or not labels_path.is_file():
        return pd.DataFrame(columns=["transaction_id", "actual_label"])

    try:
        raw = pd.read_csv(labels_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["transaction_id", "actual_label"])

    if raw.empty:
        required = {"transaction_id", "actual_label"}
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(
                f"Kolom labels tidak lengkap: {sorted(missing)}"
            )
        return pd.DataFrame(columns=["transaction_id", "actual_label"])

    return load_actual_labels(labels_path)


def _write_waiting_labels_summary(
    *,
    workspace,
    source_id: str,
    active_model_path: Path,
    fingerprint: dict,
    labels_path: Path | None,
    label_fingerprint: str | None,
    results_dir: Path,
    previous_manifest: dict,
) -> dict[str, Any]:
    """Persist an explicit waiting state without training a candidate."""
    active_version = (
        f"sha256:{_file_sha256(active_model_path)}"
        if active_model_path.is_file()
        else "unavailable"
    )

    summary = {
        "replay_id": workspace.replay_id,
        "source_id": source_id,
        "status": "waiting_labels",
        "reason": (
            "Actual labels belum tersedia atau file label belum berisi baris."
        ),
        "session_fingerprint": fingerprint["fingerprint"],
        "dataset_sha256": fingerprint["dataset_sha256"],
        "inference_log_sha256": fingerprint["inference_log_sha256"],
        "label_sha256": label_fingerprint,
        "active_model_version": active_version,
        "candidate_model_version": None,
        "candidate_training_mode": None,
        "training_rows_total": 0,
        "incoming_labelled_rows_used": 0,
        "holdout_prediction_count": 0,
        "holdout_labelled_count": 0,
        "holdout_label_coverage": 0.0,
        "candidate_eligible_for_comparison": False,
        "comparison_group_count": 0,
        "comparisons": [],
        "decisions": [],
        "promotion_status": "not_promoted",
        "promotion_action": "none",
        "human_approval_required": True,
    }

    summary_path = results_dir / "retraining_summary.json"
    _write_json(summary, summary_path)

    manifest = {
        "manifest_schema_version": 1,
        "replay_id": workspace.replay_id,
        "status": "waiting_labels",
        "dataset_sha256": fingerprint["dataset_sha256"],
        "inference_log_sha256": fingerprint["inference_log_sha256"],
        "session_fingerprint": fingerprint["fingerprint"],
        "label_sha256": label_fingerprint,
        "label_transaction_ids": previous_manifest.get(
            "label_transaction_ids", []
        ),
        "labels_path": (
            str(labels_path.relative_to(workspace.root))
            if labels_path is not None and labels_path.exists()
            else None
        ),
        "summary_path": str(summary_path.relative_to(workspace.root)),
    }
    save_session_manifest(workspace, manifest)
    return summary

def _safe_version_name(version: str) -> str:
    if version.startswith("sha256:"):
        return version.replace(":", "_")[:24]

    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in version
    )[:32]


def _blocked_comparison(
    source_id: str,
    model_version: str,
    batch_ids: list[int],
    holdout_logs: pd.DataFrame,
    actual_labels: pd.DataFrame,
    reason: str,
    status: str,
) -> dict[str, Any]:
    matched = holdout_logs[
        "transaction_id"
    ].isin(actual_labels["transaction_id"])

    matched_count = int(matched.sum())

    return {
        "source_id": source_id,
        "batch_id": batch_ids[0] if len(batch_ids) == 1 else None,
        "batch_ids": batch_ids,
        "current_model_version": model_version,
        "candidate_model_version": None,
        "predicted_count": len(holdout_logs),
        "matched_label_count": matched_count,
        "label_coverage": (
            matched_count / len(holdout_logs)
            if len(holdout_logs)
            else 0.0
        ),
        "current_metrics": None,
        "candidate_metrics": None,
        "comparison_status": status,
        "eligible_for_decision": False,
        "decision": "hold",
        "reason": reason,
    }


def run_retraining(
    processed_dataset_path: str | Path,
    inference_log_paths: list[str | Path] | None,
    actual_labels_path: str | Path | None,
    active_model_path: str | Path,
    output_dir: str | Path | None = None,
    candidate_output_path: str | Path | None = None,
    replay_training_fraction: float = 0.5,
    replay_id: str | None = None,
    session_base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Orchestrate:
        1. Data validation and replay partitioning.
        2. Candidate training.
        3. Grouped active/candidate comparison.
        4. Retraining decision policy.
        5. JSON result publication.

    This runner never promotes or overwrites the active model.
    """
    dataset_path = Path(processed_dataset_path)
    active_path = Path(active_model_path)
    workspace = None
    previous_manifest: dict = {}
    fingerprint: dict | None = None
    label_fingerprint: str | None = None
    labels_path: Path | None = None

    if replay_id is not None:
        # Every input/output for this execution must belong to one REPLAY_ID.
        if session_base_dir is None:
            session_base_dir = os.getenv("RUNTIME_ROOT") or Path(__file__).resolve().parents[1] / "runtime"
        workspace = create_replay_workspace(session_base_dir, replay_id)

        if inference_log_paths:
            resolved_logs = [
                _require_path_within(path, workspace.logs, "Inference log")
                for path in inference_log_paths
            ]
        else:
            resolved_logs = sorted(workspace.logs.glob("inference_*.csv"))

        if not resolved_logs:
            raise ValueError(
                "Tidak ada inference log dalam session. Letakkan file "
                "inference_*.csv di folder session logs atau gunakan "
                "--inference-log dengan path di folder tersebut."
            )

        labels_path = _resolve_session_labels_path(
            actual_labels_path,
            workspace.labels,
        )

        if output_dir is None:
            results_dir = workspace.results
        else:
            results_dir = _require_path_within(
                output_dir,
                workspace.results,
                "Output directory",
            )

        if candidate_output_path is None:
            candidate_path = workspace.artifacts / "candidate_model.joblib"
        else:
            candidate_path = _require_path_within(
                candidate_output_path,
                workspace.artifacts,
                "Candidate artifact",
            )

        inference_log_paths = resolved_logs
        previous_manifest = load_session_manifest(workspace)
        fingerprint = build_session_fingerprint(
            dataset_path,
            inference_log_paths,
        )
        validate_session_history(previous_manifest, fingerprint)

    else:
        if not inference_log_paths:
            raise ValueError("Minimal satu inference log diperlukan.")
        if actual_labels_path is None:
            raise ValueError(
                "actual_labels_path wajib diisi tanpa REPLAY_ID."
            )

        results_dir = Path(
            output_dir or "retraining/results"
        )
        candidate_path = Path(
            candidate_output_path
            or "retraining/artifacts/candidate_model.joblib"
        )

    active_path = Path(active_path)
    candidate_path = Path(candidate_path)
    if candidate_path.resolve() == active_path.resolve():
        raise ValueError("Lokasi kandidat harus berbeda dari model aktif.")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load and validate input files
    # --------------------------------------------------------

    # Do not retain every log plus a concatenated copy during training.
    source_ids = set()
    for path in inference_log_paths:
        source_ids.update(load_inference_log(path)["source_id"].unique())

    if len(source_ids) != 1:
        raise ValueError(
            "Satu execution hanya boleh menggunakan satu source_id."
        )

    source_id = str(next(iter(source_ids)))

    if workspace is not None:
        summary_path = results_dir / "retraining_summary.json"

        if labels_path is not None and labels_path.is_file():
            label_fingerprint = build_label_fingerprint(labels_path)
            labels = _read_labels_or_empty(labels_path)
        else:
            labels = pd.DataFrame(
                columns=["transaction_id", "actual_label"]
            )

        current_label_ids = (
            labels["transaction_id"].astype(str).tolist()
            if not labels.empty
            else []
        )
        previous_label_ids = set(
            previous_manifest.get("label_transaction_ids", [])
        )
        if previous_label_ids and not previous_label_ids.issubset(
            set(current_label_ids)
        ):
            raise ValueError(
                "Label lama hilang dari file label session. "
                "Jangan menghapus label yang sudah diterima; tambahkan "
                "atau koreksi label dengan mempertahankan transaction_id."
            )

        same_inputs = (
            previous_manifest.get("session_fingerprint")
            == fingerprint["fingerprint"]
        )
        same_labels = (
            previous_manifest.get("label_sha256")
            == label_fingerprint
        )

        # A new model, split or policy invalidates an earlier comparison.
        run_config = {
            "active_model_version": (
                f"sha256:{_file_sha256(active_path)}" if active_path.is_file() else None
            ),
            "replay_training_fraction": replay_training_fraction,
            "training": RANDOM_FOREST_PARAMS,
            "policy": DEFAULT_POLICY,
            "candidate": candidate_path.relative_to(workspace.root).as_posix(),
            "summary": summary_path.relative_to(workspace.root).as_posix(),
        }
        cache_ready = (
            previous_manifest.get("run_config") == run_config
            and summary_path.is_file()
            and previous_manifest.get("summary_sha256") == _file_sha256(summary_path)
        )
        if cache_ready and previous_manifest.get("status") == "completed":
            saved_candidate = previous_manifest.get("candidate_path")
            candidate_file = (
                workspace.root / saved_candidate
                if saved_candidate
                else None
            )
            metadata_file = (
                candidate_file.parent / "candidate_metadata.json"
                if candidate_file is not None
                else None
            )
            cache_ready = bool(
                candidate_file is not None
                and candidate_file.is_file()
                and metadata_file is not None
                and metadata_file.is_file()
                and candidate_file.resolve() == candidate_path.resolve()
                and previous_manifest.get("candidate_sha256") == _file_sha256(candidate_path)
                and previous_manifest.get("metadata_sha256") == _file_sha256(metadata_file)
            )

        if same_inputs and same_labels and cache_ready:
            with summary_path.open("r", encoding="utf-8") as file:
                cached_summary = json.load(file)
            print(
                f"Session {workspace.replay_id} tidak berubah; "
                "menggunakan hasil tersimpan tanpa retraining ulang."
            )
            return cached_summary

        if labels.empty:
            return _write_waiting_labels_summary(
                workspace=workspace,
                source_id=source_id,
                active_model_path=active_path,
                fingerprint=fingerprint,
                labels_path=labels_path,
                label_fingerprint=label_fingerprint,
                results_dir=results_dir,
                previous_manifest=previous_manifest,
            )
    else:
        labels = load_actual_labels(actual_labels_path)


    # --------------------------------------------------------
    # 2. Prepare replay training and independent holdout
    # --------------------------------------------------------

    prepared = prepare_retraining_data(
        processed_dataset_path=dataset_path,
        inference_log_paths=inference_log_paths,
        actual_labels_path=labels_path or actual_labels_path,
        replay_training_fraction=replay_training_fraction,
    )

    holdout_logs = prepared[
        "holdout_inference_log"
    ]

    if holdout_logs.empty:
        raise ValueError(
            "Tidak ada inference transaction pada independent holdout."
        )

    # --------------------------------------------------------
    # 3. Train candidate model
    # --------------------------------------------------------

    candidate_metadata = _fit_prepared_candidate(dataset_path, candidate_path, prepared)

    # --------------------------------------------------------
    # 4. Determine currently loaded active model identity
    # --------------------------------------------------------

    active_version = f"sha256:{_file_sha256(active_path)}"

    # --------------------------------------------------------
    # 5. Compare each model-version group independently
    # --------------------------------------------------------

    comparison_results = []
    decision_results = []

    for model_version in sorted(
        holdout_logs["model_version"].astype(str).unique()
    ):
        version_logs = holdout_logs[
            holdout_logs["model_version"].astype(str) == model_version
        ].copy()

        batch_ids = sorted(
            version_logs["batch_id"].astype(int).unique().tolist()
        )

        version_groups = [
            version_logs[
                version_logs["batch_id"].astype(int) == batch_id
            ].copy()
            for batch_id in batch_ids
        ]

        safe_name = _safe_version_name(model_version)

        comparison_path = (
            results_dir / f"comparison_{safe_name}.json"
        )

        decision_path = (
            results_dir / f"decision_{safe_name}.json"
        )

        if model_version == "unknown":
            comparison = _blocked_comparison(
                source_id,
                model_version,
                batch_ids,
                version_logs,
                labels,
                "Model version tidak diketahui.",
                "unknown_version",
            )

            _write_json(comparison, comparison_path)

        elif model_version == "demo-v1":
            comparison = _blocked_comparison(
                source_id,
                model_version,
                batch_ids,
                version_logs,
                labels,
                "Demo model version hanya untuk pengujian simulasi.",
                "simulation_only",
            )

            _write_json(comparison, comparison_path)

        elif model_version != active_version:
            comparison = _blocked_comparison(
                source_id,
                model_version,
                batch_ids,
                version_logs,
                labels,
                (
                    "Model version inference tidak cocok dengan "
                    "active model artifact saat ini."
                ),
                "active_model_version_mismatch",
            )

            _write_json(comparison, comparison_path)

        else:
            comparison = compare_model_group(
                inference_logs=version_groups,
                actual_labels=labels,
                active_model_path=active_path,
                candidate_model_path=candidate_path,
                output_path=comparison_path,
            )

        if workspace is not None:
            comparison["replay_id"] = workspace.replay_id
            _write_json(comparison, comparison_path)

        decision = decide_retraining(comparison)
        if workspace is not None:
            decision["replay_id"] = workspace.replay_id

        save_decision_result(
            decision,
            decision_path,
        )

        comparison_results.append(comparison)
        decision_results.append(decision)

    # --------------------------------------------------------
    # 6. Build execution summary
    # --------------------------------------------------------

    summary = {
        "replay_id": workspace.replay_id if workspace is not None else None,
        "status": "completed",
        "session_fingerprint": (
            fingerprint["fingerprint"] if fingerprint is not None else None
        ),
        "label_sha256": label_fingerprint,
        "source_id": source_id,
        "execution_timestamp_utc": candidate_metadata[
            "training_timestamp_utc"
        ],
        "active_model_version": active_version,
        "candidate_model_version": candidate_metadata[
            "candidate_model_version"
        ],
        "candidate_training_mode": candidate_metadata[
            "training_mode"
        ],
        "training_rows_total": candidate_metadata[
            "training_rows_total"
        ],
        "incoming_labelled_rows_used": candidate_metadata[
            "incoming_labelled_rows_used"
        ],
        "holdout_prediction_count": prepared["metadata"][
            "holdout_prediction_count"
        ],
        "holdout_labelled_count": prepared["metadata"][
            "holdout_labelled_count"
        ],
        "holdout_label_coverage": prepared["metadata"][
            "holdout_label_coverage"
        ],
        "candidate_eligible_for_comparison": candidate_metadata[
            "eligible_for_comparison"
        ],
        "comparison_group_count": len(comparison_results),
        "comparisons": comparison_results,
        "decisions": decision_results,
        "promotion_status": "not_promoted",
        "promotion_action": "none",
        "human_approval_required": True,
    }

    summary_path = results_dir / "retraining_summary.json"

    _write_json(summary, summary_path)

    if workspace is not None:
        save_session_manifest(
            workspace,
            {
                "manifest_schema_version": 1,
                "replay_id": workspace.replay_id,
                "status": "completed",
                "run_config": run_config,
                "summary_sha256": _file_sha256(summary_path),
                "candidate_sha256": _file_sha256(candidate_path),
                "metadata_sha256": _file_sha256(candidate_path.with_name("candidate_metadata.json")),
                "dataset_sha256": fingerprint["dataset_sha256"],
                "inference_log_sha256": fingerprint["inference_log_sha256"],
                "session_fingerprint": fingerprint["fingerprint"],
                "label_sha256": label_fingerprint,
                "label_transaction_ids": (
                    labels["transaction_id"].astype(str).tolist()
                    if not labels.empty
                    else []
                ),
                "labels_path": (
                    str(labels_path.relative_to(workspace.root))
                    if labels_path is not None and labels_path.exists()
                    else None
                ),
                "summary_path": str(summary_path.relative_to(workspace.root)),
                "candidate_path": str(candidate_path.relative_to(workspace.root)),
            },
        )

    print("\nRetraining pipeline completed.")
    print("Source ID:", source_id)
    print("Candidate:", candidate_metadata["candidate_model_version"])
    print("Training rows:", candidate_metadata["training_rows_total"])
    print("Comparison groups:", len(comparison_results))
    print("Summary:", summary_path)
    print("Promotion status: not_promoted")

    for decision in decision_results:
        print(
            "Decision:",
            decision["decision"],
            "| Version:",
            decision.get("current_model_version"),
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete fraud model retraining pipeline."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/processed/creditcard_processed.csv"),
    )

    parser.add_argument(
        "--inference-log",
        type=Path,
        action="append",
        required=False,
        help=(
            "Inference log CSV. Repeat for multiple batches. "
            "With --replay-id, defaults to inference_*.csv in that session."
        ),
    )

    parser.add_argument(
        "--actual-labels",
        type=Path,
        required=False,
        help=(
            "Actual labels CSV. With --replay-id, defaults to the only CSV "
            "inside that session's labels folder."
        ),
    )

    parser.add_argument(
        "--active-model",
        type=Path,
        default=Path("models/fraud_detection_model.joblib"),
    )

    parser.add_argument(
        "--candidate-output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--replay-training-fraction",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--replay-id",
        type=str,
        default=None,
        help="ID sesi replay, misalnya demo-01.",
    )

    parser.add_argument(
        "--session-base-dir",
        type=Path,
        default=None,
        help="Folder induk sesi. Default mengikuti RUNTIME_ROOT atau runtime/.",
    )

    args = parser.parse_args()

    run_retraining(
        processed_dataset_path=args.dataset,
        inference_log_paths=args.inference_log,
        actual_labels_path=args.actual_labels,
        active_model_path=args.active_model,
        candidate_output_path=args.candidate_output,
        output_dir=args.output_dir,
        replay_training_fraction=args.replay_training_fraction,
        replay_id=args.replay_id,
        session_base_dir=args.session_base_dir,
    )


if __name__ == "__main__":
    main()
