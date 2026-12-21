import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


REPLAY_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ReplayWorkspace:
    replay_id: str
    root: Path
    incoming: Path
    logs: Path
    checkpoint: Path
    labels: Path
    evaluation: Path
    evaluation_results: Path
    retraining: Path
    artifacts: Path
    results: Path


def validate_replay_id(replay_id: str) -> str:
    """Validate replay session identifier."""
    if not isinstance(replay_id, str):
        raise ValueError("REPLAY_ID harus berupa string.")

    if not REPLAY_ID_PATTERN.fullmatch(replay_id):
        raise ValueError(
            "REPLAY_ID hanya boleh berisi huruf, angka, underscore, "
            "atau hyphen, dengan panjang 1-64 karakter."
        )

    return replay_id


def create_replay_workspace(
    base_dir: str | Path,
    replay_id: str,
) -> ReplayWorkspace:
    """
    Create an isolated workspace for one replay session.

    Existing files are preserved. No existing session data is deleted.
    """
    replay_id = validate_replay_id(replay_id)

    root = Path(base_dir).resolve() / replay_id

    # Use Role A's layout. Keep old, explicitly selected sessions readable.
    current_logs = root / "incoming" / "logs"
    legacy_logs = root / "logs"
    legacy = legacy_logs.is_dir() and any(legacy_logs.glob("inference_*.csv"))
    if legacy and any(current_logs.glob("inference_*.csv")):
        raise ValueError("Dua folder log aktif dalam satu sesi. Periksa sumber log.")

    directories = {
        "incoming": root / "incoming",
        "logs": legacy_logs if legacy else current_logs,
        "checkpoint": root / ("checkpoint" if legacy else "checkpoints"),
        "labels": root / "labels",
        "evaluation": root / "evaluation",
        "evaluation_results": root / "evaluation" / "results",
        "retraining": root / "retraining",
        "artifacts": root / "retraining" / "artifacts",
        "results": root / "retraining" / "results",
    }

    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    return ReplayWorkspace(
        replay_id=replay_id,
        root=root,
        **directories,
    )


def calculate_file_sha256(
    file_path: str | Path,
) -> str:
    """Calculate SHA-256 from exact file bytes."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_session_fingerprint(
    dataset_path: str | Path,
    inference_log_paths: list[str | Path],
) -> dict:
    """
    Build a deterministic input fingerprint.

    File paths are excluded from identity; content hashes are used.
    """
    if not inference_log_paths:
        raise ValueError(
            "Minimal satu inference log diperlukan."
        )

    dataset_hash = calculate_file_sha256(dataset_path)

    log_hashes = sorted(
        calculate_file_sha256(path)
        for path in inference_log_paths
    )

    fingerprint_data = (
        dataset_hash + "|" + "|".join(log_hashes)
    )

    fingerprint_hash = hashlib.sha256(
        fingerprint_data.encode("utf-8")
    ).hexdigest()

    return {
        "dataset_sha256": dataset_hash,
        "inference_log_sha256": log_hashes,
        "fingerprint": fingerprint_hash,
    }

def build_label_fingerprint(labels_path: str | Path) -> str:
    """Fingerprint the exact label-file bytes independently of replay inputs."""
    return calculate_file_sha256(labels_path)


def load_session_manifest(workspace: ReplayWorkspace) -> dict:
    """Load an existing session manifest, or return an empty manifest."""
    import json

    manifest_path = workspace.root / "session_manifest.json"
    if not manifest_path.exists():
        return {}

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict):
        raise ValueError("Session manifest harus berupa JSON object.")

    saved_replay_id = manifest.get("replay_id")
    if saved_replay_id != workspace.replay_id:
        raise ValueError(
            "REPLAY_ID pada manifest tidak cocok dengan workspace aktif."
        )

    return manifest


def save_session_manifest(
    workspace: ReplayWorkspace,
    manifest: dict,
) -> Path:
    """Persist session state atomically without deleting prior session data."""
    import json

    if manifest.get("replay_id") != workspace.replay_id:
        raise ValueError("REPLAY_ID manifest tidak cocok dengan workspace.")

    target = workspace.root / "session_manifest.json"
    temporary = target.with_name(target.name + ".tmp")

    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                manifest,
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


def validate_session_history(
    previous_manifest: dict,
    current_fingerprint: dict,
) -> None:
    """
    Prevent a REPLAY_ID from silently changing dataset or losing/replacing logs.

    New complete inference logs may be added to an existing session. Existing
    log contents must remain unchanged. A different dataset requires a new ID.
    """
    if not previous_manifest:
        return

    previous_dataset = previous_manifest.get("dataset_sha256")
    current_dataset = current_fingerprint.get("dataset_sha256")

    if previous_dataset and previous_dataset != current_dataset:
        raise ValueError(
            "Dataset berubah pada REPLAY_ID yang sama. "
            "Gunakan REPLAY_ID baru untuk dataset berbeda."
        )

    from collections import Counter

    previous_logs = Counter(
        previous_manifest.get("inference_log_sha256", [])
    )
    current_logs = Counter(
        current_fingerprint.get("inference_log_sha256", [])
    )

    missing_or_changed = previous_logs - current_logs
    if missing_or_changed:
        raise ValueError(
            "Inference log dari session sebelumnya hilang atau berubah. "
            "Jangan mengganti log yang sudah tercatat; gunakan file log "
            "lengkap yang sama dan tambahkan batch baru."
        )
