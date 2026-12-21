import os
import re
from pathlib import Path, PureWindowsPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def prepare_session(replay_id: str, runtime_root: Path) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", replay_id):
        raise ValueError("REPLAY_ID tidak valid. Contoh: demo_001")
    if PureWindowsPath(replay_id).is_reserved():
        raise ValueError("Nama sesi dicadangkan oleh Windows")

    session = runtime_root / replay_id

    for folder in (
        "incoming/logs",
        "checkpoints",
        "labels",
        "evaluation",
        "evidently_workspace",
    ):
        (session / folder).mkdir(parents=True, exist_ok=True)

    return session


def current_session() -> Path:
    replay_id = os.environ.get("REPLAY_ID", "")
    root = Path(os.environ.get("RUNTIME_ROOT", PROJECT_ROOT / "runtime"))
    return prepare_session(replay_id, root)


if __name__ == "__main__":
    print(current_session())
