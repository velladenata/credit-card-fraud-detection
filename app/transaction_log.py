"""CSV khusus POST /predict. Gunakan satu proses Uvicorn untuk demo."""

import csv
import os
from pathlib import Path
from threading import Lock

from .preprocessing import RAW_FEATURES


LOG_COLUMNS = [
    *RAW_FEATURES, "received_at", "prediction", "label",
    "fraud_probability", "inference_time_ms", "model_version",
]
_WRITE_LOCK = Lock()


def data_root() -> Path:
    # Tes dapat memilih folder sementara tanpa mengubah data pengguna.
    default = Path(__file__).resolve().parents[1] / "data"
    return Path(os.environ.get("FRAUD_DATA_DIR") or default)


def realtime_path() -> Path:
    return data_root() / "transaction" / "realtime_transactions.csv"


def save_realtime_transaction(raw, result, received_at, model_version):
    row = {key: raw[key] for key in RAW_FEATURES}
    row.update(
        received_at=received_at,
        prediction=result["prediction"],
        label=result["label"],
        fraud_probability=result["fraud_probability"],
        inference_time_ms=result["inference_time_ms"],
        model_version=model_version,
    )

    path = realtime_path()
    # Serialisasi penulis dari thread FastAPI di proses yang sama.
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8", newline="") as f:
            f.seek(0)
            header = next(csv.reader(f), None)
            if header is not None and header != LOG_COLUMNS:
                raise ValueError("Header log real-time tidak sesuai.")
            f.seek(0, os.SEEK_END)
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if header is None:
                writer.writeheader()
            writer.writerow(row)
