from pathlib import Path

import pandas as pd

from app.preprocessing import MODEL_FEATURES

from evidently import Report
from evidently.presets import DataDriftPreset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "creditcard_processed.csv"
REFERENCE_FRACTION = 0.8
BATCH_SIZE = 10_000


def load_monitoring_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, usecols=MODEL_FEATURES)


def split_monitoring_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = data.sort_values("Time", kind="stable")
    split_index = int(len(ordered) * REFERENCE_FRACTION)

    reference = ordered.iloc[:split_index]
    current_pool = ordered.iloc[split_index:]

    return reference, current_pool


def select_batch(current_pool: pd.DataFrame, batch_number: int) -> pd.DataFrame:
    if batch_number < 1:
        raise ValueError("Nomor batch harus dimulai dari 1.")

    start = (batch_number - 1) * BATCH_SIZE

    if start >= len(current_pool):
        raise ValueError(f"Batch {batch_number} tidak tersedia.")

    end = start + BATCH_SIZE
    return current_pool.iloc[start:end]


def analyze_batch(batch_number: int):
    data = load_monitoring_data()
    reference, current_pool = split_monitoring_data(data)
    current_batch = select_batch(current_pool, batch_number)

    report = Report([DataDriftPreset()])
    snapshot = report.run(
        current_data=current_batch,
        reference_data=reference,
    )

    batch_id = f"batch_{batch_number:03d}"
    return batch_id, snapshot
