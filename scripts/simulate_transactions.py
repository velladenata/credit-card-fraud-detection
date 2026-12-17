"""Tahap 5. Uji satu batch replay di memori, tanpa menulis log atau checkpoint.

Dari root project, tentukan REPLAY_ID lalu jalankan:
    python -m scripts.simulate_transactions
    python -m scripts.simulate_transactions --send
"""
import argparse
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from app.preprocessing import MODEL_FEATURES, RAW_FEATURES, preprocess_transaction
from monitoring.replay_session import PROJECT_ROOT, current_session


DATASET = PROJECT_ROOT / "data" / "processed" / "creditcard_processed.csv"
BATCH_SIZE = 5_000  # Satu batch monitoring
REQUEST_SIZE = 500  # Batas endpoint FastAPI
LABELS = ("Not Fraud", "Fraud")


def load_pool(path: Path):
    """Gunakan urutan yang sama dengan evaluator, termasuk jika Time sama."""

    with path.open("rb") as stream:
        source_id = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        data = pd.read_csv(stream)

    if len(data) < 2 or set(data.columns) != set(MODEL_FEATURES + ["Class"]):
        raise ValueError("Butuh CSV processed dengan 33 fitur dan Class.")
    data["Time"] = pd.to_numeric(data["Time"], errors="raise")

    if not np.isfinite(data["Time"]).all() or (data["Time"] < 0).any():
        raise ValueError("Time harus berupa angka terbatas dan tidak negatif.")

    split = int(len(data) * 0.8)

    ordered = data.sort_values("Time", kind="stable")

    # Lepas Class dan hitung ulang fitur tambahan lewat preprocessing API.
    pool = ordered.iloc[split:][RAW_FEATURES].reset_index(drop=True)

    return source_id, split, pool


def prepare_batch(pool, source_id, batch_id=1):
    if batch_id < 1:
        raise ValueError("Nomor batch dimulai dari 1.")
    start = (batch_id - 1) * BATCH_SIZE
    raw = pool.iloc[start:start + BATCH_SIZE].reset_index(drop=True)
    if raw.empty:
        raise ValueError("Nomor batch melewati akhir replay pool.")
    frame = preprocess_transaction(raw).copy()
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Fitur hasil preprocessing tidak valid.")

    frame["source_id"] = source_id
    frame["pool_offset"] = range(start, start + len(raw))
    frame["transaction_id"] = source_id + \
        ":" + frame["pool_offset"].astype(str)
    frame["batch_id"] = batch_id
    return frame


def check_response(response, count, version):
    response.raise_for_status()
    current = response.headers.get("X-Model-Version", "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", current):
        raise ValueError(
            "X-Model-Version hilang atau tidak valid. Periksa versi API.")
    if version is not None and current != version:
        raise ValueError(
            "Versi model berubah di tengah batch. Hentikan replay.")

    body = response.json()
    if not isinstance(body, dict) or body.get("total_transactions") != count:
        raise ValueError("total_transactions tidak sesuai.")
    results = body.get("predictions")
    if not isinstance(results, list) or len(results) != count:
        raise ValueError("Jumlah prediksi tidak sesuai.")
    for item in results:
        if not isinstance(item, dict):
            raise ValueError("Format prediksi tidak valid.")
        y, score = item.get("prediction"), item.get("fraud_probability")
        if (type(y) is not int or y not in (0, 1) or item.get("label") != LABELS[y]
                or type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError("Prediksi, label atau probabilitas tidak valid.")
    return current, results


def predict_batch(batch, client):
    """API mengembalikan prediksi sesuai urutan request. Gabungkan secara berurutan."""
    if not 1 <= len(batch) <= BATCH_SIZE:
        raise ValueError("Satu batch harus berisi 1 sampai 5.000 transaksi.")
    version = None
    predictions = []
    for start in range(0, len(batch), REQUEST_SIZE):
        chunk = batch.iloc[start:start + REQUEST_SIZE]
        payload = chunk[RAW_FEATURES].to_dict("records")
        response = client.post("/predict/batch", json=payload)
        version, results = check_response(response, len(chunk), version)
        timestamp = datetime.now(timezone.utc).isoformat()
        for item in results:
            predictions.append({
                "model_version": version,
                "predicted_at_utc": timestamp,
                "prediction": item["prediction"],
                "label": item["label"],
                "fraud_probability": item["fraud_probability"],
            })
        print(
            f"Request {start // REQUEST_SIZE + 1}: {len(results)} prediksi OK")
    return pd.concat([batch.reset_index(drop=True), pd.DataFrame(predictions)], axis=1)


def main():
    parser = argparse.ArgumentParser(
        description="Simulasi satu batch tanpa menyimpan hasil.")
    parser.add_argument("--csv", type=Path, default=DATASET)
    parser.add_argument("--batch-id", type=int, default=1)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--send", action="store_true",
                        help="Kirim request ke FastAPI.")
    args = parser.parse_args()

    session = current_session()
    source, split, pool = load_pool(args.csv)
    batch = prepare_batch(pool, source, args.batch_id)
    print("Sesi:", session.name)
    print("Source ID:", source)
    print(
        f"Total: {split + len(pool)} | Reference: {split} | Replay pool: {len(pool)}")
    print(f"Batch {args.batch_id:03d}: {len(batch)} baris | "
          f"offset {batch.pool_offset.iloc[0]}-{batch.pool_offset.iloc[-1]}")
    print("ID pertama:", batch.transaction_id.iloc[0])
    print(
        f"Fitur API: {len(RAW_FEATURES)} | Request: {(len(batch)-1)//REQUEST_SIZE + 1}")
    if not args.send:
        print("Preview selesai. Belum mengirim request.")
        return

    with httpx.Client(base_url=args.api_url, timeout=60.0, trust_env=False) as client:
        result = predict_batch(batch, client)
    print("Model:", result.model_version.iloc[0])
    print("Hasil di memori:", result.shape)
    print("Prediksi fraud:", int(result.prediction.sum()))
    print("OK - uji selesai tanpa menulis CSV atau checkpoint.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, httpx.HTTPError) as error:
        raise SystemExit(f"Replay dihentikan: {error}") from error
