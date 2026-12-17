"""Rescoring offline log real-time. Jalankan satu proses pada satu waktu.

python -m app.batch_inference             # kelipatan 1.000 transaksi
python -m app.batch_inference --partial   # sertakan sisa transaksi
Hasil ini terpisah dari log evaluasi replay v1.1.
"""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pandas as pd

from .preprocessing import RAW_FEATURES, preprocess_transaction
from .transaction_log import LOG_COLUMNS, data_root, realtime_path


BATCH_SIZE = 1000
THRESHOLD = 0.5
BATCH_COLUMNS = [
    *LOG_COLUMNS, "batch_fraud_probability", "batch_predicted_class",
    "batch_prediction_label", "batch_threshold", "batch_model",
    "batch_inference_time_ms", "batch_average_time_ms", "batch_processed_at",
]


def read_log(path, columns):
    # Pertahankan representasi asli agar urutan dan riwayat bisa dibandingkan.
    data = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if list(data.columns) != columns or data.isna().any().any() or data.eq("").any().any():
        raise ValueError(f"CSV tidak lengkap atau format berbeda: {path.name}")
    return data


def atomic_write(path: Path, write):
    """Publikasikan satu file lengkap. Windows memerlukan file ditutup dahulu."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="",
        delete=False, prefix=".rescore-", suffix=".tmp",
    )
    tmp = Path(f.name)
    try:
        with f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_position(path, n):
    atomic_write(path, lambda f: f.write(str(n)))


def run_batch_inference(model, model_version, transactions):
    """Hitung skor baru tanpa menimpa prediksi dan versi asli dari API."""
    start = perf_counter()
    prepared = preprocess_transaction(transactions[RAW_FEATURES])
    prepared = prepared[list(model.feature_names_in_)]
    fraud_index = list(model.classes_).index(1)
    scores = model.predict_proba(prepared)[:, fraud_index]
    predicted = (scores >= THRESHOLD).astype(int)
    elapsed_ms = (perf_counter() - start) * 1000

    result = transactions.copy()
    result["batch_fraud_probability"] = scores
    result["batch_predicted_class"] = predicted
    result["batch_prediction_label"] = ["FRAUD" if x else "NORMAL" for x in predicted]
    result["batch_threshold"] = THRESHOLD
    result["batch_model"] = model_version
    result["batch_inference_time_ms"] = round(elapsed_ms, 4)
    result["batch_average_time_ms"] = round(elapsed_ms / len(result), 4)
    result["batch_processed_at"] = datetime.now(timezone.utc).isoformat()
    return result[BATCH_COLUMNS], elapsed_ms


def rescore(partial=False):
    source = realtime_path()
    directory = data_root() / "monitoring"
    output = directory / "batch_predictions.csv"
    state = directory / "last_processed_rows.txt"
    if not source.is_file():
        if output.exists() or state.exists():
            raise ValueError("Log asal hilang. Periksa folder data.")
        print("Belum ada transaksi real-time.")
        return 0

    transactions = read_log(source, LOG_COLUMNS)
    previous = read_log(output, BATCH_COLUMNS) if output.exists() else None
    done = len(previous) if previous is not None else 0
    checkpoint = int(state.read_text(encoding="utf-8").strip()) if state.exists() else 0
    if checkpoint < 0 or checkpoint > done:
        raise ValueError("Checkpoint tidak sesuai. Periksa CSV hasil sebelum melanjutkan.")
    if previous is not None and not previous[LOG_COLUMNS].equals(transactions.iloc[:done]):
        raise ValueError("Riwayat berubah. Periksa urutan atau duplikasi sebelum melanjutkan.")

    # Jika terhenti setelah CSV terbit, pulihkan checkpoint dari CSV terverifikasi.
    if done > checkpoint:
        save_position(state, done)
    available = len(transactions) - done
    count = available if partial else (available // BATCH_SIZE) * BATCH_SIZE
    if count == 0:
        print(f"Transaksi baru: {available}. Belum ada batch untuk diproses.")
        return 0

    # Gunakan loader SHA-256 yang sama dalam proses CLI ini. Server tidak diperlukan.
    from .main import MODEL_VERSION, model

    frames = [previous] if previous is not None else []
    total_processing_time = 0.0
    for start in range(done, done + count, BATCH_SIZE):
        end = min(start + BATCH_SIZE, done + count)
        batch, elapsed = run_batch_inference(
            model, MODEL_VERSION, transactions.iloc[start:end]
        )
        frames.append(batch)
        total_processing_time += elapsed

    # Prototype kecil. Ganti CSV secara atomik setelah semua prediksi sukses.
    complete = pd.concat(frames, ignore_index=True)
    atomic_write(output, lambda f: complete.to_csv(f, index=False))
    save_position(state, done + count)
    print(f"Baru diproses: {count} | total: {done + count} | sisa: {available - count}")
    print(f"Prediksi: {total_processing_time:.3f} ms | rata-rata: {total_processing_time/count:.4f} ms")
    print(f"Hasil: {output}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Prediksi ulang log real-time secara offline.")
    parser.add_argument("--partial", action="store_true", help="Proses juga sisa di bawah 1.000.")
    args = parser.parse_args()
    rescore(args.partial)


if __name__ == "__main__":
    main()
