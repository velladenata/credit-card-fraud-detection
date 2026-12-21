"""Simpan satu batch replay. Jalankan satu penulis per sesi.

    python -m scripts.save_replay --batch-id 1

Nomor yang sama memeriksa hasil lama. Nomor berikutnya meminta prediksi baru.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
import numpy as np
import pandas as pd

from app.preprocessing import MODEL_FEATURES
from monitoring.replay_session import current_session
from scripts.simulate_transactions import (
    BATCH_SIZE, DATASET, LABELS, load_pool, predict_batch, prepare_batch,
)

# Konversi angka yang sama di kedua CSV, termasuk saat memulihkan file.
FEATURE_PARSERS = {name: float for name in MODEL_FEATURES}

LOG_COLUMNS = MODEL_FEATURES + [
    "source_id", "pool_offset", "transaction_id", "batch_id",
    "model_version", "predicted_at_utc", "prediction", "label", "fraud_probability",
]


def atomic_write(path, write):
    """Tutup file sementara sebelum replace agar juga berfungsi di Windows."""
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
        prefix=".replay-", suffix=".tmp", delete=False,
    )
    tmp = Path(stream.name)
    try:
        with stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batch_paths(session, number):
    incoming = session / "incoming"
    return (
        incoming / "logs" / f"inference_{number:03d}.csv",
        incoming / f"batch_{number:03d}_simulated.csv",
    )


def validate_log(log, expected):
    """Jangan pulihkan checkpoint dari file parsial atau transaksi berbeda."""
    if list(log.columns) != LOG_COLUMNS or len(log) != len(expected) or log.isna().any().any():
        raise ValueError("Log tidak lengkap atau struktur 42 kolom salah.")
    for key in ("source_id", "pool_offset", "transaction_id", "batch_id"):
        if not log[key].eq(expected[key]).all():
            raise ValueError(f"Log tidak sesuai dengan dataset atau posisi: {key}")
    if not np.allclose(log[MODEL_FEATURES].to_numpy(dtype=float),
                       expected[MODEL_FEATURES].to_numpy(dtype=float), rtol=1e-12, atol=1e-14):
        raise ValueError("Fitur pada log berbeda dari sumber.")
    versions = log["model_version"]
    if versions.nunique() != 1 or not versions.str.fullmatch(r"sha256:[0-9a-f]{64}").all():
        raise ValueError("Versi model campuran atau tidak valid.")
    labels = log.prediction.map(dict(enumerate(LABELS)))
    if not labels.eq(log.label).all() or not log.fraud_probability.between(0, 1).all():
        raise ValueError("Prediksi atau probabilitas dalam log tidak valid.")
    pd.to_datetime(log.predicted_at_utc, utc=True, format="ISO8601", errors="raise")


def read_state(path, session, source, pool_size):
    if not path.exists():
        return 0, {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("replay_id") != session.name:
        raise ValueError("Checkpoint bukan milik sesi ini.")
    if state.get("source_id") != source:
        raise ValueError("Dataset berubah. Gunakan REPLAY_ID baru.")
    last = state.get("last_batch_id")
    if (type(last) is not int or last < 1 or (last - 1) * BATCH_SIZE >= pool_size
            or state.get("next_offset") != min(last * BATCH_SIZE, pool_size)
            or state.get("batch_size") != BATCH_SIZE):
        raise ValueError("Posisi checkpoint tidak valid.")
    hashes = state.get("log_sha256")
    if not isinstance(hashes, dict) or len(hashes) != last:
        raise ValueError("Daftar hash log tidak lengkap.")
    for n in range(1, last + 1):
        old, _ = batch_paths(session, n)
        if not old.exists() or digest(old) != hashes.get(str(n)):
            raise ValueError(f"Log batch {n} hilang atau berubah. Periksa riwayat.")
    return last, hashes


def save_batch(session, source, pool, number, client):
    """Satu log lengkap menjadi dasar pemulihan jika penulisan berikutnya gagal."""
    state_path = session / "checkpoints" / "state.json"
    last, hashes = read_state(state_path, session, source, len(pool))
    if number < 1 or number > last + 1:
        raise ValueError(f"Jangan melompati batch. Nomor berikutnya {last + 1}.")
    log_path, features_path = batch_paths(session, number)
    if not state_path.exists():
        first_log, first_features = batch_paths(session, 1)
        incoming = session / "incoming"
        if (any(p != first_log for p in (incoming / "logs").glob("inference_*.csv"))
                or any(p != first_features for p in incoming.glob("batch_*_simulated.csv"))):
            raise ValueError("Checkpoint hilang dan ada riwayat lain. Periksa sesi.")
    if (number - 1) * BATCH_SIZE >= len(pool):
        print("Replay selesai. Tidak ada transaksi baru.")
        return

    batch = prepare_batch(pool, source, number)
    if log_path.exists():
        log = pd.read_csv(log_path, dtype={"source_id": str, "model_version": str},
                          converters=FEATURE_PARSERS)
        validate_log(log, batch)
        print(f"Batch {number:03d} sudah tersimpan. Request API: 0")
    else:
        if features_path.exists() or number <= last:
            raise ValueError("Log hilang. Periksa sesi sebelum memproses ulang.")
        if client is None:
            raise ValueError("Mode monitoring hanya membaca log yang sudah disimpan.")
        # Tahap 5 memvalidasi setiap respons, termasuk X-Model-Version.
        log = predict_batch(batch, client)
        validate_log(log, batch)
        atomic_write(log_path, lambda stream: log.to_csv(stream, index=False))

    # Jika proses terhenti setelah log disimpan, lanjutkan dari sini tanpa inferensi.
    features = log[MODEL_FEATURES]
    if features_path.exists():
        saved = pd.read_csv(features_path, converters=FEATURE_PARSERS)
        if (list(saved.columns) != MODEL_FEATURES or len(saved) != len(features)
                or not np.array_equal(saved.to_numpy(), features.to_numpy())):
            raise ValueError("CSV monitoring tidak konsisten dengan log.")
    else:
        atomic_write(features_path, lambda stream: features.to_csv(stream, index=False))

    if number == last + 1:
        hashes[str(number)] = digest(log_path)
        state = {
            "replay_id": session.name, "source_id": source, "batch_size": BATCH_SIZE,
            "last_batch_id": number, "next_offset": int(log.pool_offset.iloc[-1]) + 1,
            "log_sha256": hashes,
        }
        atomic_write(state_path, lambda stream: json.dump(state, stream, indent=2))
    print("Log evaluasi:", log.shape, "| Prediksi fraud:", int(log.prediction.sum()))
    print("Input Evidently:", features.shape)
    print("Model:", log.model_version.iloc[0])
    print("Checkpoint:", state_path)
    print("next_offset:", min(max(number, last) * BATCH_SIZE, len(pool)))


def main():
    parser = argparse.ArgumentParser(description="Simpan atau verifikasi satu batch replay.")
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--csv", type=Path, default=DATASET)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    session = current_session()
    source, _, pool = load_pool(args.csv)
    print(f"Sesi: {session.name} | Batch: {args.batch_id:03d}")
    print("Source ID:", source)
    with httpx.Client(base_url=args.api_url, timeout=60.0, trust_env=False) as client:
        save_batch(session, source, pool, args.batch_id, client)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, httpx.HTTPError) as error:
        raise SystemExit(f"Replay dihentikan: {error}") from error
