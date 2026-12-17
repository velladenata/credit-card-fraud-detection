import hashlib
from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from datetime import datetime, timezone
from time import perf_counter
from .transaction_log import save_realtime_transaction
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware


from .preprocessing import (
    RAW_FEATURES,
    MODEL_FEATURES,
    preprocess_transaction
)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    expose_headers=["X-Model-Version"],
)


# Load model
MODEL_PATH = (
    # Menentukan lokasi model
    Path(__file__).resolve().parents[1]
    / "models"
    / "fraud_detection_model.joblib"
)


def load_model_with_version(path: Path):
    # Membaca seluruh isi file model dalam bentuk byte ke memori satu kali
    model_bytes = path.read_bytes()

    # Menghitung identitas model berdasarkan isi file nya
    version = "sha256:" + hashlib.sha256(
        model_bytes
    ).hexdigest()

    # Return modelnya
    return joblib.load(BytesIO(model_bytes)), version


# Simpan hasil nya
# model: algoritma model
# MODEL_VERSION: identitas artefak model
model, MODEL_VERSION = load_model_with_version(MODEL_PATH)


CLASSES = ["Not Fraud", "Fraud"]
THRESHOLD = 0.5


# INPUT TRANSACTION


class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


# SHARED PREDICTION FUNCTION

def predict_transactions(transactions):

    # Convert input into DataFrame
    data = pd.DataFrame(transactions)

    # Select raw features
    data = data[RAW_FEATURES]

    # Preprocessing and feature engineering
    data = preprocess_transaction(data)

    # Match model feature order
    data = data[model.feature_names_in_]

    # Model prediction
    predictions = model.predict(data)
    probabilities = model.predict_proba(data)

    # Find fraud probability column
    fraud_index = list(model.classes_).index(1)

    results = []

    for prediction, probability in zip(
        predictions, probabilities
    ):

        prediction = int(prediction)
        fraud_probability = float(
            probability[fraud_index]
        )

        results.append({
            "prediction": prediction,
            "label": CLASSES[prediction],
            "fraud_probability": fraud_probability
        })

    return results


# HEALTH CHECK

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model": "Random Forest"
    }


# REAL-TIME INFERENCE


@app.post("/predict")
def realtime_inference(transaction: Transaction, response: Response):
    received_at = datetime.now(timezone.utc).isoformat()
    raw = transaction.model_dump()
    start = perf_counter()
    try:
        result = predict_transactions([raw])[0]
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    # Waktu preprocessing dan prediksi, tanpa waktu menulis CSV.
    result["inference_time_ms"] = round((perf_counter() - start) * 1000, 4)
    try:
        save_realtime_transaction(raw, result, received_at, MODEL_VERSION)
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=500, detail="Gagal mencatat transaksi real-time."
        ) from error
    response.headers["X-Model-Version"] = MODEL_VERSION
    return result


# BATCH INFERENCE

@app.post("/predict/batch")
def batch_inference(transactions: list[Transaction], response: Response):

    try:

        if len(transactions) == 0:
            raise HTTPException(
                status_code=400,
                detail="Transaction data is empty"
            )

        if len(transactions) > 500:
            raise HTTPException(
                status_code=400,
                detail="Maximum 500 transactions per request"
            )

        # Convert all transactions
        data = [
            transaction.model_dump()
            for transaction in transactions
        ]

        # Batch prediction
        results = predict_transactions(data)
        # Attach model version to response header
        response.headers["X-Model-Version"] = MODEL_VERSION

        return {
            "total_transactions": len(results),
            "predictions": results
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
