from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

import hashlib
from pathlib import Path

import logging
from threading import Event

from .monitoring_store import save_prediction_events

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
)

# Lokasi artefak model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "fraud_detection_model.joblib"
)

# Fingerprint artefak untuk pencatatan monitoring
MODEL_VERSION = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()

# Muat model untuk prediksi
model = joblib.load(MODEL_PATH)

logger = logging.getLogger(__name__)
MONITORING_LOGGING_FAILED = Event()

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


def record_prediction_events_safely(
    transactions: list[dict],
    prediction_results: list[dict],
    source: str,
) -> None:
    try:
        save_prediction_events(
            transactions=transactions,
            prediction_results=prediction_results,
            source=source,
            model_version=MODEL_VERSION,
        )

    except Exception:
        MONITORING_LOGGING_FAILED.set()
        logger.exception(
            "Pencatatan monitoring gagal; "
            "hasil prediksi tetap dikembalikan."
        )

# SHARED PREDICTION FUNCTION


def predict_transactions(transactions, source):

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

    record_prediction_events_safely(
        transactions=transactions,
        prediction_results=results,
        source=source,
    )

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
def realtime_inference(transaction: Transaction):

    try:

        # One transaction
        data = [transaction.model_dump()]

        # Prediction
        results = predict_transactions(data, source="realtime")

        return results[0]

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


# BATCH INFERENCE

@app.post("/predict/batch")
def batch_inference(transactions: list[Transaction]):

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
        results = predict_transactions(data, source="batch")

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
