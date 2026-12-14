import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from dotenv import load_dotenv

from app.preprocessing import MODEL_FEATURES

REGISTERED_MODEL_NAME = "fraud-detection-model"
PROD_MODEL_PATH = Path("models/fraud_detection_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Promosikan atau rollback versi model dari MLflow Model Registry ke folder models/."
    )
    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="Nomor versi model di MLflow Registry (contoh: 3 untuk promote, atau 2 untuk rollback).",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default="Promosi model dari MLflow Model Registry",
        help="Alasan promosi atau rollback (tercatat di metadata).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    load_dotenv()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI belum diset di file .env")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = mlflow.MlflowClient()

    mv = client.get_model_version(name=REGISTERED_MODEL_NAME, version=args.version)
    run = client.get_run(mv.run_id)
    tags = run.data.tags
    metrics = run.data.metrics
    flavor = tags.get("model_flavor", "sklearn")
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{args.version}"

    print(
        f"Menarik {REGISTERED_MODEL_NAME} versi {args.version} dari MLflow Registry "
        f"(run_id={mv.run_id}, flavor={flavor})..."
    )

    if flavor == "xgboost":
        loaded_model = mlflow.xgboost.load_model(model_uri)
    else:
        loaded_model = mlflow.sklearn.load_model(model_uri)

    # Validasi kontrak API produksi sebelum menimpa model aktif
    if not hasattr(loaded_model, "feature_names_in_") or not hasattr(
        loaded_model, "classes_"
    ):
        raise RuntimeError(
            "Model gagal validasi kontrak API: atribut feature_names_in_ atau classes_ tidak ditemukan."
        )

    if list(loaded_model.feature_names_in_) != list(MODEL_FEATURES):
        raise RuntimeError(
            "Urutan atau jumlah fitur model tidak sesuai dengan 33 MODEL_FEATURES di app/preprocessing.py."
        )

    PROD_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(loaded_model, PROD_MODEL_PATH)

    try:
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias="champion",
            version=args.version,
        )
        alias_status = "@champion updated"
    except Exception:
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=args.version,
            key="deployment_status",
            value="champion",
        )
        alias_status = "tag deployment_status=champion updated"

    metadata = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "model_version": str(args.version),
        "run_id": mv.run_id,
        "run_name": tags.get("mlflow.runName", "unknown"),
        "algorithm": tags.get("algorithm", "unknown"),
        "model_flavor": flavor,
        "dataset_version": tags.get("dataset_version", "unknown"),
        "dataset_md5": tags.get("dataset_md5", "unknown"),
        "metrics": {
            "pr_auc": round(metrics.get("pr_auc", 0.0), 6),
            "roc_auc": round(metrics.get("roc_auc", 0.0), 6),
            "f1_score": round(metrics.get("f1_score", 0.0), 6),
            "precision": round(metrics.get("precision", 0.0), 6),
            "recall": round(metrics.get("recall", 0.0), 6),
            "best_f1_threshold": round(metrics.get("best_f1_threshold", 0.5), 6),
        },
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "reason": args.reason,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Berhasil! Model aktif di {PROD_MODEL_PATH} sekarang memakai versi {args.version} ({alias_status})."
    )
    print(f"Metadata lineage tersimpan di {METADATA_PATH}.")

    if flavor == "xgboost":
        print(
            "\nPERHATIAN: Model ini memakai XGBoost. Pastikan 'xgboost' ditambahkan ke requirements.txt "
            "serta endpoint /health dan tests/test_api.py disesuaikan sebelum merge ke main."
        )


if __name__ == "__main__":
    main()