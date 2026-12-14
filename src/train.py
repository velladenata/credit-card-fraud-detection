import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import yaml
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.preprocessing import MODEL_FEATURES

DATASET_PATH = Path("data/processed/creditcard_processed.csv")
DVC_FILE_PATH = Path("data/processed/creditcard_processed.csv.dvc")
DATASET_VERSION = "v3.1-featured"
EXPERIMENT_NAME = "credit-card-fraud-detection"
REGISTERED_MODEL_NAME = "fraud-detection-model"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train dan log model Fraud Detection ke MLflow DagsHub."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["logreg", "rf", "xgb"],
        help="Pilihan algoritma: logreg, rf, atau xgb",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Nama run di MLflow (contoh: v5_rf_balanced)",
    )
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--c-reg", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Catat eksperimen tanpa mendaftarkan versi baru ke Model Registry",
    )
    return parser.parse_args()


def get_dvc_md5(dvc_path: Path) -> str:
    if not dvc_path.exists():
        return "unknown"
    with open(dvc_path, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    outs = meta.get("outs", [])
    return outs[0].get("md5", "unknown") if outs else "unknown"


def get_git_info() -> tuple[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
        return commit, branch
    except Exception:
        return "unknown", "unknown"


def load_and_split_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {DATASET_PATH}. Jalankan 'python -m dvc pull' terlebih dahulu."
        )

    df = pd.read_csv(DATASET_PATH)
    missing_cols = [c for c in MODEL_FEATURES + ["Class"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom tidak lengkap di dataset: {missing_cols}")

    df = df.sort_values("Time").reset_index(drop=True)
    split_index = int(len(df) * 0.8)

    X = df[MODEL_FEATURES]
    y = df["Class"]

    return (
        X.iloc[:split_index].copy(),
        X.iloc[split_index:].copy(),
        y.iloc[:split_index].copy(),
        y.iloc[split_index:].copy(),
    )


def build_model(args, scale_pos_weight: float) -> dict:
    if args.model == "logreg":
        params = {
            "scaler": "StandardScaler",
            "C": args.c_reg,
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": args.random_state,
        }
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=args.c_reg,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=args.random_state,
                    ),
                ),
            ]
        )
        return {
            "algorithm": "Logistic Regression",
            "flavor": "sklearn",
            "params": params,
            "model": model,
            "default_run_name": f"logreg_C{args.c_reg}",
        }

    if args.model == "rf":
        n_estimators = args.n_estimators if args.n_estimators is not None else 100
        max_depth = args.max_depth if args.max_depth is not None else 10
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": "balanced_subsample",
            "random_state": args.random_state,
        }
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=args.random_state,
            n_jobs=-1,
        )
        return {
            "algorithm": "Random Forest",
            "flavor": "sklearn",
            "params": params,
            "model": model,
            "default_run_name": f"rf_n{n_estimators}_d{max_depth}",
        }

    n_estimators = args.n_estimators if args.n_estimators is not None else 300
    max_depth = args.max_depth if args.max_depth is not None else 5
    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": args.learning_rate,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "eval_metric": "aucpr",
        "random_state": args.random_state,
    }
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=args.learning_rate,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=args.random_state,
        n_jobs=-1,
    )
    return {
        "algorithm": "XGBoost",
        "flavor": "xgboost",
        "params": params,
        "model": model,
        "default_run_name": f"xgb_n{n_estimators}_d{max_depth}_lr{args.learning_rate}",
    }


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_curve = (
        2 * (precisions[:-1] * recalls[:-1])
        / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    )
    best_idx = int(np.argmax(f1_curve))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "best_f1_threshold": float(thresholds[best_idx]),
        "best_f1_at_optimal_threshold": float(f1_curve[best_idx]),
    }


def save_plots(y_true, y_pred, y_prob, run_name: str, out_dir: Path) -> list[Path]:
    cm_path = out_dir / "confusion_matrix.png"
    pr_path = out_dir / "pr_curve.png"

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Fraud", "Fraud"],
        yticklabels=["Not Fraud", "Fraud"],
    )
    plt.title(f"Confusion Matrix: {run_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 4))
    plt.plot(recalls, precisions, label=f"PR-AUC = {pr_auc:.4f}")
    plt.title(f"Precision-Recall Curve: {run_name}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr_path, dpi=150)
    plt.close()

    return [cm_path, pr_path]


def main():
    args = parse_args()
    load_dotenv()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI belum diset. Salin .env.example menjadi .env lalu isi token."
        )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = mlflow.MlflowClient()

    dataset_md5 = get_dvc_md5(DVC_FILE_PATH)
    git_commit, git_branch = get_git_info()

    print("Memuat dataset DVC dan melakukan chronological split 80/20...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    cfg = build_model(args, scale_pos_weight)
    model = cfg["model"]
    run_name = args.run_name or cfg["default_run_name"]
    reg_name = None if args.no_register else REGISTERED_MODEL_NAME

    print(
        f"Train: {X_train.shape} (fraud={int(y_train.sum())}) | "
        f"Test: {X_test.shape} (fraud={int(y_test.sum())})"
    )
    print(f"[RUN] Melatih {run_name} ({cfg['algorithm']})...")

    input_example = X_test.head(3)

    with mlflow.start_run(run_name=run_name) as run:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_pred, y_prob)

        mlflow.set_tags(
            {
                "dataset_name": DATASET_PATH.name,
                "dataset_version": DATASET_VERSION,
                "dataset_md5": dataset_md5,
                "split_strategy": "chronological_80_20",
                "git_commit": git_commit,
                "git_branch": git_branch,
                "algorithm": cfg["algorithm"],
                "model_flavor": cfg["flavor"],
                "sklearn_version": sklearn.__version__,
            }
        )

        mlflow.log_params(
            {
                **cfg["params"],
                "n_features": len(MODEL_FEATURES),
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "train_fraud_count": int(y_train.sum()),
                "test_fraud_count": int(y_test.sum()),
            }
        )
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            for plot_path in save_plots(y_test, y_pred, y_prob, run_name, tmp_path):
                mlflow.log_artifact(str(plot_path), artifact_path="plots")

        signature = infer_signature(input_example, model.predict_proba(input_example))
        if cfg["flavor"] == "xgboost":
            model_info = mlflow.xgboost.log_model(
                xgb_model=model,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=reg_name,
            )
        else:
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=reg_name,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

        version = getattr(model_info, "registered_model_version", None)
        if version is None and reg_name is not None:
            mvs = client.search_model_versions(f"run_id='{run.info.run_id}'")
            version = mvs[0].version if mvs else "unknown"

        print(
            f"\nSelesai: {run_name} | Registry Version: {version or 'not-registered'}\n"
            f"PR-AUC   : {metrics['pr_auc']:.4f}\n"
            f"ROC-AUC  : {metrics['roc_auc']:.4f}\n"
            f"F1-Score : {metrics['f1_score']:.4f} (best threshold ~ {metrics['best_f1_threshold']:.4f})\n"
            f"Precision: {metrics['precision']:.4f}\n"
            f"Recall   : {metrics['recall']:.4f}\n"
            f"Run ID   : {run.info.run_id}"
        )


if __name__ == "__main__":
    main()