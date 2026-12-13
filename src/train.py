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
            f"Dataset tidak ditemukan di {DATASET_PATH}. Jalankan dvc pull terlebih dahulu."
        )

    df = pd.read_csv(DATASET_PATH)

    missing_cols = [c for c in MODEL_FEATURES + ["Class"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom tidak lengkap di dataset: {missing_cols}")

    # Pertahankan chronological split 80/20 agar konsisten dengan baseline tim
    df = df.sort_values("Time").reset_index(drop=True)
    split_index = int(len(df) * 0.8)

    X = df[MODEL_FEATURES]
    y = df["Class"]

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()
    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    return X_train, X_test, y_train, y_test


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


def build_candidates(scale_pos_weight: float) -> list[dict]:
    return [
        {
            "run_name": "v1_logreg_baseline",
            "algorithm": "Logistic Regression (Scaled Pipeline)",
            "flavor": "sklearn",
            "params": {
                "scaler": "StandardScaler",
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": 42,
            },
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        },
        {
            "run_name": "v2_rf_baseline",
            "algorithm": "Random Forest (Baseline)",
            "flavor": "sklearn",
            "params": {
                "n_estimators": 100,
                "max_depth": 10,
                "class_weight": "balanced_subsample",
                "random_state": 42,
            },
            "model": RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        },
        {
            "run_name": "v3_rf_tuned",
            "algorithm": "Random Forest (Tuned)",
            "flavor": "sklearn",
            "params": {
                "n_estimators": 200,
                "max_depth": 16,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
                "random_state": 42,
            },
            "model": RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        },
        {
            "run_name": "v4_xgb_challenger",
            "algorithm": "XGBoost (Challenger)",
            "flavor": "xgboost",
            "params": {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "eval_metric": "aucpr",
                "random_state": 42,
            },
            "model": XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            ),
        },
    ]


def main():
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI belum diset di file .env")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = mlflow.MlflowClient()

    dataset_md5 = get_dvc_md5(DVC_FILE_PATH)
    git_commit, git_branch = get_git_info()

    print("Memuat dataset dan melakukan chronological split 80/20...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    print(
        f"Train: {X_train.shape} (fraud={int(y_train.sum())}) | "
        f"Test: {X_test.shape} (fraud={int(y_test.sum())})"
    )

    candidates = build_candidates(scale_pos_weight)
    summary = []
    input_example = X_test.head(3)

    for cfg in candidates:
        run_name = cfg["run_name"]
        model = cfg["model"]
        print(f"\n[RUN] Melatih {run_name} ({cfg['algorithm']})...")

        with mlflow.start_run(run_name=run_name) as run:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, y_pred, y_prob)

            # Data dan code lineage tags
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
                plot_paths = save_plots(
                    y_test, y_pred, y_prob, run_name, Path(tmp_dir)
                )
                for path in plot_paths:
                    mlflow.log_artifact(str(path), artifact_path="plots")

            signature = infer_signature(input_example, model.predict_proba(input_example))
            if cfg["flavor"] == "xgboost":
                model_info = mlflow.xgboost.log_model(
                    xgb_model=model,
                    artifact_path="model",
                    signature=signature,
                    input_example=input_example,
                    registered_model_name=REGISTERED_MODEL_NAME,
                )
            else:
                model_info = mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    signature=signature,
                    input_example=input_example,
                    registered_model_name=REGISTERED_MODEL_NAME,
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )

            version = getattr(model_info, "registered_model_version", None)
            if version is None:
                mvs = client.search_model_versions(f"run_id='{run.info.run_id}'")
                version = mvs[0].version if mvs else "unknown"

            summary.append(
                {
                    "run_name": run_name,
                    "algorithm": cfg["algorithm"],
                    "flavor": cfg["flavor"],
                    "version": str(version),
                    "run_id": run.info.run_id,
                    **metrics,
                }
            )

            print(
                f"Selesai {run_name} | Registry v{version} | "
                f"PR-AUC: {metrics['pr_auc']:.4f} | "
                f"F1: {metrics['f1_score']:.4f} | "
                f"Recall: {metrics['recall']:.4f} | "
                f"Precision: {metrics['precision']:.4f}"
            )

    summary_df = pd.DataFrame(summary).sort_values("pr_auc", ascending=False)
    print("\n=== RINGKASAN EKSPERIMEN (DIURUTKAN BERDASARKAN PR-AUC) ===")
    print(
        summary_df[
            [
                "version",
                "run_name",
                "pr_auc",
                "roc_auc",
                "f1_score",
                "precision",
                "recall",
                "best_f1_threshold",
            ]
        ].to_string(index=False)
    )

    champion = summary_df.iloc[0]
    champ_version = str(champion["version"])
    if champ_version != "unknown":
        try:
            client.set_registered_model_alias(
                name=REGISTERED_MODEL_NAME,
                alias="champion",
                version=champ_version,
            )
            print(
                f"\nAlias '@champion' berhasil dipasang ke {REGISTERED_MODEL_NAME} versi {champ_version} "
                f"({champion['run_name']}, PR-AUC={champion['pr_auc']:.4f})."
            )
        except Exception as exc:
            client.set_model_version_tag(
                name=REGISTERED_MODEL_NAME,
                version=champ_version,
                key="deployment_status",
                value="champion",
            )
            print(
                f"\nServer tidak mendukung alias ({exc}). "
                f"Tag deployment_status='champion' dipasang ke versi {champ_version}."
            )


if __name__ == "__main__":
    main()