import hashlib

import pandas as pd
import pytest

from app.preprocessing import MODEL_FEATURES
from evaluation.evaluate_model import evaluate
from evaluation.save_results import save_evaluation_result
from evaluation.load_labels import build_label_pool, load_inference_log, load_actual_labels, select_labels_for_log, save_actual_labels


# ============================================================
# Synthetic fixture configuration
# ============================================================

# Identitas sintetis khusus fixture.
# Pada replay sesungguhnya, source_id dihitung dari byte CSV asli.
SYNTHETIC_SOURCE_BYTES = b"credit-card-fraud-evaluation-fixture-v1"
SOURCE_ID = hashlib.sha256(SYNTHETIC_SOURCE_BYTES).hexdigest()

MODEL_VERSION = "demo-v1"

FEATURE_COLUMNS = list(MODEL_FEATURES)

METADATA_COLUMNS = [
    "source_id",
    "pool_offset",
    "transaction_id",
    "batch_id",
    "model_version",
    "predicted_at_utc",
    "prediction",
    "label",
    "fraud_probability",
]

LOG_COLUMNS = FEATURE_COLUMNS + METADATA_COLUMNS


# ============================================================
# Synthetic inference log: 4 transactions, 42 columns
# ============================================================

def make_inference_log() -> pd.DataFrame:
    """Create a synthetic inference log following data contract v1.1."""

    predictions = [0, 1, 0, 1]

    # Generate 33 numeric model features.
    feature_data = {
        feature: [float(i + 1) for i in range(4)]
        for feature in FEATURE_COLUMNS
    }

    metadata = {
        "source_id": [SOURCE_ID] * 4,
        "pool_offset": [0, 1, 2, 3],
        "transaction_id": [
            f"{SOURCE_ID}:{i}" for i in range(4)
        ],
        "batch_id": [1] * 4,
        "model_version": [MODEL_VERSION] * 4,
        "predicted_at_utc": [
            f"2026-12-18T00:00:0{i}Z" for i in range(4)
        ],
        "prediction": predictions,
        "label": [
            "Legitimate" if prediction == 0 else "Fraud"
            for prediction in predictions
        ],
        "fraud_probability": [0.02, 0.92, 0.31, 0.85],
    }

    log = pd.DataFrame({**feature_data, **metadata})

    return log[LOG_COLUMNS]


# ============================================================
# Synthetic actual labels: deliberately shuffled
# ============================================================

def make_actual_labels() -> pd.DataFrame:
    """Create shuffled actual labels for the four transactions."""

    return pd.DataFrame(
        {
            "transaction_id": [
                f"{SOURCE_ID}:3",
                f"{SOURCE_ID}:0",
                f"{SOURCE_ID}:1",
                f"{SOURCE_ID}:2",
            ],
            "actual_label": [0, 0, 1, 1],
        }
    )


# ============================================================
# Fixture contract tests
# ============================================================

def test_inference_log_matches_42_column_contract():
    log = make_inference_log()

    assert len(FEATURE_COLUMNS) == 33
    assert len(METADATA_COLUMNS) == 9
    assert len(LOG_COLUMNS) == 42

    assert list(log.columns) == LOG_COLUMNS
    assert len(log) == 4

    assert "Class" not in log.columns

    assert all(
        pd.api.types.is_numeric_dtype(log[column])
        for column in FEATURE_COLUMNS
    )


def test_synthetic_transaction_identity_is_valid():
    log = make_inference_log()

    assert len(SOURCE_ID) == 64
    assert all(char in "0123456789abcdef" for char in SOURCE_ID)

    assert log["source_id"].nunique() == 1
    assert log["pool_offset"].tolist() == [0, 1, 2, 3]

    expected_ids = [
        f"{SOURCE_ID}:{i}" for i in range(4)
    ]

    assert log["transaction_id"].tolist() == expected_ids
    assert log["transaction_id"].is_unique


def test_actual_labels_are_shuffled_but_match_transactions():
    log = make_inference_log()
    labels = make_actual_labels()

    assert set(log["transaction_id"]) == set(labels["transaction_id"])
    assert log["transaction_id"].tolist() != labels["transaction_id"].tolist()


def test_fixture_expected_confusion_matrix_and_metrics():
    log = make_inference_log()
    labels = make_actual_labels()

    merged = log[["transaction_id", "prediction"]].merge(
        labels,
        on="transaction_id",
        how="left",
        validate="one_to_one",
    )

    tn = (
        (merged["prediction"] == 0)
        & (merged["actual_label"] == 0)
    ).sum()

    fp = (
        (merged["prediction"] == 1)
        & (merged["actual_label"] == 0)
    ).sum()

    fn = (
        (merged["prediction"] == 0)
        & (merged["actual_label"] == 1)
    ).sum()

    tp = (
        (merged["prediction"] == 1)
        & (merged["actual_label"] == 1)
    ).sum()

    assert (tn, fp, fn, tp) == (1, 1, 1, 1)

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_incomplete_labels_have_75_percent_coverage():
    log = make_inference_log()
    labels = make_actual_labels().iloc[:-1]

    merged = log[["transaction_id", "prediction"]].merge(
        labels,
        on="transaction_id",
        how="left",
        validate="one_to_one",
    )

    matched_count = merged["actual_label"].notna().sum()
    coverage = matched_count / len(log)

    assert matched_count == 3
    assert coverage == pytest.approx(0.75)


# ============================================================
# Permanent evaluator integration tests
# ============================================================

def test_evaluator_returns_expected_metrics():
    result = evaluate(make_inference_log(), make_actual_labels())

    assert result["status"] == "evaluated"
    assert result["predicted_count"] == 4
    assert result["matched_label_count"] == 4
    assert result["label_coverage"] == pytest.approx(1.0)

    assert result["confusion_matrix"] == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }

    assert result["metrics"]["precision"] == pytest.approx(0.5)
    assert result["metrics"]["recall"] == pytest.approx(0.5)
    assert result["metrics"]["f1_score"] == pytest.approx(0.5)

    # Synthetic model must not be eligible for production comparison.
    assert result["eligible_for_comparison"] is False


def test_evaluator_waits_for_missing_labels():
    labels = make_actual_labels().iloc[:-1]

    result = evaluate(make_inference_log(), labels)

    assert result["status"] == "waiting_labels"
    assert result["label_coverage"] == pytest.approx(0.75)
    assert result["metrics"]["f1_score"] is None
    assert result["eligible_for_comparison"] is False


def test_evaluator_rejects_duplicate_transaction_ids():
    log = make_inference_log()
    log.loc[1, "transaction_id"] = log.loc[0, "transaction_id"]

    with pytest.raises(ValueError, match="pool_offset"):
        evaluate(log, make_actual_labels())


def test_evaluator_rejects_mixed_model_versions():
    log = make_inference_log()
    log.loc[1, "model_version"] = "sha256:" + ("a" * 64)

    with pytest.raises(ValueError):
        evaluate(log, make_actual_labels())


def test_evaluator_blocks_unknown_model_version_with_incomplete_labels():
    log = make_inference_log()
    log["model_version"] = "unknown"
    labels = make_actual_labels().iloc[:-1]

    result = evaluate(log, labels)

    assert result["status"] == "unknown_version"
    assert result["eligible_for_comparison"] is False


def test_build_label_pool_uses_sha256_and_stable_sort(tmp_path):
    import hashlib

    source = tmp_path / "processed.csv"

    df = pd.DataFrame({
        "Time": [5, 1, 4, 2, 3, 6, 7, 8, 9, 9],
        "Class": [0, 1, 0, 1, 0, 1, 0, 1, 1, 0],
    })

    df.to_csv(source, index=False)

    expected_source_id = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    pool = build_label_pool(source)

    assert len(pool) == 2
    assert pool["transaction_id"].tolist() == [
        f"{expected_source_id}:0",
        f"{expected_source_id}:1",
    ]

    # Two rows with equal Time retain their original order.
    assert pool["actual_label"].tolist() == [1, 0]


def test_select_labels_for_log_matches_transaction_ids():
    log = make_inference_log()
    labels = make_actual_labels()

    selected = select_labels_for_log(labels, log)

    assert len(selected) == 4
    assert set(selected["transaction_id"]) == set(
        log["transaction_id"]
    )


def test_inference_log_csv_round_trip(tmp_path):
    source = tmp_path / "inference.csv"
    original = make_inference_log()

    original.to_csv(source, index=False)

    loaded = load_inference_log(source)

    assert loaded.shape == (4, 42)
    assert list(loaded.columns) == list(original.columns)


def test_actual_labels_csv_round_trip(tmp_path):
    output = tmp_path / "actual_labels.csv"
    original = make_actual_labels()

    saved_path = save_actual_labels(original, output)
    loaded = load_actual_labels(saved_path)

    pd.testing.assert_frame_equal(loaded, original)

def test_end_to_end_label_loading_and_evaluation(tmp_path):
    import hashlib

    # 1. Create a synthetic processed dataset.
    processed_path = tmp_path / "processed.csv"

    processed = pd.DataFrame({
        "Time": list(range(20)),
        "Class": [0] * 16 + [0, 1, 1, 0],
    })

    processed.to_csv(processed_path, index=False)

    # 2. Calculate source identity from exact CSV bytes.
    source_id = hashlib.sha256(
        processed_path.read_bytes()
    ).hexdigest()

    # 3. Create an inference log using the same identity.
    log = make_inference_log()

    log["source_id"] = source_id
    log["pool_offset"] = range(len(log))
    log["transaction_id"] = [
        f"{source_id}:{offset}"
        for offset in log["pool_offset"]
    ]

    log_path = tmp_path / "inference_001.csv"
    log.to_csv(log_path, index=False)

    # 4. Load inference log and build the label pool.
    loaded_log = load_inference_log(log_path)
    label_pool = build_label_pool(processed_path)

    # 5. Match labels using transaction_id.
    selected_labels = select_labels_for_log(
        label_pool,
        loaded_log,
    )

    # 6. Save and reload actual labels.
    labels_path = tmp_path / "actual_labels_001.csv"

    save_actual_labels(
        selected_labels,
        labels_path,
    )

    loaded_labels = load_actual_labels(labels_path)

    # 7. Evaluate the inference predictions.
    result = evaluate(
        loaded_log,
        loaded_labels,
    )

    assert result["status"] == "evaluated"
    assert result["predicted_count"] == 4
    assert result["matched_label_count"] == 4
    assert result["label_coverage"] == pytest.approx(1.0)

    assert result["confusion_matrix"] == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }

    assert result["metrics"]["precision"] == pytest.approx(0.5)
    assert result["metrics"]["recall"] == pytest.approx(0.5)
    assert result["metrics"]["f1_score"] == pytest.approx(0.5)


def test_save_evaluation_result_json(tmp_path):
    import json

    result = evaluate(
        make_inference_log(),
        make_actual_labels(),
    )

    output = tmp_path / "results" / "metrics_001.json"

    saved_path = save_evaluation_result(result, output)

    assert saved_path.exists()

    with saved_path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)

    assert loaded["status"] == "evaluated"
    assert loaded["batch_id"] == 1
    assert loaded["model_version"] == "demo-v1"
    assert loaded["confusion_matrix"]["tp"] == 1
    assert loaded["metrics"]["f1_score"] == pytest.approx(0.5)
    assert loaded["eligible_for_comparison"] is False
