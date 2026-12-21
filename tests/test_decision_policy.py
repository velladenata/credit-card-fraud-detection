import json

import pytest

from retraining.decision_policy import (
    decide_retraining,
    save_decision_result,
)


def make_comparison():
    return {
        "source_id": "a" * 64,
        "batch_id": 1,
        "current_model_version": "sha256:" + "b" * 64,
        "candidate_model_version": "sha256:" + "c" * 64,
        "comparison_status": "comparison_completed",
        "eligible_for_decision": True,
        "label_coverage": 1.0,
        "matched_label_count": 1000,
        "current_metrics": {
            "confusion_matrix": {
                "tn": 950,
                "fp": 10,
                "fn": 12,
                "tp": 28,
            },
            "precision": 28 / 38,
            "recall": 0.70,
            "f1_score": 2 * 28 / (2 * 28 + 10 + 12),
            "average_precision": 0.80,
        },
        "candidate_metrics": {
            "confusion_matrix": {
                "tn": 949,
                "fp": 11,
                "fn": 8,
                "tp": 32,
            },
            "precision": 32 / 43,
            "recall": 0.80,
            "f1_score": 2 * 32 / (2 * 32 + 11 + 8),
            "average_precision": 0.82,
        },
    }


def test_recommends_candidate_when_all_policy_rules_pass():
    comparison = make_comparison()

    result = decide_retraining(comparison)

    assert result["decision"] == "recommend_candidate_for_review"
    assert result["eligible_for_decision"] is True
    assert result["human_approval_required"] is True
    assert result["promotion_action"] == "none"
    assert result["holdout_rows"] == 1000
    assert result["holdout_fraud_cases"] == 40


def test_keeps_current_model_when_candidate_performance_is_worse():
    comparison = make_comparison()

    comparison["candidate_metrics"] = {
        "confusion_matrix": {
            "tn": 948,
            "fp": 12,
            "fn": 15,
            "tp": 25,
        },
        "precision": 25 / 37,
        "recall": 0.625,
        "f1_score": 2 * 25 / (2 * 25 + 12 + 15),
        "average_precision": 0.75,
    }

    result = decide_retraining(comparison)

    assert result["decision"] == "keep_current"
    assert result["eligible_for_decision"] is True
    assert result["promotion_action"] == "none"


def test_holds_when_fraud_cases_are_insufficient():
    comparison = make_comparison()

    comparison["current_metrics"]["confusion_matrix"] = {
        "tn": 960,
        "fp": 11,
        "fn": 10,
        "tp": 19,
    }

    comparison["candidate_metrics"]["confusion_matrix"] = {
        "tn": 959,
        "fp": 12,
        "fn": 8,
        "tp": 21,
    }

    result = decide_retraining(comparison)

    assert result["decision"] == "hold"
    assert result["holdout_fraud_cases"] == 29
    assert result["eligible_for_decision"] is False


def test_holds_when_label_coverage_is_incomplete():
    comparison = make_comparison()
    comparison["label_coverage"] = 0.95

    result = decide_retraining(comparison)

    assert result["decision"] == "hold"
    assert result["eligible_for_decision"] is False


def test_holds_when_comparison_is_not_verified():
    comparison = make_comparison()
    comparison["comparison_status"] = "candidate_unverified"

    result = decide_retraining(comparison)

    assert result["decision"] == "hold"
    assert result["eligible_for_decision"] is False


def test_rejects_different_actual_label_distribution():
    comparison = make_comparison()

    comparison["candidate_metrics"]["confusion_matrix"] = {
        "tn": 951,
        "fp": 10,
        "fn": 13,
        "tp": 26,
    }

    with pytest.raises(ValueError, match="distribusi actual labels"):
        decide_retraining(comparison)


def test_rejects_invalid_confusion_matrix():
    comparison = make_comparison()
    comparison["current_metrics"]["confusion_matrix"]["tn"] = 2000

    with pytest.raises(ValueError, match="Jumlah confusion matrix"):
        decide_retraining(comparison)


def test_saves_decision_result_as_json(tmp_path):
    result = decide_retraining(make_comparison())
    output = tmp_path / "results" / "decision_001.json"

    saved_path = save_decision_result(result, output)

    assert saved_path.exists()

    with saved_path.open("r", encoding="utf-8") as file:
        saved = json.load(file)

    assert saved["decision"] == "recommend_candidate_for_review"
    assert saved["human_approval_required"] is True
    assert saved["promotion_action"] == "none"
