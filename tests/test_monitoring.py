import pandas as pd
import pytest
from app.monitoring import (
    MONITORING_FEATURES,
    validate_monitoring_data,
    calculate_data_drift
)


# Fungsi test untuk menguji menolak data kosong dengan error yang diharapkan
def test_rejects_empty_monitoring_data():
    empty_data = pd.DataFrame()

    with pytest.raises(ValueError, match="tidak boleh kosong"):
        validate_monitoring_data(empty_data, "current")


# Fungsi test untuk menguji data memiliki fitur lengkap yaitu 29 kolom
def test_accepts_complete_monitoring_data():
    data = pd.DataFrame({
        feature: [0.0, 1.0]
        for feature in MONITORING_FEATURES
    })

    assert validate_monitoring_data(data, "current") is None

# Fungsi test untuk menguji kolom yang hilang


@pytest.mark.parametrize("missing_feature", MONITORING_FEATURES)
def test_rejects_missing_required_feature(missing_feature):
    data = pd.DataFrame({
        column: [0.0, 1.0]
        for column in MONITORING_FEATURES
    })

    data = data.drop(columns=[missing_feature])

    with pytest.raises(ValueError, match=rf"\b{missing_feature}\b"):
        validate_monitoring_data(data, "current")

# Tiga Fungsi test dijadikan satu fungsi -> Untuk menguji nilai bukan angka, NULL, dan infinite


@pytest.mark.parametrize("feature", MONITORING_FEATURES)
@pytest.mark.parametrize(
    "invalid_value",
    ["bukan angka", float("nan"), float("inf")]
)
def test_rejects_invalid_feature_values(feature, invalid_value):
    data = pd.DataFrame({
        column: [0.0, 1.0]
        for column in MONITORING_FEATURES
    })

    data[feature] = [invalid_value, 1.0]

    with pytest.raises(ValueError, match=rf"\b{feature}\b"):
        validate_monitoring_data(data, "current")


def test_rejects_negative_amount():
    data = pd.DataFrame({
        feature: [0.0, 1.0]
        for feature in MONITORING_FEATURES
    })

    data["Amount"] = [-10.0, 1.0]

    with pytest.raises(ValueError, match="Amount tidak boleh negatif"):
        validate_monitoring_data(data, "current")


@pytest.mark.parametrize(
    "feature",
    [name for name in MONITORING_FEATURES if name.startswith("V")]
)
def test_accepts_negative_v_features(feature):
    data = pd.DataFrame({
        column: [0.0, 1.0]
        for column in MONITORING_FEATURES
    })

    data[feature] = [-5.0, -1.0]

    assert validate_monitoring_data(data, "current") is None


def test_identical_data_has_no_drift():
    data = pd.DataFrame({
        feature: [0.0, 1.0, 2.0]
        for feature in MONITORING_FEATURES
    })

    results = calculate_data_drift(data, data.copy())

    assert len(results) == len(MONITORING_FEATURES)
    assert all(item["ks_statistic"] == 0.0 for item in results)
    assert all(item["drift_flag"] is False for item in results)


@pytest.mark.parametrize("shifted_feature", MONITORING_FEATURES)
def test_flags_shift_only_in_changed_feature(shifted_feature):
    reference_data = pd.DataFrame({
        column: [0.0, 1.0, 2.0]
        for column in MONITORING_FEATURES
    })

    current_data = reference_data.copy()
    current_data[shifted_feature] = current_data[shifted_feature] + 10.0

    results = calculate_data_drift(reference_data, current_data)

    results_by_feature = {
        item["feature"]: item
        for item in results
    }

    assert len(results) == len(MONITORING_FEATURES)
    assert set(results_by_feature) == set(MONITORING_FEATURES)

    for feature, item in results_by_feature.items():
        if feature == shifted_feature:
            assert item["ks_statistic"] == 1.0
            assert item["drift_flag"] is True
        else:
            assert item["ks_statistic"] == 0.0
            assert item["drift_flag"] is False


@pytest.mark.parametrize("feature", MONITORING_FEATURES)
def test_rejects_nullable_missing_values(feature):
    data = pd.DataFrame({
        column: [0.0, 1.0]
        for column in MONITORING_FEATURES
    })

    data[feature] = pd.Series(
        [pd.NA, 1.0],
        dtype="Float64"
    )

    with pytest.raises(ValueError, match=rf"\b{feature}\b"):
        validate_monitoring_data(data, "current")
