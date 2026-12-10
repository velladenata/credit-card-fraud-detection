import numpy as np
import pandas as pd
import pytest

from app.preprocessing import(
    RAW_FEATURES,
    MODEL_FEATURES,
    preprocess_transaction
)

@pytest.fixture
def valid_transaction():
    """"Membuat satu transaksi dengan 30 fitur asli."""
    return{
        feature: 0.0 for feature in RAW_FEATURES
    }

def test_preprocessing_output_shape(valid_transaction):
    result = preprocess_transaction(valid_transaction)

    assert result.shape == (1,33)

def test_preprocessing_output_features(valid_transaction):
    result = preprocess_transaction(valid_transaction)

    assert list(result.columns) == MODEL_FEATURES

def test_amount_log_transformation(valid_transaction):
    valid_transaction['Amount'] = 100.0

    result = preprocess_transaction(valid_transaction)

    assert result['Amount_log'].iloc[0] == pytest.approx(
        np.log1p(100)
    )

def test_invalid_negative_amount(valid_transaction):
    valid_transaction['Amount'] = -10.0

    with pytest.raises(ValueError):
        preprocess_transaction(valid_transaction)

def test_invalid_negative_time(valid_transaction):
    valid_transaction["Time"] = -10.0

    with pytest.raises(ValueError):
        preprocess_transaction(valid_transaction)

def test_missing_feature(valid_transaction):
    del valid_transaction["V1"]

    with pytest.raises(ValueError):
        preprocess_transaction(valid_transaction)


def test_non_numeric_value(valid_transaction):
    valid_transaction["Amount"] = "invalid"

    with pytest.raises(ValueError):
        preprocess_transaction(valid_transaction)


def test_infinity_value(valid_transaction):
    valid_transaction["Amount"] = float("inf")

    with pytest.raises(ValueError):
        preprocess_transaction(valid_transaction)


def test_dataframe_input(valid_transaction):
    transaction_df = pd.DataFrame([valid_transaction])

    result = preprocess_transaction(transaction_df)

    assert result.shape == (1, 33)