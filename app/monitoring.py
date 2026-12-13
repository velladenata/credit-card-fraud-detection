import pandas as pd
# ks_2samp -> membandingkan distribusi dua kelompok
from scipy.stats import ks_2samp
import numpy as np

# Menyimpan 29 fitur yang dipilih
MONITORING_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Menyimpan ambang batas KS sementara 0.10
KS_THRESHOLD = 0.10


# Fungsi validasi struktur input
# data -> DataFrame yang ingin diperiksa
# data_name -> kelompok data misalnya "reference"/"current", untuk memperjelas pesan error
def validate_monitoring_data(data: pd.DataFrame, data_name: str) -> None:

    # Memastika input beneran DataFrame
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{data_name} harus berupa pandas DataFrame.")

    # Memastikan data tidak kosong
    if data.empty:
        raise ValueError(f"{data_name} tidak boleh kosong.")

    missing_features = [
        feature
        for feature in MONITORING_FEATURES
        if feature not in data.columns
    ]

    # Cek kolom hilang
    if missing_features:
        raise ValueError(
            f"{data_name} kehilangan fitur wajib: {missing_features}"
        )

    for feature in MONITORING_FEATURES:
        values = data[feature]

        # Memastikan data tidak mengadung nilai berupa angka real
        if not pd.api.types.is_any_real_numeric_dtype(values):
            raise ValueError(
                f"{data_name}: {feature} harus berupa angka real.")

        numeric_values = values.to_numpy(dtype=float, na_value=np.nan)

        # memastikan data tidak mengandung nilai null atau infinite
        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"{data_name}: {feature} mengandung NaN atau infinity.")

    # Memastikan data amount tidak negatif
    if (data["Amount"] < 0).any():
        raise ValueError(f"{data_name}: Amount tidak boleh negatif.")


def calculate_data_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame
) -> list[dict]:

    # Validasi kedua kelompok data
    validate_monitoring_data(reference_data, "reference")
    validate_monitoring_data(current_data, "current")

    results = []

    for feature in MONITORING_FEATURES:
        feature_ks = ks_2samp(
            reference_data[feature].to_numpy(dtype=float),
            current_data[feature].to_numpy(dtype=float)
        )

        results.append({
            "feature": feature,
            "ks_statistic": float(feature_ks.statistic),
            "p_value": float(feature_ks.pvalue),
            "drift_flag": bool(feature_ks.statistic >= KS_THRESHOLD)
        })

    return results
