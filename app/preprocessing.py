
import numpy as np
import pandas as pd


# ==========================================
# 1. DEFINISI FITUR
# ==========================================

# 30 fitur transaksi asli dari dataset
RAW_FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

# 3 fitur tambahan hasil feature engineering
ENGINEERED_FEATURES = [
    "Amount_log",
    "Hour_sin",
    "Hour_cos"
]

# Total 33 fitur yang digunakan model
MODEL_FEATURES = (
    RAW_FEATURES + ENGINEERED_FEATURES
)


# ==========================================
# 2. PREPROCESSING TRANSAKSI
# ==========================================

def preprocess_transaction(
    transaction,
    expected_features=None
):
    """
    Menerima transaksi dengan 30 fitur asli.

    Melakukan:
    1. Validasi data.
    2. Konversi tipe data.
    3. Feature engineering.
    4. Pengaturan urutan fitur.

    Menghasilkan DataFrame berisi 33 fitur
    yang siap digunakan oleh model.
    """

    # --------------------------------------
    # A. Mengubah input menjadi DataFrame
    # --------------------------------------

    if isinstance(transaction, dict):

        data = pd.DataFrame([transaction])

    elif isinstance(transaction, pd.DataFrame):

        data = transaction.copy()

    else:

        raise TypeError(
            "Input harus berupa dictionary "
            "atau pandas DataFrame."
        )

    # --------------------------------------
    # B. Memeriksa fitur yang dibutuhkan
    # --------------------------------------

    missing_columns = [
        col for col in RAW_FEATURES
        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Fitur transaksi tidak lengkap: "
            f"{missing_columns}"
        )

    # Mengambil hanya 30 fitur asli.
    # Kolom Class dan kolom tambahan lainnya
    # tidak digunakan sebagai input model.

    X = data[RAW_FEATURES].copy()

    # --------------------------------------
    # C. Data Validation
    # --------------------------------------

    for col in RAW_FEATURES:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    # Memeriksa missing values

    if X.isnull().any().any():

        bad_columns = X.columns[
            X.isnull().any()
        ].tolist()

        raise ValueError(
            f"Terdapat missing values atau "
            f"nilai non-numerik: {bad_columns}"
        )

    # Memeriksa infinity values

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Data mengandung infinity values."
        )

    # Time dan Amount tidak boleh negatif

    if (X["Time"] < 0).any():

        raise ValueError(
            "Time tidak boleh negatif."
        )

    if (X["Amount"] < 0).any():

        raise ValueError(
            "Amount tidak boleh negatif."
        )

    # --------------------------------------
    # D. Feature Engineering
    # --------------------------------------

    # 1. Amount Log Transformation

    X["Amount_log"] = np.log1p(X["Amount"])

    # 2. Mengubah Time menjadi Hour

    hour = ((X["Time"] % 86400) // 3600).astype(int)

    # 3. Hour Sin

    X["Hour_sin"] = np.sin(2 * np.pi * hour / 24)

    # 4. Hour Cos

    X["Hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # --------------------------------------
    # E. Mengatur Urutan Fitur
    # --------------------------------------

    if expected_features is None:

        expected_features = MODEL_FEATURES

    expected_features = list(
        expected_features
    )

    # Memastikan fitur model sesuai
    if (
        len(expected_features) != len(MODEL_FEATURES)
        or set(expected_features) != set(MODEL_FEATURES)
    ):

        raise ValueError(
            "Struktur fitur tidak sesuai dengan "
            "33 fitur hasil preprocessing."
        )

    # Mengikuti urutan fitur saat training

    X = X[expected_features]

    return X
