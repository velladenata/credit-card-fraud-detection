from scipy.stats import ks_2samp
from pathlib import Path
import pandas as pd
import joblib
from app.monitoring import calculate_data_drift

# Inisialisasi variabel root repository
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Inisialisasi dataset processed
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "creditcard_processed.csv"

# DATA PROCESSED
# Inisialisasi dataframe
data = pd.read_csv(DATA_PATH)
# Cek ukuran dan kolom dataset
print("Ukuran dataset: ", data.shape)
print("Daftar kolom: ", data.columns.tolist())
# Cek distribusi class
print("\nDistribusi Class:")
print(data["Class"].value_counts())
# MODEL
# Cek apakah fitur current data cocok dengan fitur model?
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_model.joblib"
# Inisialisasi model
model = joblib.load(MODEL_PATH)
# Cek model
print("Jenis model: ", type(model).__name__)
print("Jumlah fitur: ", model.n_features_in_)
print("Nama fitur: ", model.feature_names_in_.tolist())


# Mengurutkan transaksi berdasarkan waktunya
data = data.sort_values("Time").reset_index(drop=True)
print("\nWaktu transaksi pertama: ", data["Time"].min())
print("Waktu transaksi terakhir: ", data["Time"].max())
print("Apakah waktu sudah terurut? ", data["Time"].is_monotonic_increasing)
# Split data menjadi  reference data dan current dengan 8:2 mengikuti pembagian train-test-split
# reference data-> data train atau data periode tertentu yang menjadi patokan
# current data-> data yang baru masuk dan yang di cek data driftnya
split_index = int(len(data)*0.8)
print("\nBatas pembagian dataset: ", split_index)
reference_data = data.iloc[:split_index].copy()
current_data = data.iloc[split_index:].copy()
print("Ukuran reference data: ", reference_data.shape)
print("Ukuran current data: ", current_data.shape)
# Cek distribusi class pada reference data dan current data
print("Distribusi reference data class: ")
print(reference_data["Class"].value_counts())
print("Distribusi current data class:")
print(current_data["Class"].value_counts())

print("\n------------------------------------------------------------------")

# DAFTAR FITUR YANG DI MONITORING
# -> V1-V28
# -> Amount
# Membuat variabel list comprehension yaitu variabel yang menampung fitur yang didaftar dengan cara list loop
monitoring_features = [f"V{i}" for i in range(1, 29)]
# Menambah fitur amount
monitoring_features.append("Amount")
print("Daftar fitur: ", monitoring_features)
print("Jumlah fitur: ", len(monitoring_features))


# INTI MONITORING -> MENDETEKSI DATA DRIFT DENGAN METODE METRIK KS
# ks-> adalah mencari nilai terbesar dari selisih absolut pada ECDF(fungsi distribusi kumulatif  )kedua data

# CONTOH MENDETEKSI DISTRIBUSI DATA DENGAN METODE KS PADA RENTANG NILAI 100 (ASLINYA AKAN DILAKUKAN DI SELURUH RENTANG NILAI)
# Contohnyakita membandingkan kedua data pada kolom amount
reference_amount = reference_data["Amount"]
current_amount = current_data["Amount"]
# tampilkan kedua data pada kolom amount
print("Reference Amount:")
print(reference_amount.head())
print("Current Amount")
print(current_amount.head())
x = 100  # Contoh rentang nilai di 100
reference_ecdf = (reference_amount <= 100).mean()
current_ecdf = (current_amount <= 100).mean()
print("Reference ecdf: ", reference_ecdf)
print("Current_ecdf: ", current_ecdf)

# Hasil dari ecdf dengan batas 100 tersebut akan menjadi
# Reference ecdf: 0.7951052956207595 -> artinya terdapat 79.21% transaksi memiliki amount <= 100 pada reference data
# Current_ecdf: 0.8256793430373947 -> artinya terdapat 82.56% transaksi memiliki amount <= 100 pada current_data
# Maka metrik ks (0-1) didapatkan 0.822137-0.792127 = 0.03001 -> ks_statistik adalah 3%

# Hasil diatas hanya contoh dalam memeriksa metrik pada batas 100, sedangkan metode KS memeriksa diseluruh rentang nilai atau batas

# Metode KS

# Contohnya pada Kolom Amount
ks_result = ks_2samp(reference_amount, current_amount)
print("KS Statistic: ", ks_result.statistic)
print("P-value: ", ks_result.pvalue)
# ks-statistic: Selisih terbesar antara proporsi kumulatif reference dan current pada suatu batas amount
# Mencari lokasi batas dari selisih terbesar
x_max = ks_result.statistic_location
print("Amount pada selisih maksimum: ", x_max)
print("Reference ECDF: ", (reference_amount <= x_max).mean())
print("Current ECDF: ", (current_amount <= x_max).mean())

print("\n--------------------------------------------------------------------------------------\n")

# MONITORING DATA
# Periksa seluruh 29 fitur -> Untuk membandingkan fitur mana yang distribusinya paling berbeda antara reference dan current

# Step 1 Hitung KS Untuk setiap fitur
feature_results = []
for feature in monitoring_features:

    feature_ks = ks_2samp(
        reference_data[feature],
        current_data[feature]
    )

    feature_results.append({
        "feature": feature,
        "ks_statistic": feature_ks.statistic,
        "P-value": feature_ks.pvalue
    })

# Step 2 Tampilkan hasilnya sebagai tabel
drift_summary = pd.DataFrame(feature_results)

drift_summary = drift_summary.sort_values(
    "ks_statistic",
    ascending=False
)

print(drift_summary.to_string(index=False))

# Step 3 aturan awal untuk penentu data drift

KS_THRESHOLD = 0.10

drift_summary["drift_flag"] = (
    drift_summary["ks_statistic"] >= KS_THRESHOLD
)

print(
    "\n",
    drift_summary[["feature", "ks_statistic",
                  "drift_flag"]].to_string(index=False)
)

drift_count = (drift_summary['drift_flag'].value_counts())
print("Jumlah fitur drift: ", drift_count)


print("\n-----------------------------------------------------------\n")

# UJI ATURAN METRIK DENGAN DATA KONTROL
# Kita mencoba membandingkan dua kelompok yaitu reference dan current, tetapi berasal dari sumber data yang sama
# control_current -> sampel acak sebanyak current_data yaitu 56.746
# control_reference -> seluruh baris reference yang tidak terambil sebagai sampel tersebut
# Tidak ada baris yang tumpang tindih antara dua kelompok
# Harapannya adalah kedua data tidak ada perubahan karena berasal dari sumber kelompok yang sama
# Jika ada perubahan berarti ada kesalahan dalam penentuan aturan metrik

control_current = reference_data.sample(
    n=len(current_data),
    random_state=42
)

control_reference = reference_data.drop(index=control_current.index)

overlap = control_reference.index.intersection(control_current.index)

print("\nUkuran control reference: ", control_reference.shape)
print("Ukuran control current: ", control_current.shape)
print("Jumlah baris tumpang tindih: ", len(overlap))

# Step 1 hitung ks untuk seluruh fitur control
control_results = []

for feature in monitoring_features:
    control_ks = ks_2samp(
        control_reference[feature],
        control_current[feature]
    )

    control_results.append({
        "feature": feature,
        "ks_statistic": control_ks.statistic,
        "drift_flag": control_ks.statistic >= KS_THRESHOLD
    })

# Step 2 tampilkan hasil ks setiap fitur dalam bentuk tabel

control_summary = pd.DataFrame(control_results)

control_summary = control_summary.sort_values(
    "ks_statistic",
    ascending=False
)
print("\nHasil Pengujian kontrol:")
print(control_summary.to_string(index=False))


print("Jumlah fitur control yang melewati ambang: ",
      int(control_summary["drift_flag"].sum()))


print("\n-------------------------------------------\n")

# Kita mau menguji apakah jika data periode awal digeser, monitoring dapat emndeteksi perubahan?

shifted_current = control_current.copy()

V3_shift = 2 * control_reference["V3"].std()

shifted_current["V3"] = shifted_current["V3"] + V3_shift

# Periksa hasilnya

shifted_v3_ks = ks_2samp(
    control_reference["V3"],
    shifted_current["V3"]
)

print("Besar pergeseran V3: ", V3_shift)
print("KS V3 setelah pergeseran: ", shifted_v3_ks.statistic)
print("Drift flag V3 setelah pergeseran: ",
      shifted_v3_ks.statistic >= KS_THRESHOLD)


print("\n---------------------------------\n")

module_result = calculate_data_drift(reference_data, current_data)

module_summary = pd.DataFrame(module_result).sort_values(
    "ks_statistic",
    ascending=False
)

print("\n Ringkasan dari modul monitoring:")
print(module_summary.head(5).to_string(index=False))
print("Jumlah fitur: ", len(module_summary))
print("Jumlah fitur yang melewati ambang: ",
      int(module_summary["drift_flag"].sum()))
