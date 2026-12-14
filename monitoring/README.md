# Data Drift Monitoring – Credit Card Fraud Detection

## 1. Overview

Folder ini berisi implementasi Data Drift Monitoring untuk proyek Credit Card Fraud Detection menggunakan Evidently.

Sistem membandingkan distribusi data referensi (*reference data*) dengan data yang masuk (*incoming data*) untuk mendeteksi perubahan distribusi fitur.

## 2. Tools

- Python 3.11
- Pandas
- Evidently 0.7.23

## 3. Struktur File

| File | Fungsi |
|---|---|
| `data_drift.py` | Melakukan analisis data drift pada batch historis. |
| `run_batch.py` | Memproses incoming data dan melakukan deteksi drift untuk satu batch. |
| `create_simulated_batch.py` | Membuat data simulasi untuk pengujian deteksi drift. |
| `setup_evidently_workspace.py` | Membuat Evidently Workspace dan project. |
| `configure_evidently_dashboard.py` | Mengatur tampilan dashboard monitoring. |

## 4. Setup Environment

Pastikan dependencies sudah terpasang:

```bash
pip install -r requirements.txt
```

Pastikan dataset tersedia di:

```text
data/processed/creditcard_processed.csv
```

Apabila dataset belum tersedia secara lokal, ambil dataset menggunakan DVC sesuai konfigurasi repository.

## 5. Initial Monitoring Setup

Untuk membuat workspace dan menjalankan analisis historis pada environment baru:

```bash
python monitoring/setup_evidently_workspace.py
python monitoring/data_drift.py
python monitoring/configure_evidently_dashboard.py
```

**Catatan:** Proses analisis historis ini ditujukan untuk inisialisasi workspace. Jangan menjalankan ulang `data_drift.py` secara sembarangan pada workspace yang sudah berisi hasil monitoring karena script tersebut memproses kembali batch historis.

## 6. Menjalankan Monitoring untuk Incoming Data

Gunakan perintah berikut untuk memproses satu batch baru:

```bash
python monitoring/run_batch.py --file monitoring/incoming/batch_009.csv --name batch_009
```

Incoming data harus mengikuti struktur fitur yang digunakan oleh reference data.

Validasi input mencakup:
- Kesesuaian struktur kolom.
- Missing values.
- Tipe data numerik.
- Infinity values.
- Duplikasi data.
- Nilai Time yang tidak valid.

Setelah batch berhasil diproses, dashboard dapat diperbarui menggunakan:

```bash
python monitoring/configure_evidently_dashboard.py
```

## 7. Menjalankan Dashboard

Jalankan perintah:

```bash
evidently ui --workspace monitoring/evidently_workspace --port 8080
```

Kemudian buka:

```text
http://localhost:8080
```

Dashboard menampilkan ringkasan drift dan perubahan drift pada setiap batch.

## 8. Output Monitoring

Hasil monitoring disimpan pada:

```text
monitoring/
├── evidently_workspace/
├── reports/
├── incoming/
├── monitoring_history.csv
└── feature_drift_history.csv
```

Folder dan file tersebut merupakan output hasil eksekusi monitoring. Beberapa di antaranya diabaikan oleh Git melalui `.gitignore`.

## 9. Interpretasi Hasil

Implementasi saat ini menggunakan:
- Dataset drift threshold: 0.5.
- Per-feature normalized Wasserstein drift threshold: 0.1.

Hasil drift menunjukkan perubahan distribusi data, bukan bukti langsung bahwa performa model mengalami penurunan.

Evaluasi performa model tetap membutuhkan label aktual (*ground truth*).

## 10. Limitations

- Dataset yang digunakan bersifat historis.
- Batch tambahan dapat berupa data simulasi untuk demonstrasi.
- Sistem belum menerima transaksi secara real-time.
- Data drift tidak otomatis memicu retraining.
- Integrasi otomatis dengan DVC Pipeline masih memerlukan koordinasi dan implementasi lebih lanjut.