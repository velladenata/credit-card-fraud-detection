# Monitoring Data Drift

Monitoring ini menyimulasikan transaksi baru dari dataset historis, bukan
mengambil transaksi live dari API. Data diurutkan berdasarkan `Time`.
Sebanyak 80% baris awal menjadi reference; sisanya dibagi menjadi batch
berisi maksimal 10.000 transaksi. Tiap batch dibandingkan dengan reference
yang sama pada 33 fitur input model, tanpa kolom `Class`.

## Cara menjalankan di Windows

Jalankan dari root repository. Pastikan dataset hasil preprocessing tersedia
di `data/processed/creditcard_processed.csv`. File `.csv.dvc` hanya penunjuk;
jika CSV belum ada, ambil dataset lewat DVC sesuai konfigurasi repo.

Buat `.venv` sekali jika belum punya, lalu pasang dependensi monitoring:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\monitoring\requirements.txt
```

Pada workspace baru, jalankan satu kali per batch:

```powershell
.\.venv\Scripts\python.exe -m monitoring.dashboard --batch 1
.\.venv\Scripts\python.exe -m monitoring.dashboard --batch 2
```

Lalu jalankan Evidently UI dan biarkan terminalnya terbuka:

```powershell
.\.venv\Scripts\evidently.exe ui --workspace .\monitoring\evidently_workspace_simple --port 8080
```

Buka http://127.0.0.1:8080. Tab **Reports** berisi hasil per batch.
Tab **Dashboard** menampilkan jumlah fitur drift, proporsinya, dan tren
antarreport. Sumbu waktu grafik adalah waktu report dibuat, bukan waktu
transaksi.

## Tindak lanjut drift

Drift share adalah proporsi fitur yang berubah distribusi, bukan persentase
fraud atau ukuran penurunan performa. Jika drift terdeteksi, periksa
distribusi fitur dan konsistensi preprocessing. Evaluasi performa saat
label aktual tersedia sebelum memutuskan apakah perlu retraining manual.
