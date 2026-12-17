# Jenkins Data Drift Monitoring

Dokumentasi ini menjelaskan cara membangun dan menjalankan Jenkins khusus untuk **automated incoming Data Drift Monitoring** pada proyek Credit Card Fraud Detection.

> **Pemisahan konfigurasi:** folder `jenkins-monitoring/` digunakan untuk Jenkins Data Drift Monitoring. Folder `jenkins/` yang sudah ada di repository merupakan konfigurasi Jenkins lain dan tidak diubah oleh panduan ini.

## 1. Komponen

Jenkins monitoring menggunakan dua Docker image yang dibangun secara berurutan:

1. `jenkins/jenkins:2.594-jdk21-python` — Jenkins 2.594 berbasis Java 21 dengan Python 3, pip, dan venv.
2. `jenkins/jenkins:2.594-jdk21-python-mounts` — image sebelumnya ditambah direktori `/mnt/fraud-data` untuk Docker bind mounts.

Pipeline menggunakan:

- Jenkins Pipeline dan Git plugin.
- Python 3 dan pip.
- Pandas dan Evidently AI sesuai `monitoring/requirements.txt`.
- `monitoring/run_incoming_monitoring.py` untuk memvalidasi incoming batch, menjalankan data drift analysis, dan menyimpan report ke Evidently Workspace.

## 2. Prasyarat

Pada komputer yang akan menjalankan Jenkins:

- Docker Desktop sudah terpasang dan sedang berjalan.
- Git sudah terpasang.
- Repository dapat diakses.
- Dataset historis hasil preprocessing tersedia secara lokal.

Clone repository lalu checkout branch monitoring:

```powershell
git clone https://github.com/velladenata/credit-card-fraud-detection.git
cd credit-card-fraud-detection
git switch feat/monitoring-simple
```

Semua perintah berikut dijalankan dari root repository, kecuali disebutkan lain.

## 3. Siapkan data dan Evidently Workspace

### 3.1 Dataset historis

Pastikan file berikut tersedia:

```text
data/processed/creditcard_processed.csv
```

Dataset tidak disimpan di Git. Ambil melalui konfigurasi DVC proyek atau mekanisme berbagi dataset yang disepakati tim. Apabila menggunakan DVC, pastikan DVC dan akses ke remote dataset sudah dikonfigurasi sebelum mengambil data.

### 3.2 Folder incoming

Buat folder jika belum tersedia:

```powershell
New-Item -ItemType Directory -Force .\monitoring\incoming
```

File incoming harus menggunakan pola nama:

```text
batch_XXX_simulated.csv
```

Setiap CSV harus memiliki **tepat 33 kolom fitur input model** sesuai `MODEL_FEATURES`, berupa nilai numerik, tanpa missing values, dan tanpa kolom target `Class`.

Saat ini file incoming disediakan secara manual. Otomatisasi pengumpulan transaksi live belum termasuk dalam pipeline ini.

### 3.3 Inisialisasi Evidently Workspace

Pasang dependency monitoring pada Python lokal:

```powershell
python -m pip install -r .\monitoring\requirements.txt
```

Buat workspace dan project ID jika belum ada:

```powershell
python -c "from monitoring.dashboard import get_or_create_project; workspace, project = get_or_create_project(); print('Evidently project ID:', project.id)"
```

Perintah tersebut membuat resource lokal berikut jika belum tersedia:

```text
monitoring/evidently_workspace_simple/
monitoring/evidently_project_id_simple.txt
```

Jangan menghapus workspace atau mengganti project ID jika ingin melanjutkan riwayat report yang sudah ada. Untuk komputer baru, workspace dan project ID harus diinisialisasi terlebih dahulu.

## 4. Build Docker Images

Jalankan dari root repository. Build image harus dilakukan sesuai urutan.

### 4.1 Build base image dengan Python

```powershell
docker build -t jenkins/jenkins:2.594-jdk21-python -f jenkins-monitoring/Dockerfile.base jenkins-monitoring/
```

Dockerfile ini menggunakan `jenkins/jenkins:2.594-jdk21`, lalu memasang `python3`, `python3-pip`, dan `python3-venv`.

### 4.2 Build image untuk monitoring

```powershell
docker build -t jenkins/jenkins:2.594-jdk21-python-mounts -f jenkins-monitoring/Dockerfile.mounts jenkins-monitoring/
```

Dockerfile kedua menggunakan base image yang dibangun pada langkah sebelumnya dan membuat direktori `/mnt/fraud-data`.

## 5. Jalankan Jenkins Container

Pastikan empat resource host berikut sudah tersedia sebelum menjalankan container:

- `data/processed/creditcard_processed.csv`
- `monitoring/incoming/`
- `monitoring/evidently_workspace_simple/`
- `monitoring/evidently_project_id_simple.txt`

Ambil path absolutnya di PowerShell:

```powershell
$processedDir = (Resolve-Path .\data\processed).Path
$incomingDir = (Resolve-Path .\monitoring\incoming).Path
$workspaceDir = (Resolve-Path .\monitoring\evidently_workspace_simple).Path
$projectIdFile = (Resolve-Path .\monitoring\evidently_project_id_simple.txt).Path
```

Jalankan container dengan nama, port, dan Jenkins Home volume khusus agar tidak berbenturan dengan instance Jenkins lain:

```powershell
docker run -d `
    --name jenkins-data-drift `
    --restart unless-stopped `
    -p 8082:8080 `
    -v jenkins_data_drift_home:/var/jenkins_home `
    -v "${processedDir}:/mnt/fraud-data/processed:ro" `
    -v "${incomingDir}:/mnt/fraud-data/incoming:ro" `
    -v "${workspaceDir}:/mnt/fraud-data/evidently_workspace_simple" `
    -v "${projectIdFile}:/mnt/fraud-data/evidently_project_id_simple.txt:ro" `
    jenkins/jenkins:2.594-jdk21-python-mounts
```

Mount mode:

| Host resource | Container path | Akses dari container |
|---|---|---|
| `data/processed` | `/mnt/fraud-data/processed` | Read-only |
| `monitoring/incoming` | `/mnt/fraud-data/incoming` | Read-only |
| `monitoring/evidently_workspace_simple` | `/mnt/fraud-data/evidently_workspace_simple` | Read/write |
| `monitoring/evidently_project_id_simple.txt` | `/mnt/fraud-data/evidently_project_id_simple.txt` | Read-only |

Port UI pada contoh ini adalah `http://localhost:8082`. Jika port 8082 sudah digunakan, ubah port host pada bagian kiri `-p`, misalnya `-p 8083:8080`.

Jenkins Home volume `jenkins_data_drift_home` harus khusus untuk instance ini. Jangan gunakan volume Jenkins milik instance lain.

### 5.1 Initial setup

Ambil initial administrator password:

```powershell
docker exec jenkins-data-drift cat /var/jenkins_home/secrets/initialAdminPassword
```

Buka `http://localhost:8082`, selesaikan wizard awal Jenkins, lalu pastikan plugin **Git** dan **Pipeline** terpasang.

## 6. Buat Jenkins Job

Buat job baru bertipe **Pipeline** dengan nama:

```text
Data-Drift-Monitoring
```

Pada bagian **Pipeline**, pilih **Pipeline script from SCM**, kemudian isi:

| Pengaturan | Nilai |
|---|---|
| SCM | Git |
| Repository URL | `https://github.com/velladenata/credit-card-fraud-detection.git` |
| Credentials | Kosongkan untuk repository publik; gunakan credential Jenkins jika akses repository memerlukannya |
| Branch Specifier | `*/feat/monitoring-simple` |
| Script Path | `jenkins-monitoring/Jenkinsfile` |

Simpan job, lalu jalankan **Build Now** untuk pengujian awal.

Jenkinsfile mendefinisikan jadwal cron dengan timezone `Asia/Jakarta` dan ekspresi `H/15 * * * *` (interval sekitar setiap 15 menit, dengan menit eksekusi yang di-hash oleh Jenkins).

## 7. Apa yang Dilakukan Pipeline?

Jenkinsfile menjalankan tahapan berikut:

1. **Checkout Repository** — mengambil source code dari branch `feat/monitoring-simple`.
2. **Prepare Monitoring Data** — membuat symlink dari resource yang di-mount ke lokasi yang diharapkan oleh script monitoring, lalu memverifikasi keberadaannya.
3. **Setup Python Environment** — membuat `.venv-monitoring` jika belum ada dan memasang dependency dari `monitoring/requirements.txt`.
4. **Run Incoming Data Drift Monitoring** — menjalankan:

   ```bash
   python -m monitoring.run_incoming_monitoring
   ```

Script monitoring memvalidasi incoming CSV, membandingkan distribusi fitur current dengan reference data historis, menyimpan report baru ke Evidently Workspace, dan memperbarui dashboard jika ada report baru. Batch yang sudah memiliki report akan dilewati agar tidak diproses ulang.

## 8. Pemeriksaan dan Perintah Operasional

Lihat status container:

```powershell
docker ps -a --filter "name=jenkins-data-drift"
```

Lihat log Jenkins:

```powershell
docker logs --tail 100 jenkins-data-drift
```

Periksa versi Python dan Git di container:

```powershell
docker exec jenkins-data-drift python3 --version
docker exec jenkins-data-drift git --version
```

Hentikan container:

```powershell
docker stop jenkins-data-drift
```

Jalankan kembali container:

```powershell
docker start jenkins-data-drift
```

Buka UI Jenkins:

```text
http://localhost:8082
```

## 9. Batasan Implementasi Saat Ini

- Monitoring memproses file CSV yang sudah tersedia di `monitoring/incoming/`; pengumpulan transaksi langsung dari FastAPI belum diotomatisasi.
- Pipeline mengotomatisasi validasi input, deteksi data drift, penyimpanan report, dan pembaruan dashboard.
- Pipeline belum mengirim notifikasi drift, mengevaluasi performa model dengan label aktual, atau melakukan retraining otomatis.
- Data drift tidak otomatis berarti performa model menurun. Evaluasi model membutuhkan label aktual.

## 10. Keamanan dan File yang Tidak Boleh Di-commit

Jangan commit:

- Jenkins Home (`/var/jenkins_home`) atau isi Docker volume Jenkins.
- Jenkins administrator password, credentials, token, atau secret.
- Dataset historis dan file incoming CSV.
- Evidently Workspace dan project ID lokal.

Gunakan `.gitignore` yang sudah tersedia pada repository untuk mengecualikan data dan artefak runtime tersebut. Jangan menghapus atau mengganti data monitoring yang sudah ada saat melakukan setup pada komputer yang menyimpan report sebelumnya.
