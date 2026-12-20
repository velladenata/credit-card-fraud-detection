# Jenkins untuk replay lokal

Gunakan dari root repository pada PowerShell. Konfigurasi ini khusus demo lokal
dengan kode tim yang sudah ditinjau. Hanya satu job atau proses yang boleh
menulis ke demo_001. Hentikan replay manual dan job lain yang menulis ke sesi
ini. UI Evidently boleh tetap terbuka. Folder jenkins/ dan Jenkinsfile lama
tetap terpisah. Jangan jalankan job lama untuk menguji replay.

## 1. Bangun image tanpa memulai job

Pastikan scripts/run_replay.py dan tests/test_run_replay.py sudah masuk commit.
Image memakai Jenkins LTS JDK 21 dan Python 3.11 yang dipasang dengan uv.
Koneksi internet diperlukan saat build. Jika monitoring/requirements.txt
berubah, lakukan build ulang.

```powershell
$compose = ".\jenkins-monitoring\compose.replay.yaml"
docker compose -p fraud-replay -f $compose config --quiet
docker compose -p fraud-replay -f $compose build jenkins
```

## 2. Hubungkan API, dataset dan sesi yang sudah ada

Jenkins mengakses API Docker Desktop melalui host.docker.internal pada port
8000. API Uvicorn manual di 8001 tidak digunakan. Verifikasi versi pada
container API dari project ini sebelum mengaktifkan replay.

```powershell
docker inspect fraud-detection-api --format '{{ index .Config.Labels "com.docker.compose.project.working_dir" }}'
docker exec fraud-detection-api python -c "from app.main import MODEL_VERSION; print(MODEL_VERSION)"
```

Jika folder project berbeda atau MODEL_VERSION tidak tersedia, periksa
container bersama tim dahulu. Hindari menghentikan container tim lain.
Untuk meneruskan demo yang sama, cocokkan versi dengan Batch 002.
Setiap respons batch tetap diperiksa oleh simulator.

Compose memasang CSV dalam mode baca saja dan hanya memasang runtime/demo_001
dalam mode baca-tulis. Nama project Compose khusus mencegah konflik dengan
Compose API. Port 8082 harus tersedia di Windows.

```powershell
docker compose -p fraud-replay -f $compose up -d jenkins
docker compose -p fraud-replay -f $compose ps
docker compose -p fraud-replay -f $compose exec jenkins /opt/replay/bin/python -c "import os,httpx; r=httpx.get(os.environ['FRAUD_API_URL']+'/health',timeout=10,trust_env=False); r.raise_for_status(); print(r.json())"
docker compose -p fraud-replay -f $compose exec jenkins /opt/replay/bin/python -c "import json,os,pathlib; root=pathlib.Path(os.environ['RUNTIME_ROOT'])/os.environ['REPLAY_ID']; print(json.loads((root/'checkpoints/state.json').read_text())['next_offset']); print('CSV',pathlib.Path(os.environ['REPLAY_CSV']).is_file())"
```

Cek status ok, offset 10000 dan CSV True sebelum melanjutkan dari Batch 002.
Jika sesi tidak cocok, cek lokasi mount. Jangan hapus checkpoint.
Jenkins Home tersimpan pada volume terpisah. Untuk menghentikan Jenkins
tanpa menghapus volume, gunakan docker compose -p fraud-replay -f $compose stop jenkins.

## 3. Siapkan job preview

Buka http://127.0.0.1:8082 setelah Jenkins siap. Lihat sandi awal hanya
di komputer sendiri dan jangan bagikan output atau tangkapan layarnya.

```powershell
docker compose -p fraud-replay -f $compose exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword
```

1. Selesaikan setup lokal. Pasang plugin yang disarankan, termasuk Pipeline dan Git.
2. Untuk checkout SCM, pastikan branch feat/monitoring-replay di GitHub sudah
   memuat commit Tahap 9 dan konfigurasi replay ini. Pembuatan image dan
   pemeriksaan mount lokal tidak membutuhkan push.
3. Buat job Pipeline terpisah. Pilih Pipeline script from SCM, Git,
   https://github.com/velladenata/credit-card-fraud-detection.git,
   branch */feat/monitoring-replay dan Script Path jenkins-monitoring/Jenkinsfile.replay.
   Gunakan Jenkins Credentials bila akses repository memerlukannya.
4. Biarkan semua trigger mati. Jalankan Build Now sekali. Mode awal PREVIEW
   harus menunjukkan READY 003 dan 0 request. Pastikan Console Output memakai
   commit yang benar. Bila Build with Parameters muncul, pilih PREVIEW.

## 4. Uji satu batch dan aktifkan jadwal bila sudah siap

- BATCH_003 memproses Batch 003 sekali. Harapkan next_offset 15000, total tiga
  laporan dan READY 004. Refresh Evidently pada port 8081. Mengulangi mode ini
  setelah berhasil akan menampilkan SKIP 003 tanpa memproses Batch 004.
- NEXT memilih satu batch berikutnya atau menyelesaikan laporan yang tertunda.
  Setiap build NEXT yang baru dapat memajukan sesi.
- Untuk demo berkala, aktifkan Build periodically pada job ini saja setelah
  pengujian manual berhasil. Isi H/15 * * * * untuk interval sekitar 15 menit.
  Build yang dipicu timer memakai NEXT, walaupun pilihan manual standar PREVIEW.
  Jangan menjadwalkan retry otomatis terhadap satu build NEXT.
- Setelah demo atau status DONE, nonaktifkan Build periodically. DONE menghentikan
  pengambilan transaksi, sedangkan timer Jenkins tetap aktif sampai dimatikan.
  Untuk menjalankan demo dari awal, siapkan sesi terpisah dan sesuaikan mount,
  REPLAY_ID serta pemeriksaan sesi dahulu. Jangan hapus riwayat demo_001.
