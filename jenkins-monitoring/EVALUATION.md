# Evaluasi setelah replay demo_001 selesai

Gunakan satu job Pipeline terpisah pada Jenkins lokal yang sudah menjalankan replay.
Jadwal dipasang dari UI setelah uji manual. Job ini tidak memanggil FastAPI,
tidak mengatur ulang replay, dan tidak mempromosikan kandidat. Hanya gunakan
kode dan artefak model tepercaya yang sudah ditinjau tim.

## 1. Periksa dari PowerShell

Jalankan dari root project. Gunakan sesi asli yang sudah selesai.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:REPLAY_ID = "demo_001"
$env:RUNTIME_ROOT = (Resolve-Path ".\runtime").Path
$env:REPLAY_CSV = (Resolve-Path ".\data\processed\creditcard_processed.csv").Path
& $py -m pytest -q
& $py -m scripts.evaluate_replay
git status --short
```

PREVIEW membaca checkpoint, hash, versi model, metadata snapshot Evidently
0.7.23, urutan offset serta kecocokan label. Label simulasi berasal dari
Class pada 20% terakhir data sesudah stable sorting berdasarkan Time.
READY berarti semua log dan laporan tersedia. WAIT berarti job menunggu
sesi lengkap. Bila pemeriksaan gagal, periksa lokasi file dan penyebabnya
sebelum menjalankan ulang. Jangan menghapus checkpoint atau log.

Jika semua tes dan PREVIEW berhasil, tinjau empat file baru. Jalankan
perintah berikut hanya jika siap menerbitkan branch fitur ke GitHub.

```powershell
git branch --show-current
git add -- jenkins-monitoring/Jenkinsfile.evaluation jenkins-monitoring/EVALUATION.md scripts/evaluate_replay.py tests/test_evaluate_replay.py
git diff --cached --check
git diff --cached --stat
git commit -m "feat(jenkins): evaluate completed replay and train one candidate with a single worker"
git push -u origin feat/jenkins-evaluation
```

## 2. Hubungkan ke Jenkins

Pastikan Docker Desktop aktif dan service yang sama berjalan.

```powershell
$compose = ".\jenkins-monitoring\compose.replay.yaml"
docker compose -p fraud-replay -f $compose ps
```

Jika container Jenkins sudah dibuat tetapi berhenti, periksa jadwal lama
yang bisa aktif kembali saat service dimulai. Bila siap, jalankan
`docker compose -p fraud-replay -f $compose start jenkins`.
Matikan Build periodically pada job replay yang sudah DONE.
Cukup satu proses penulis untuk satu sesi. Jangan menjalankan training
manual bersamaan dengan job ini.

1. Buka http://127.0.0.1:8082 dan pilih New Item, nama
   `fraud-detection-evaluation`, tipe Pipeline.
2. Pilih Pipeline script from SCM, Git. Gunakan repository
   https://github.com/velladenata/credit-card-fraud-detection.git
   dan branch `*/feat/jenkins-evaluation`.
3. Masukkan Script Path `jenkins-monitoring/Jenkinsfile.evaluation`.
   Gunakan kredensial Jenkins jika diperlukan. Biarkan semua trigger mati.
4. Save, lalu Build Now sekali. Build manual awal memakai PREVIEW.
   Periksa branch, MODE dan READY di Console Output. Jika lingkungan
   /opt/replay belum sesuai, Jenkins memakai uv untuk menginstal dependensi
   dalam .venv-evaluation terpisah di workspace job dan perlu internet.
5. Setelah READY, pilih Build with Parameters, MODE RUN. Job akan menulis
   hasil pertama pada runtime/demo_001. Periksa log sampai PASS dan SUCCESS.
   Coba RUN lagi. Jika input, konfigurasi dan artefak tetap sama, runner
   memakai hasil tersimpan. Perubahan kode saja tidak membatalkan cache.
6. Opsional untuk demo terjadwal, di Configure aktifkan Build periodically
   dengan `H/15 * * * *`. Timer memakai RUN. Pastikan build bertuliskan
   Started by timer. Matikan lagi setelah demo. Jadwal berdiri sendiri dan
   memeriksa kelengkapan replay saat job mulai. Job tidak bergantung pada
   besarnya drift. Setelah PR masuk integration/mlops, ganti branch job ke
   `*/integration/mlops` dan verifikasi PREVIEW sebelum menghapus branch fitur.

## 3. Baca hasil

Semua path berikut relatif terhadap runtime/demo_001.

- labels/actual_from_replay.csv berisi label simulasi. Job berhenti bila
  menemukan CSV label lain agar label tim tidak tertimpa.
- evaluation/results/batch_*.json berisi evaluasi per batch.
- retraining/artifacts/ menyimpan kandidat dan metadata terpisah dari model aktif.
- retraining/results/retraining_summary.json berisi perbandingan dan keputusan.
- session_manifest.json menyimpan identitas input dan cache sesi di root sesi.

Salinan uji lama di fraud-pr7-local tidak dibaca. RUN pertama pada sesi asli
dapat melatih satu kandidat baru. Tinjau hasil lama jika sesi sudah memiliki
artefak retraining sebelum menjalankan RUN. Konfigurasi demo memakai satu
worker dan membagi replay pada offset 28373 untuk 56746 transaksi.
HOLD adalah hasil kebijakan yang valid, misalnya 22 kasus fraud aktual saat
minimum 30. Tidak ada tahap deployment otomatis di job ini.
