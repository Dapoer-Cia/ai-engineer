---
title: Dapoer Cia AI
emoji: 🍪
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 8000
pinned: false
---

# Dapoer Cia — AI Service & Telegram Bot

Service AI untuk proyek **Dapoer Cia** yang mencakup dua modul utama:
1. **Prediksi Bahan Baku (v1):** Estimasi kebutuhan 10 bahan baku, biaya, dan HPP per batch produksi menggunakan **Multi-Output MLP** (`POST /api/v1/predict`).
2. **Ekstraksi Belanja Teks & Suara (v2):** Pipeline pencatatan pengeluaran belanja dari pesan teks atau voice note Telegram menggunakan **faster-whisper** (STT lokal) + **Groq LLM** (NLU) + **Guardrail Deterministik Python** (`POST /api/v1/extract-text`, `POST /api/v1/extract-voice`).

---

## Struktur Repository

```text
.
├── app/
│   ├── artifacts/          # Artefak model MLP (.joblib) & metadata
│   ├── core/
│   │   ├── config.py       # Loader environment variables (.env)
│   │   └── master_data.py  # 10 bahan standar, alias merek, konversi satuan, harga acuan
│   ├── schemas/
│   │   └── extraction.py   # Pydantic v2 request/response schemas
│   ├── services/
│   │   ├── extractor.py    # Groq LLM parsing + konversi satuan + guardrail harga ±15%
│   │   └── transcriber.py  # FFmpeg audio conversion + faster-whisper STT
│   ├── main.py             # FastAPI entrypoint
│   └── requirements.txt
├── bot/
│   ├── storage.py          # Prototype local JSON storage (data/saved_transactions.json)
│   └── telegram_bot.py     # Telegram Bot (/start, /help, /prediksi, voice, text, Simpan/Batal)
├── model-research/
│   ├── data/               # Salinan lokal dataset dari repo data-scientist (di-ignore git)
│   ├── 01_train_mlp_dapoer_cia.ipynb  # Riset & tuning model (Colab)
│   └── train_mlp.py        # Latih ulang model dari dataset lokal + pembersihan data
├── tests/                  # Automated unit & regression tests (pytest)
├── .env.example            # Template environment variables
├── Dockerfile              # Image FastAPI + FFmpeg + Whisper
├── Dockerfile.bot          # Image Telegram Bot
├── docker-compose.yml      # Menjalankan AI service + Telegram Bot sekaligus
└── pytest.ini
```

---

## Setup & Cara Menjalankan

### 1. Siapkan Environment Variables

```bash
git clone https://github.com/Dapoer-Cia/ai-engineer.git
cd ai-engineer
cp .env.example .env
```

Isi `.env`:
```env
GROQ_API_KEY=gsk_...
GROQ_MODEL=qwen/qwen3.8-27b
TELEGRAM_BOT_TOKEN=123456:ABC...
AI_API_BASE_URL=http://localhost:8000
# Opsional (wajib di production): secret untuk endpoint /api/v1/backend/*
AI_SERVICE_API_KEY=isi-string-acak-panjang
```

> **Catatan:** Jangan pernah commit file `.env`. Saat dijalankan via `docker compose`, `AI_API_BASE_URL` untuk container bot otomatis diarahkan ke `http://dapoer-cia-ai:8000`.

### 2. Jalankan via Docker (Direkomendasikan untuk Tim Fullstack)

Pastikan Docker Desktop sudah berjalan, lalu jalankan:

```bash
docker compose up --build
```

Perintah ini akan menjalankan dua service sekaligus:
- **`dapoer-cia-ai-service`** — FastAPI server aktif di `http://localhost:8000`
- **`dapoer-cia-bot`** — Telegram Bot dalam mode polling

Catatan penggunaan Docker:
- **Download model Whisper pertama kali:** Saat voice note pertama kali dikirim, server akan mengunduh model `faster-whisper` (`small`, ~244MB) satu kali dan menyimpannya di volume `whisper_cache`. Proses berikutnya akan langsung cepat.
- **Data tersimpan lokal (MVP):** Hasil konfirmasi tombol **✅ Simpan** di Telegram disimpan sementara ke `./data/saved_transactions.json` (mounted ke host via volume).
- **Stop service:** `Ctrl+C` atau `docker compose down`.

### 3. Jalankan Lokal Tanpa Docker (Development)

Membutuhkan **Python 3.11+** dan **FFmpeg** (khusus fitur voice note):

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r app/requirements.txt

# Terminal 1: FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Telegram Bot
python bot/telegram_bot.py
```

---

## Panduan API (untuk Integrasi Tim Fullstack)

Dokumentasi interaktif (Swagger UI) tersedia otomatis saat server berjalan di:
- **Swagger UI:** `http://localhost:8000/docs`
- **OpenAPI JSON:** `http://localhost:8000/openapi.json`

CORS sudah diaktifkan (`allow_origins=["*"]`) sehingga bisa dipanggil baik dari backend maupun frontend.

### 1. Health Check
- **`GET /health`** — mengecek status server dan metadata model MLP.

### 2. Prediksi Kebutuhan Bahan Baku (v1)
- **`POST /api/v1/predict`**

Contoh request:
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"jumlah_pouch": 50}'
```

Catatan integrasi:
- `jumlah_pouch` menerima integer `1–500`.
- Data latih berada di rentang `5–50` pouch. Input di atas `50` tetap diproses (ekstrapolasi), dengan field `is_extrapolation: true` dan pesan di `warning`.

### 3. Ekstraksi Belanja dari Teks (v2)
- **`POST /api/v1/extract-text`**

Contoh request:
```bash
curl -X POST http://localhost:8000/api/v1/extract-text \
  -H "Content-Type: application/json" \
  -d '{"text": "beli terigu segitiga biru 2 kilo 26 ribu sama telur sekilo 30 ribu"}'
```

Contoh response (`200 OK`):
```json
{
  "status": "success",
  "message": null,
  "is_complete": true,
  "input_text": "beli terigu segitiga biru 2 kilo 26 ribu sama telur sekilo 30 ribu",
  "has_anomaly": false,
  "total_pengeluaran_rp": 56000,
  "items": [
    {
      "nama_bahan": "Tepung terigu",
      "raw_item_name": "terigu segitiga biru",
      "is_known_ingredient": true,
      "jumlah_asal": 2.0,
      "satuan_asal": "kilo",
      "jumlah_baku": 2000.0,
      "satuan_baku": "gram",
      "total_harga_rp": 26000,
      "harga_per_satuan_baku_rp": 13.0,
      "harga_acuan_rp": 13.0,
      "deviasi_harga_persen": 0.0,
      "is_price_anomaly": false,
      "anomaly_reason": null,
      "missing_fields": [],
      "is_complete": true
    }
  ],
  "latency_ms": 483,
  "raw_transcript": null,
  "audio_duration_sec": null,
  "stt_latency_ms": null,
  "llm_latency_ms": null
}
```

Penanganan input tidak lengkap / bukan belanja (uji U4):
- Sistem **tidak menebak** data yang tidak disebut. Tiap item punya `missing_fields` (`"nama_bahan"`, `"jumlah"`, `"harga"`) dan `is_complete`.
- Di level response: `is_complete: false` + `message` jika ada yang belum diisi. **Jangan simpan** selama `is_complete` masih `false`; minta user melengkapi dulu.
- Kalimat di luar belanja (mis. `"besok libur ya"`) → `200` dengan `status: "no_items"`, `items: []`, dan `message` penjelasan.

### 4. Ekstraksi Belanja dari Voice Note (v2)
- **`POST /api/v1/extract-voice`** (`multipart/form-data`)

Contoh request:
```bash
curl -X POST http://localhost:8000/api/v1/extract-voice \
  -F "file=@voice_note.ogg"
```

Format audio yang diterima: `.ogg`, `.oga`, `.wav`, `.mp3`, `.m4a` (durasi **1.5 – 60 detik**).
Kode status error yang perlu ditangani client:
- `400`: file kosong atau durasi audio di luar batas (`< 1.5s` atau `> 60s`).
- `415`: format file audio tidak didukung.
- `503`: konfigurasi API key / FFmpeg / Whisper belum siap.

### 5. Integrasi Backend Express (`fullstack-developer`)

Backend sudah punya colokan provider AI di
`backend/src/modules/pembelian/services/purchaseExtraction.interface.js`. Provider siap pakai ada di
[`integrations/fullstack-backend/aiProvider.js`](integrations/fullstack-backend/aiProvider.js):

1. Salin ke `backend/src/modules/pembelian/services/aiProvider.js`.
2. Tambahkan di `backend/src/server.js`: `import "./modules/pembelian/services/aiProvider.js";`
3. Tambahkan ke `backend/.env`: `AI_SERVICE_URL=http://localhost:8000` dan `AI_SERVICE_API_KEY=` (sama dengan di sini).

Endpoint yang dipakai provider (header `X-API-Key` jika `AI_SERVICE_API_KEY` diisi):

- **`POST /api/v1/backend/extract-purchase`** — body `{"text": "..."}`, respons sesuai kontrak zod backend:
  ```json
  {"items": [{"nama_bahan": "Tepung terigu", "jumlah": 2000, "satuan": "gram", "harga_satuan": 13}]}
  ```
  - Bahan yang dikenal dikirim dalam **satuan baku** (gram/butir/liter/sdt/pouch) — satuan ini pasti cocok dengan `satuan_dasar` bahan di backend. Jadi admin cukup mendaftarkan bahan dengan nama & satuan dasar yang sama seperti tabel `Model & Guardrails`.
  - Bahan tak dikenal dikirim dengan nama & satuan asli user (backend akan memberi saran kandidat).
  - Harga tidak disebut → `harga_satuan: 0` + `missing_fields: ["harga"]` (admin melengkapi di draft).
  - Nama bahan/jumlah tidak disebut, atau teks bukan belanja → `422` `{"detail": {"status", "message", "items"}}`; provider meneruskannya ke user sebagai `422` beserta pesannya.
- **`POST /api/v1/backend/transcribe`** — `multipart/form-data` `file`, respons `{"transcript", "audio_duration_sec", "stt_latency_ms"}`. Dipakai provider speech-to-text; `referensi_audio` di backend harus URL http(s) ke file audio.

---

## Model & Guardrails

### Model v1 (Estimasi Produksi)

**Masalah yang diselesaikan:** Bu Eka perlu tahu berapa banyak tiap bahan (dan biayanya) yang harus disiapkan sebelum produksi pre-order. Model menerima jumlah pouch, lalu memperkirakan kebutuhan 10 bahan sekaligus. Minyak goreng tidak naik lurus terhadap jumlah pouch (minyak bisa dipakai ulang dalam satu sesi), sehingga dipakai model non-linear.

**Dataset:** `dataset_training_mlp.xlsx`, sheet `Data_Training_MLP` (188 batch produksi Jan 2024 – Sep 2026, 5–50 pouch per batch). Ini output resmi notebook `Data_Wrangling_&_EDA.ipynb` tim Data Science untuk tim AI. Sumber: catatan produksi Dapoer Cia, dipakai atas izin Bu Eka khusus untuk capstone. Jangan dibagikan di luar tim.

File dataset ada di repo [Dapoer-Cia/data-scientist](https://github.com/Dapoer-Cia/data-scientist) (folder `data_wrangling_&_eda/`) dan **tidak** di-commit ke repo ini. Untuk melatih ulang, salin file tersebut ke `model-research/data/` (folder ini di-ignore git), lalu jalankan `python model-research/train_mlp.py`, atau arahkan dengan `--data <path>`. Gunakan scikit-learn 1.6.1 (sama dengan `app/requirements.txt`) supaya artefak bisa dimuat di server.

**Preprocessing** (otomatis di `train_mlp.py`):
1. Cek rumus Excel sudah terhitung dan tidak ada sel kosong.
2. Buang batch yang salah catat: salah satu bahan menyimpang >35% dari median batch dengan jumlah pouch sama (variasi wajar ±10%). Di dataset ini 13 batch terbuang, mis. wijen 10× resep, baking powder 0,1× resep, atau minyak 6 L untuk 40 pouch. Daftarnya tersimpan di `app/artifacts/model_metadata.json`.
3. Split 80/20 terstratifikasi per jumlah pouch, lalu `StandardScaler` untuk input dan target.

**Perbandingan model** (175 batch bersih, data uji 35 batch):

| Model | MAPE semua bahan | R² | MAPE minyak | MAE minyak |
|---|---:|---:|---:|---:|
| Linear Regression (baseline) | 2,06% | 0,9932 | 4,20% | 0,095 L |
| **MLP Regressor (dipakai)** | 2,12% | 0,9933 | **2,98%** | **0,074 L** |
| Random Forest | 2,04% | 0,9933 | 2,99% | 0,075 L |

Ketiga model setara untuk rata-rata semua bahan (selisih <0,1 poin). Pembedanya ada di minyak goreng (bahan paling mahal yang polanya non-linear) dan di luar rentang data:
- Linear Regression tidak bisa menangkap pola minyak (MAPE 4,20% vs 2,98%).
- Random Forest sama akuratnya dengan MLP untuk minyak, tetapi tidak bisa memprediksi di luar rentang data latih: untuk input di atas 50 pouch hasilnya mentok di nilai 50 pouch, padahal API menerima hingga 500 pouch.
- MLP menangkap pola minyak sekaligus tetap naik secara wajar di atas 50 pouch (dengan peringatan ekstrapolasi).

5-fold CV MLP: MAPE semua bahan 2,10%, MAPE minyak 2,80%. Error data latih (≈2,0%) hampir sama dengan data uji, jadi model tidak overfitting. Target rencana uji U11 (selisih ≤15%) terpenuhi. Angka lengkap tersimpan di `test_metrics` pada `app/artifacts/model_metadata.json`.

> **Beda angka dengan notebook tim DS (`model_prediksi/Model_Prediksi.ipynb`):** notebook DS tidak membuang 13 batch salah catat di langkah 2, sehingga MAPE semua model lebih tinggi (MLP 7,65%, Random Forest 4,48%). Dengan data yang sudah dibersihkan, ketiga model setara seperti tabel di atas.

- **Konfigurasi:** Multi-Output `MLPRegressor` (`hidden_layer_sizes=(64, 32)`, `relu`, `alpha=0.01`, `solver="lbfgs"`), hasil tuning di notebook.
- **Latih ulang** setelah dataset diperbarui: `python model-research/train_mlp.py` (tambah `--dry-run` untuk evaluasi saja). Jika rumus Excel belum terhitung, buka file di Excel lalu Save dulu.
- Detail riset & tuning: [model-research/01_train_mlp_dapoer_cia.ipynb](model-research/01_train_mlp_dapoer_cia.ipynb).

### Pipeline v2 (Ekstraksi Belanja)
- **Speech-to-Text:** `faster-whisper` model `small` (`device="cpu"`, `compute_type="int8"`, `beam_size=1`) dengan `initial_prompt` kosakata dapur Indonesia.
- **NLU Extraction:** Groq Chat Completions (`temperature=0`, JSON mode) untuk menangani multi-item, merek lokal, angka terbilang, dan *self-correction* (mengambil nilai koreksi terakhir).
- **Guardrails Deterministik (Python):**
  - Konversi satuan otomatis ke satuan baku (`gram`, `butir`, `liter`, `sdt`, `pouch`, termasuk `1 pak pouch = 10 pouch`).
  - Deteksi anomali harga: menghitung deviasi `(harga_aktual - harga_acuan) / harga_acuan`; jika `|deviasi| > 15%`, `is_price_anomaly` dan `has_anomaly` diset `true`.
  - Bot Telegram mewajibkan konfirmasi tombol **[✅ Simpan]** / **[❌ Batal]** sebelum data dicatat.

### Perintah Bot Telegram
- `/start`, `/help`: sambutan dan panduan.
- `/prediksi <jumlah pouch>` (mis. `/prediksi 30`): estimasi 10 bahan, total biaya produksi, dan HPP per pouch lewat `POST /api/v1/predict`. Input 1–500; di atas 50 pouch muncul peringatan ekstrapolasi.
- Pesan teks atau voice note biasa: dicatat sebagai belanja, lalu dikonfirmasi dengan tombol Simpan/Batal.

---

## Automated Testing

Jalankan seluruh unit & regression tests (tanpa membutuhkan internet atau API key):

```bash
python3.11 -m pytest tests/ -v -m "not integration"
```

Output yang diharapkan: **92 passed**.
Untuk menjalankan integration test langsung ke Groq API (butuh internet & `GROQ_API_KEY` valid):

```bash
python3.11 -m pytest tests/ -m integration -v
```

---

## Arsitektur & Rencana Integrasi Lintas Tim (AI, Fullstack, Data)

Untuk tahap integrasi ke sistem produksi (Dashboard & Database **Neon PostgreSQL**), pembagian tanggung jawab dirancang agar tiap tim fokus di domainnya tanpa saling memblokir:

```text
[Bu Eka / Telegram] ──▶ [Telegram Bot] ──▶ [AI Service (FastAPI)]
                              │                     │
                        Klik ✅ Simpan               │ JSON terstruktur
                              ▼                     ▼
                      [Backend Fullstack + Neon PostgreSQL] ◀── Upload / Sync CSV/Excel
                              │                                   (oleh Tim Data)
                              ▼
                      [Dashboard Dapoer Cia]
```

1. **Tim AI (Repository ini):**
   - Menjalankan AI engine secara *stateless* (prediksi MLP, STT Whisper, NLU Groq, guardrail ±15%).
   - Menyediakan endpoint kontrak backend (`/api/v1/backend/*`) dan provider JS siap colok (lihat bagian *Integrasi Backend Express*).
   - Pada prototype MVP, tombol **✅ Simpan** di `bot/storage.py` masih menulis ke file lokal `data/saved_transactions.json`. Agar bot bisa langsung membuat draft di `POST /api/pembelian/draft`, backend perlu menyediakan cara autentikasi untuk bot (endpoint saat ini memakai login admin/JWT cookie).

2. **Tim Data (Pemilik Master Data):**
   - Mengelola daftar bahan standar, satuan baku, dan harga acuan melalui template **Excel/CSV** (atau Google Sheet pada fase lanjutan).
   - Melakukan upload melalui menu **Master Data** di Dashboard agar data masuk secara terkontrol setelah lolos validasi (menghindari perubahan *live* yang belum selesai diedit).

3. **Tim Fullstack (Backend, Neon DB, Dashboard):**
   - **Database:** Menyediakan tabel transaksi belanja (menerima payload `ExtractionResponse` dari Bot/AI) dan tabel **Master Data Bahan** di Neon PostgreSQL sebagai *Single Source of Truth*.
   - **Dashboard:**
     - Menampilkan ringkasan belanja, status anomali harga, serta hasil estimasi produksi (`/api/v1/predict`).
     - Menyediakan menu **Master Data** (tabel + fitur bulk import CSV/Excel untuk Tim Data).
   - **Fase Lanjutan:** Menyediakan endpoint `GET /api/master-ingredients` agar AI Service dapat mengambil harga acuan terbaru langsung dari Neon DB (menggantikan nilai statis di `app/core/master_data.py`).
