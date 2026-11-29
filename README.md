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
│   └── telegram_bot.py     # Telegram Bot (/start, /help, voice, text, Simpan/Batal)
├── model-research/
│   └── 01_train_mlp_dapoer_cia.ipynb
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
      "anomaly_reason": null
    }
  ],
  "latency_ms": 483,
  "raw_transcript": null,
  "audio_duration_sec": null,
  "stt_latency_ms": null,
  "llm_latency_ms": null
}
```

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

---

## Model & Guardrails

### Model v1 (Estimasi Produksi)
- **Algoritma:** Multi-Output `MLPRegressor` (`hidden_layer_sizes=(64, 32)`, `relu`, `alpha=0.01`, `solver="lbfgs"`).
- **Evaluasi 5-Fold CV:** MAPE keseluruhan `2.00%`, MAPE minyak `2.52%`.
- Detail riset ada di [model-research/01_train_mlp_dapoer_cia.ipynb](model-research/01_train_mlp_dapoer_cia.ipynb).

### Pipeline v2 (Ekstraksi Belanja)
- **Speech-to-Text:** `faster-whisper` model `small` (`device="cpu"`, `compute_type="int8"`, `beam_size=1`) dengan `initial_prompt` kosakata dapur Indonesia.
- **NLU Extraction:** Groq Chat Completions (`temperature=0`, JSON mode) untuk menangani multi-item, merek lokal, angka terbilang, dan *self-correction* (mengambil nilai koreksi terakhir).
- **Guardrails Deterministik (Python):**
  - Konversi satuan otomatis ke satuan baku (`gram`, `butir`, `liter`, `sdt`, `pouch`, termasuk `1 pak pouch = 10 pouch`).
  - Deteksi anomali harga: menghitung deviasi `(harga_aktual - harga_acuan) / harga_acuan`; jika `|deviasi| > 15%`, `is_price_anomaly` dan `has_anomaly` diset `true`.
  - Bot Telegram mewajibkan konfirmasi tombol **[✅ Simpan]** / **[❌ Batal]** sebelum data dicatat.

---

## Automated Testing

Jalankan seluruh unit & regression tests (tanpa membutuhkan internet atau API key):

```bash
python3.11 -m pytest tests/ -v -m "not integration"
```

Output yang diharapkan: **64 passed**.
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
   - Pada prototype MVP, tombol **✅ Simpan** di `bot/storage.py` menulis ke file lokal `data/saved_transactions.json`. Saat integrasi Fullstack siap, cukup ganti implementasi `save_transaction()` untuk melakukan `POST` ke endpoint Backend Fullstack.

2. **Tim Data (Pemilik Master Data):**
   - Mengelola daftar bahan standar, satuan baku, dan harga acuan melalui template **Excel/CSV** (atau Google Sheet pada fase lanjutan).
   - Melakukan upload melalui menu **Master Data** di Dashboard agar data masuk secara terkontrol setelah lolos validasi (menghindari perubahan *live* yang belum selesai diedit).

3. **Tim Fullstack (Backend, Neon DB, Dashboard):**
   - **Database:** Menyediakan tabel transaksi belanja (menerima payload `ExtractionResponse` dari Bot/AI) dan tabel **Master Data Bahan** di Neon PostgreSQL sebagai *Single Source of Truth*.
   - **Dashboard:**
     - Menampilkan ringkasan belanja, status anomali harga, serta hasil estimasi produksi (`/api/v1/predict`).
     - Menyediakan menu **Master Data** (tabel + fitur bulk import CSV/Excel untuk Tim Data).
   - **Fase Lanjutan:** Menyediakan endpoint `GET /api/master-ingredients` agar AI Service dapat mengambil harga acuan terbaru langsung dari Neon DB (menggantikan nilai statis di `app/core/master_data.py`).
