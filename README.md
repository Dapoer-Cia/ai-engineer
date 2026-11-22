# Dapoer Cia — AI Service

Service AI dan notebook eksperimen untuk proyek Dapoer Cia. Saat ini baru mencakup model prediksi kebutuhan 10 bahan baku per batch produksi (Multi-Output MLP) yang di-expose lewat FastAPI.

## Structure

```text
.
├── app/
│   ├── artifacts/          # model (.joblib) & metadata
│   ├── main.py             # FastAPI entrypoint
│   └── requirements.txt
├── model-research/
│   └── 01_train_mlp_dapoer_cia.ipynb
├── Dockerfile
└── docker-compose.yml
```

## Quick Start

### Docker

```bash
git clone https://github.com/Dapoer-Cia/ai-engineer.git
cd ai-engineer
docker compose up --build
```

Server aktif di `http://localhost:8000`. Untuk stop: `docker compose down`.

### Local (Python 3.11+)

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r app/requirements.txt
uvicorn app.main:app --reload --port 8000
```

## API

Dokumentasi interaktif tersedia di `http://localhost:8000/docs`.

- `GET /health` — cek status service & metadata model
- `POST /api/v1/predict` — prediksi 10 bahan baku + estimasi biaya & HPP

Contoh request:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"jumlah_pouch": 50}'
```

**Catatan untuk integrasi:**
- `jumlah_pouch` menerima integer `1–500`.
- Data latih berada di rentang `5–50` pouch. Input di atas `50` tetap diproses (ekstrapolasi), tapi response akan mengembalikan `is_extrapolation: true` beserta pesan di field `warning`.

## Model Notes

- **Model:** Multi-Output `MLPRegressor` — `hidden_layer_sizes=(64, 32)`, `relu`, `alpha=0.01`, `solver="lbfgs"`.
- **Dataset:** 174 batch bersih (`5–50` pouch), dengan pola non-linear (*diminishing returns*) pada `minyak_goreng_l`.
- **5-Fold CV:**
  - Linear Regression (baseline): MAPE all `2.03%`, MAPE minyak `3.55%`
  - MLP Regressor (main): MAPE all `2.00%`, MAPE minyak `2.52%`

Detail evaluasi, residual plot, dan error analysis ada di `model-research/01_train_mlp_dapoer_cia.ipynb`.