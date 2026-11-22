import json
from pathlib import Path
from typing import Dict, Any, Optional

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="Dapoer Cia AI Service — Estimasi Bahan Baku",
    description="API Multi-Output MLP untuk memprediksi kebutuhan 10 bahan baku Onde Ketawa per batch PO.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Artefak Model 
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
mlp_model = joblib.load(ARTIFACTS_DIR / "mlp_dapoer_cia.joblib")
scaler_x = joblib.load(ARTIFACTS_DIR / "scaler_x.joblib")
scaler_y = joblib.load(ARTIFACTS_DIR / "scaler_y.joblib")

with open(ARTIFACTS_DIR / "model_metadata.json", "r") as f:
    METADATA = json.load(f)

TARGET_COLS = METADATA["target_cols"]
HARGA_MAP = METADATA["harga_satuan_okt2026"]
BIAYA_TETAP = METADATA["biaya_tetap_produksi_rp"]
MAX_TRAINED_POUCH = METADATA["max_trained_pouch"]

# Skema Request (Validasi Input)
class PredictRequest(BaseModel):
    jumlah_pouch: int = Field(
        ...,
        ge=1,
        le=500,
        description="Total target produksi (jumlah pouch) dalam 1 sesi masak PO.",
        examples=[50],
    )

@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": METADATA["model_name"],
        "trained_samples": METADATA["trained_samples"],
        "trained_range_pouch": [METADATA["min_trained_pouch"], MAX_TRAINED_POUCH],
    }


# Endpoint Utama Prediksi Kebutuhan Bahan Baku
@app.post("/api/v1/predict")
def predict_ingredients(req: PredictRequest) -> Dict[str, Any]:
    pouch = req.jumlah_pouch

    # Inferensi MLP
    x_in = scaler_x.transform(np.array([[pouch]]))
    y_out_scaled = mlp_model.predict(x_in)
    y_out = scaler_y.inverse_transform(y_out_scaled)[0]

    daftar_bahan = []
    total_biaya_bahan = 0.0
    minyak_prediksi_l = 0.0

    for col, raw_val in zip(TARGET_COLS, y_out):
        val = max(0.0, float(raw_val))

        # Rules Post-Processing Dapur
        if col == "packaging_pouch_pcs":
            # Aturan bisnis mutlak 1:1
            final_val = int(pouch)
        elif col == "telur_butir":
            final_val = max(1, int(round(val)))
        elif col in ["minyak_goreng_l", "garam_sdt"]:
            final_val = round(val, 2)
        else:
            final_val = max(1, int(round(val)))

        if col == "minyak_goreng_l":
            minyak_prediksi_l = final_val

        info = HARGA_MAP[col]
        estimasi_biaya = round(final_val * info["harga"])
        total_biaya_bahan += estimasi_biaya

        daftar_bahan.append({
            "key": col,
            "nama_bahan": info["nama"],
            "jumlah": final_val,
            "satuan": info["satuan"],
            "harga_per_satuan_rp": info["harga"],
            "estimasi_biaya_rp": estimasi_biaya,
        })

    # Summary Bisnis & Komparasi Efisiensi Minyak vs Linear Polos (0.15 L/pouch)
    total_biaya_produksi = round(total_biaya_bahan + BIAYA_TETAP)
    estimasi_hpp_per_pouch = round(total_biaya_produksi / pouch)

    minyak_linear_l = round(0.15 * pouch, 2)
    selisih_minyak_l = round(minyak_linear_l - minyak_prediksi_l, 2)
    penghematan_minyak_rp = round(selisih_minyak_l * HARGA_MAP["minyak_goreng_l"]["harga"])

    # Guardrail Ekstrapolasi
    is_extrapolation = pouch > MAX_TRAINED_POUCH
    warning_msg: Optional[str] = None
    if is_extrapolation:
        warning_msg = (
            f"Input {pouch} pouch melebihi batas data latih ({MAX_TRAINED_POUCH} pouch). "
            "Hasil menggunakan mode ekstrapolasi; mohon konfirmasi ulang kapasitas wajan & stok."
        )

    return {
        "status": "success",
        "input": {"jumlah_pouch": pouch},
        "is_extrapolation": is_extrapolation,
        "warning": warning_msg,
        "ringkasan_biaya": {
            "total_biaya_bahan_rp": round(total_biaya_bahan),
            "biaya_operasional_tetap_rp": BIAYA_TETAP,
            "total_biaya_produksi_rp": total_biaya_produksi,
            "estimasi_hpp_per_pouch_rp": estimasi_hpp_per_pouch,
        },
        "efisiensi_minyak": {
            "prediksi_mlp_liter": minyak_prediksi_l,
            "hitungan_linear_polos_liter": minyak_linear_l,
            "penghematan_liter": selisih_minyak_l,
            "penghematan_biaya_rp": penghematan_minyak_rp,
        },
        "bahan_baku": daftar_bahan,
    }