import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional

import joblib
import numpy as np
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.config import settings
from app.schemas.extraction import (
    BackendPurchaseResponse,
    ExtractTextRequest,
    ExtractionResponse,
    TranscriptResponse,
)
from app.services.backend_adapter import BackendContractError, to_backend_payload
from app.services.extractor import extract_items
from fastapi import UploadFile, File
from app.services.transcriber import (
    transcribe_and_extract,
    transcribe_audio,
    AudioDurationError,
    ALLOWED_EXTENSIONS,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Dapoer Cia AI Service",
    description=(
        "Multi-Output MLP untuk estimasi bahan baku Onde Ketawa (v1) + "
        "Groq LLM Extraction untuk catatan belanja teks & suara (v2)."
    ),
    version="2.0.0",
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


@app.post(
    "/api/v1/extract-text",
    response_model=ExtractionResponse,
    summary="Extract shopping items from text",
    description=(
        "Extract structured shopping items, standardized units, and ±15% price anomaly flags "
        "from Indonesian text."
    ),
    tags=["Extraction"],
)
def extract_text(req: ExtractTextRequest) -> ExtractionResponse:
    try:
        return extract_items(req.text)
    except RuntimeError as exc:
        logger.error("Configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Invalid LLM response: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during extract-text")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc


@app.post(
    "/api/v1/extract-voice",
    response_model=ExtractionResponse,
    summary="Extract shopping items from voice note",
    description=(
        "Accepts audio files (ogg, wav, mp3, m4a), converts via FFmpeg, validates duration (1.5s-60s), "
        "transcribes with faster-whisper, and extracts structured items via Groq."
    ),
    tags=["Extraction"],
)
async def extract_voice(
    file: UploadFile = File(
        ...,
        description=f"Audio file. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
    ),
) -> ExtractionResponse:
    try:
        audio_bytes = await file.read()
    except Exception as exc:
        logger.error("Failed to read uploaded file: %s", exc)
        raise HTTPException(status_code=400, detail="Gagal membaca file yang diupload.") from exc

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="File audio kosong.")

    filename = file.filename or "audio.ogg"

    try:
        return transcribe_and_extract(audio_bytes, filename)
    except AudioDurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Runtime error during extract-voice: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during extract-voice")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc


# ==============================================================================
# Integrasi Backend Fullstack (Express) — kontrak purchaseExtraction.interface.js
# ==============================================================================
def require_backend_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Check X-API-Key when AI_SERVICE_API_KEY is configured."""
    expected = settings.ai_service_api_key
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="API key tidak valid.")


@app.post(
    "/api/v1/backend/extract-purchase",
    response_model=BackendPurchaseResponse,
    summary="Extract purchase items in the backend's contract shape",
    description=(
        "Dipanggil oleh provider AI di backend Express. Mengembalikan "
        "`items[] {nama_bahan, jumlah, satuan, harga_satuan}` yang lolos validasi zod backend. "
        "422 jika teks bukan catatan belanja atau nama bahan/jumlah tidak disebutkan."
    ),
    tags=["Backend Integration"],
    dependencies=[Depends(require_backend_api_key)],
)
def backend_extract_purchase(req: ExtractTextRequest) -> Dict[str, Any]:
    try:
        resp = extract_items(req.text)
    except RuntimeError as exc:
        logger.error("Configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Invalid LLM response: %s", exc)
        raise HTTPException(status_code=502, detail="Respons LLM tidak valid.") from exc
    except Exception as exc:
        logger.exception("Unexpected error during backend extract-purchase")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc

    try:
        return to_backend_payload(resp)
    except BackendContractError as exc:
        raise HTTPException(
            status_code=422,
            detail={"status": exc.status, "message": exc.message, "items": exc.missing},
        ) from exc


@app.post(
    "/api/v1/backend/transcribe",
    response_model=TranscriptResponse,
    summary="Speech-to-text only (for the backend's speech provider)",
    tags=["Backend Integration"],
    dependencies=[Depends(require_backend_api_key)],
)
async def backend_transcribe(
    file: UploadFile = File(
        ...,
        description=f"Audio file. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
    ),
) -> Dict[str, Any]:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="File audio kosong.")

    try:
        transcript, duration, stt_ms = transcribe_audio(audio_bytes, file.filename or "audio.ogg")
    except AudioDurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Runtime error during transcribe: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during transcribe")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc

    if not transcript.strip():
        raise HTTPException(status_code=422, detail="Suara tidak terdengar jelas, transkrip kosong.")

    return {"transcript": transcript, "audio_duration_sec": duration, "stt_latency_ms": stt_ms}