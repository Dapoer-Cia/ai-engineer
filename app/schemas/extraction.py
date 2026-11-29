"""Pydantic v2 request and response schemas for text and voice extraction."""

from typing import Optional

from pydantic import BaseModel, Field


class ExtractTextRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Indonesian shopping note text (slang and local brands supported).",
        examples=["terigu segitiga biru 2 kilo 26 ribu sama minyak bimoli 2 liter 48 ribu"],
    )


class ExtractedItem(BaseModel):
    nama_bahan: str = Field(
        description="Standard ingredient name (one of the 10 known items, or 'Lainnya')."
    )
    raw_item_name: str = Field(
        description="Original ingredient name from user input, lowercase."
    )
    is_known_ingredient: bool = Field(
        description="True if mapped to one of the 10 standard ingredients."
    )
    jumlah_asal: float = Field(
        description="Quantity in the original unit."
    )
    satuan_asal: str = Field(
        description="Original unit from user input (e.g., kg, liter, butir, pak)."
    )
    jumlah_baku: float = Field(
        description="Quantity converted to standard unit."
    )
    satuan_baku: str = Field(
        description="Standard unit (gram, butir, liter, sdt, pouch)."
    )
    total_harga_rp: int = Field(
        description="Total price paid in IDR. 0 if omitted."
    )
    harga_per_satuan_baku_rp: Optional[float] = Field(
        default=None,
        description="Actual unit price (total_harga_rp / jumlah_baku), or None if unavailable.",
    )
    harga_acuan_rp: Optional[float] = Field(
        default=None,
        description="Reference unit price from Resep_Okt2026, or None for 'Lainnya'.",
    )
    deviasi_harga_persen: Optional[float] = Field(
        default=None,
        description="Percentage deviation from reference price.",
    )
    is_price_anomaly: bool = Field(
        default=False,
        description="True if |deviasi_harga_persen| > 15%.",
    )
    anomaly_reason: Optional[str] = Field(
        default=None,
        description="Human-readable anomaly warning, or None.",
    )


class ExtractionResponse(BaseModel):
    status: str = Field(default="success")
    input_text: str = Field(description="Echo of the input text.")
    has_anomaly: bool = Field(
        default=False,
        description="True if any item has is_price_anomaly=True.",
    )
    total_pengeluaran_rp: int = Field(
        description="Sum of total_harga_rp across all extracted items."
    )
    items: list[ExtractedItem] = Field(description="List of extracted items.")
    latency_ms: int = Field(description="Total processing latency in milliseconds.")

    # Populated only for voice extraction
    raw_transcript: Optional[str] = Field(
        default=None,
        description="Raw Whisper transcript before LLM extraction.",
    )
    audio_duration_sec: Optional[float] = Field(
        default=None,
        description="Audio duration in seconds.",
    )
    stt_latency_ms: Optional[int] = Field(
        default=None,
        description="Whisper STT latency in milliseconds.",
    )
    llm_latency_ms: Optional[int] = Field(
        default=None,
        description="Groq LLM latency in milliseconds.",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "status": "success",
            "input_text": "terigu segitiga biru 2 kilo 26 ribu",
            "has_anomaly": False,
            "total_pengeluaran_rp": 26000,
            "items": [
                {
                    "nama_bahan": "Tepung terigu",
                    "raw_item_name": "terigu segitiga biru",
                    "is_known_ingredient": True,
                    "jumlah_asal": 2.0,
                    "satuan_asal": "kilo",
                    "jumlah_baku": 2000.0,
                    "satuan_baku": "gram",
                    "total_harga_rp": 26000,
                    "harga_per_satuan_baku_rp": 13.0,
                    "harga_acuan_rp": 13.0,
                    "deviasi_harga_persen": 0.0,
                    "is_price_anomaly": False,
                    "anomaly_reason": None,
                }
            ],
            "latency_ms": 412,
            "raw_transcript": None,
            "audio_duration_sec": None,
            "stt_latency_ms": None,
            "llm_latency_ms": None,
        }
    }}
