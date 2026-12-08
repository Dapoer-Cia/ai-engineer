"""Groq LLM item extraction, deterministic unit conversion, and ±15% price guardrail."""

import json
import logging
import time
from typing import Any, Optional

from groq import Groq

from app.core.config import settings
from app.core.master_data import (
    INGREDIENT_ALIASES,
    KNOWN_INGREDIENTS_SET,
    PRICE_ANOMALY_THRESHOLD_PCT,
    REFERENCE_PRICES,
    STANDARD_UNIT,
    UNIT_CONVERSION,
)
from app.schemas.extraction import ExtractedItem, ExtractionResponse

logger = logging.getLogger(__name__)

_groq_client: Optional[Groq] = None

NO_ITEMS_MESSAGE = (
    "Pesan ini tidak terdeteksi sebagai catatan belanja. "
    "Contoh: \"beli terigu 2 kilo 26 ribu\"."
)
INCOMPLETE_MESSAGE = (
    "Ada data yang belum diisi (lihat missing_fields tiap item). "
    "Lengkapi dulu sebelum disimpan."
)


def _to_number(value: Any) -> float:
    """Parse an LLM-provided number; anything unparseable counts as 0 (not mentioned)."""
    if isinstance(value, bool) or value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip().replace(",", "."))
    except ValueError:
        return 0.0


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        if not settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY tidak ditemukan. "
                "Pastikan file .env berisi GROQ_API_KEY yang valid."
            )
        _groq_client = Groq(api_key=settings.groq_api_key)
    return _groq_client


def _build_system_prompt() -> str:
    alias_lines: list[str] = []
    for bahan, aliases in INGREDIENT_ALIASES.items():
        alias_str = ", ".join(aliases)
        alias_lines.append(f'  - "{bahan}" → alias: {alias_str}')
    aliases_block = "\n".join(alias_lines)

    return f"""Kamu adalah asisten pencatat belanja bahan baku untuk UMKM kue rumahan "Dapoer Cia".
Tugasmu: ekstrak semua item belanja dari teks input, lalu kembalikan HANYA JSON valid (tanpa markdown, tanpa komentar, tanpa penjelasan tambahan).

## ATURAN WAJIB

### 1. Pemetaan Nama Bahan (Strict Enum — 10 nama standar)
Petakan setiap item ke SALAH SATU dari 10 nama standar berikut PERSIS (case-sensitive):
{aliases_block}
Jika item TIDAK cocok ke salah satu dari 10 nama di atas, gunakan:
  nama_bahan: "Lainnya", is_known_ingredient: false

### 2. Angka Terbilang (Bahasa Indonesia → Angka Numerik)
Konversi semua angka terbilang ke angka numerik:
  - "satu / sebuah / sekilo / satu kilo" → 1
  - "dua" → 2, "tiga" → 3, dst.
  - "setengah" → 0.5, "seperempat" → 0.25, "dua setengah" → 2.5
  - "ribu" → ×1.000, "puluh ribu" → ×10.000, "ratus ribu" → ×100.000, "juta" → ×1.000.000
  - Contoh: "dua puluh enam ribu" → 26000, "dua ratus delapan puluh ribu" → 280000
  - Contoh: "enam belas ribu" → 16000, "tiga puluh ribu" → 30000

### 3. Self-Correction (KRITIS — ambil nilai TERAKHIR setelah koreksi)
Jika user mengoreksi dirinya sendiri, ABAIKAN nilai sebelum koreksi dan AMBIL nilai setelah koreksi.
Kata-kata sinyal koreksi: "eh", "maaf", "salah", "bukan", "maksudnya", "koreksi", "revisi", "harusnya", "ding", "ah".
Contoh: "beli sekilo... eh maaf setengah kilo aja" → jumlah_asal: 0.5, satuan_asal: "kg"
Contoh: "gula halus sekilo eh maaf setengah kilo aja 16 ribu" → jumlah_asal: 0.5, satuan_asal: "kg", total_harga_rp: 16000

### 4. Multi-Item dalam Satu Kalimat
Satu teks bisa mengandung banyak item belanja. Ekstrak SEMUA item yang ditemukan.
Kata pemisah umum: "sama", "dan", "terus", "plus", "juga", "kemudian", "lalu".

### 5. Harga
- Ekstrak hanya nominal Rupiah (integer). Jangan konversi satuan harga.
- Kata "total" mengacu ke total semua item, bukan per item (kecuali hanya 1 item).

### 5b. Data Tidak Disebutkan — JANGAN MENEBAK
- Harga tidak disebutkan untuk suatu item → total_harga_rp: 0
- Jumlah tidak disebutkan → jumlah_asal: 0, satuan_asal: ""
- Nama bahan tidak disebutkan (mis. "10 kilo harga 130 ribu") → raw_item_name: "", nama_bahan: "Lainnya", is_known_ingredient: false
- Jangan pernah mengisi angka yang tidak diucapkan user.

### 5c. Bukan Catatan Belanja
Jika teks sama sekali tidak berisi pembelian bahan (mis. "besok libur ya", "halo", "terima kasih"), kembalikan: {{"items": []}}

### 6. Satuan — Kembalikan Apa Adanya dari Input User
Kembalikan satuan persis seperti yang disebut user (lowercase):
  "kilo", "kg", "kilogram", "gram", "gr", "ons", "liter", "lt", "ml",
  "butir", "biji", "bungkus", "bks", "botol", "btl", "pak", "pack",
  "pouch", "pcs", "buah", "karung", "jerigen", "sendok teh", "sdt"

### 7. Format Output (WAJIB — HANYA JSON ini, tanpa apapun di luar JSON)
{{"items": [
  {{
    "raw_item_name": "string — nama bahan persis dari input user, lowercase",
    "nama_bahan": "string — WAJIB salah satu dari 10 nama standar atau 'Lainnya'",
    "is_known_ingredient": true,
    "jumlah_asal": 1.0,
    "satuan_asal": "string — satuan asli dari input user",
    "total_harga_rp": 0
  }}
]}}"""


SYSTEM_PROMPT: str = _build_system_prompt()


def convert_unit(nama_bahan: str, jumlah: float, satuan: str) -> tuple[float, str]:
    """Convert an input quantity and unit into the ingredient's standard unit."""
    satuan_lower = satuan.strip().lower()
    target_unit = STANDARD_UNIT.get(nama_bahan, "unit")

    # Ingredient-specific conversions take precedence over general weight/volume rules
    bahan_specific = UNIT_CONVERSION.get(nama_bahan, {})
    if satuan_lower in bahan_specific:
        return round(jumlah * bahan_specific[satuan_lower], 6), target_unit

    if target_unit == "gram":
        umum_gram = UNIT_CONVERSION.get("_umum_gram", {})
        if satuan_lower in umum_gram:
            return round(jumlah * umum_gram[satuan_lower], 6), "gram"

    if target_unit == "liter":
        umum_liter = UNIT_CONVERSION.get("_umum_liter", {})
        if satuan_lower in umum_liter:
            return round(jumlah * umum_liter[satuan_lower], 6), "liter"

    if satuan_lower == target_unit or satuan_lower in (target_unit, "unit"):
        return jumlah, target_unit

    logger.warning(
        "Unrecognized unit '%s' for '%s'; keeping original value.",
        satuan, nama_bahan,
    )
    return jumlah, satuan_lower


def check_price_anomaly(
    nama_bahan: str,
    jumlah_baku: float,
    total_harga_rp: int,
) -> dict[str, Any]:
    """Compare actual unit price against reference price and flag deviations > 15%."""
    result: dict[str, Any] = {
        "harga_per_satuan_baku_rp": None,
        "harga_acuan_rp": None,
        "deviasi_harga_persen": None,
        "is_price_anomaly": False,
        "anomaly_reason": None,
    }

    harga_acuan = REFERENCE_PRICES.get(nama_bahan)
    if harga_acuan is None or total_harga_rp <= 0 or jumlah_baku <= 0:
        result["harga_acuan_rp"] = harga_acuan
        return result

    satuan_baku = STANDARD_UNIT.get(nama_bahan, "unit")
    harga_satuan_aktual = total_harga_rp / jumlah_baku
    deviasi_persen = (harga_satuan_aktual - harga_acuan) / harga_acuan * 100.0

    result["harga_per_satuan_baku_rp"] = round(harga_satuan_aktual, 4)
    result["harga_acuan_rp"] = harga_acuan
    result["deviasi_harga_persen"] = round(deviasi_persen, 2)

    if abs(deviasi_persen) > PRICE_ANOMALY_THRESHOLD_PCT:
        result["is_price_anomaly"] = True
        sign = "+" if deviasi_persen > 0 else ""
        harga_aktual_display = f"Rp{total_harga_rp:,.0f}/{jumlah_baku:g} {satuan_baku}"
        harga_acuan_display = f"Rp{harga_acuan:,.2f}/{satuan_baku}"

        result["anomaly_reason"] = (
            f"Harga aktual {harga_aktual_display} "
            f"menyimpang {sign}{deviasi_persen:.1f}% dari harga acuan {harga_acuan_display} "
            f"(batas wajar ±{PRICE_ANOMALY_THRESHOLD_PCT:.0f}%). Mohon cek ulang nominal."
        )

    return result


def _call_groq(text: str) -> tuple[list[dict], int]:
    """Call Groq chat completions with JSON mode and return (raw_items, latency_ms)."""
    client = _get_groq_client()
    t0 = time.monotonic()

    response = client.chat.completions.create(
        model=settings.groq_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )

    latency_ms = int((time.monotonic() - t0) * 1000)
    raw_content = response.choices[0].message.content or "{}"

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Groq returned invalid JSON: {raw_content[:200]}"
        ) from exc

    if "items" not in parsed or not isinstance(parsed["items"], list):
        raise ValueError(
            f"Groq response missing list field 'items': {raw_content[:200]}"
        )

    return parsed["items"], latency_ms


def extract_items(
    text: str,
    *,
    input_text_override: Optional[str] = None,
    raw_transcript: Optional[str] = None,
    audio_duration_sec: Optional[float] = None,
    stt_latency_ms: Optional[int] = None,
) -> ExtractionResponse:
    """Extract shopping items via Groq LLM and apply deterministic unit conversion and price checks."""
    t_total_start = time.monotonic()
    display_text = input_text_override if input_text_override is not None else text

    raw_items, llm_latency_ms = _call_groq(text)

    extracted_items: list[ExtractedItem] = []
    has_anomaly = False
    total_pengeluaran = 0

    for raw in raw_items:
        if not isinstance(raw, dict):
            continue

        nama_bahan: str = str(raw.get("nama_bahan") or "Lainnya").strip()
        raw_item_name: str = str(raw.get("raw_item_name") or "").strip().lower()
        is_known: bool = bool(raw.get("is_known_ingredient", False))

        if nama_bahan not in KNOWN_INGREDIENTS_SET:
            nama_bahan = "Lainnya"
            is_known = False

        # Nilai kosong/negatif/tidak valid dianggap "tidak disebutkan", bukan ditebak
        jumlah_asal: float = max(0.0, _to_number(raw.get("jumlah_asal")))
        satuan_asal: str = str(raw.get("satuan_asal") or "").strip().lower()
        total_harga_rp: int = max(0, int(round(_to_number(raw.get("total_harga_rp")))))

        missing_fields: list[str] = []
        if not raw_item_name and not is_known:
            missing_fields.append("nama_bahan")
        if jumlah_asal <= 0:
            missing_fields.append("jumlah")
        if total_harga_rp <= 0:
            missing_fields.append("harga")

        # Item kosong total (halusinasi LLM) dibuang
        if len(missing_fields) == 3:
            continue

        # Konversi satuan deterministik
        if is_known and jumlah_asal > 0:
            jumlah_baku, satuan_baku = convert_unit(nama_bahan, jumlah_asal, satuan_asal)
        else:
            jumlah_baku = jumlah_asal
            satuan_baku = satuan_asal

        # Price guardrail deterministik
        anomaly_data = check_price_anomaly(nama_bahan, jumlah_baku, total_harga_rp)

        if anomaly_data["is_price_anomaly"]:
            has_anomaly = True

        total_pengeluaran += total_harga_rp

        extracted_items.append(
            ExtractedItem(
                nama_bahan=nama_bahan,
                raw_item_name=raw_item_name,
                is_known_ingredient=is_known,
                jumlah_asal=jumlah_asal,
                satuan_asal=satuan_asal,
                jumlah_baku=jumlah_baku,
                satuan_baku=satuan_baku,
                total_harga_rp=total_harga_rp,
                harga_per_satuan_baku_rp=anomaly_data["harga_per_satuan_baku_rp"],
                harga_acuan_rp=anomaly_data["harga_acuan_rp"],
                deviasi_harga_persen=anomaly_data["deviasi_harga_persen"],
                is_price_anomaly=anomaly_data["is_price_anomaly"],
                anomaly_reason=anomaly_data["anomaly_reason"],
                missing_fields=missing_fields,
                is_complete=not missing_fields,
            )
        )

    total_latency_ms = int((time.monotonic() - t_total_start) * 1000)

    if not extracted_items:
        status = "no_items"
        is_complete = False
        message = NO_ITEMS_MESSAGE
    else:
        status = "success"
        is_complete = all(item.is_complete for item in extracted_items)
        message = None if is_complete else INCOMPLETE_MESSAGE

    return ExtractionResponse(
        status=status,
        message=message,
        is_complete=is_complete,
        input_text=display_text,
        has_anomaly=has_anomaly,
        total_pengeluaran_rp=total_pengeluaran,
        items=extracted_items,
        latency_ms=total_latency_ms,
        # fields — None saat dipanggil dari extract-text
        raw_transcript=raw_transcript,
        audio_duration_sec=audio_duration_sec,
        stt_latency_ms=stt_latency_ms,
        llm_latency_ms=llm_latency_ms if (raw_transcript is not None) else None,
    )
