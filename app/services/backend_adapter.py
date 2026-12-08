"""Map AI extraction output to the fullstack backend's purchase-draft contract.

Backend contract (fullstack-developer: purchaseExtraction.interface.js):
    { "items": [ { "nama_bahan": str(min 1), "jumlah": number > 0,
                   "satuan": str(min 1), "harga_satuan": number >= 0 } ] }  # min 1 item

The backend matches `nama_bahan` exactly (case-insensitive) against its bahan_baku
table and `satuan` against the units registered for that ingredient. Every
bahan_baku always has its base unit (faktor 1), so known ingredients are sent in
their standard unit (gram, butir, liter, sdt, pouch) to maximize matching.
"""

from app.schemas.extraction import ExtractedItem, ExtractionResponse

# Fields the backend cannot accept as empty; harga may be 0 (admin fills it in the draft).
BLOCKING_FIELDS = ("nama_bahan", "jumlah")


class BackendContractError(ValueError):
    """Raised when the extraction cannot satisfy the backend contract."""

    def __init__(self, status: str, message: str, missing: list[dict]):
        super().__init__(message)
        self.status = status
        self.message = message
        self.missing = missing


def _round(value: float, decimals: int = 4) -> float:
    return round(float(value), decimals)


def to_backend_item(item: ExtractedItem) -> dict:
    """Convert one extracted item into the backend item shape (plus informational extras)."""
    if item.is_known_ingredient:
        nama = item.nama_bahan
        jumlah = item.jumlah_baku
        satuan = item.satuan_baku
    else:
        nama = item.raw_item_name
        jumlah = item.jumlah_asal
        satuan = item.satuan_asal

    satuan = (satuan or "").strip() or "unit"
    harga_satuan = _round(item.total_harga_rp / jumlah) if item.total_harga_rp > 0 and jumlah > 0 else 0.0

    return {
        # --- backend contract ---
        "nama_bahan": nama,
        "jumlah": _round(jumlah),
        "satuan": satuan,
        "harga_satuan": harga_satuan,
        # --- extra info (ignored by backend's zod schema, useful for UI/debug) ---
        "raw_item_name": item.raw_item_name,
        "is_known_ingredient": item.is_known_ingredient,
        "jumlah_asal": item.jumlah_asal,
        "satuan_asal": item.satuan_asal,
        "total_harga_rp": item.total_harga_rp,
        "missing_fields": item.missing_fields,
        "is_price_anomaly": item.is_price_anomaly,
        "anomaly_reason": item.anomaly_reason,
    }


def to_backend_payload(resp: ExtractionResponse) -> dict:
    """Return the backend payload, or raise BackendContractError if it cannot be satisfied."""
    if not resp.items:
        raise BackendContractError(
            status="no_items",
            message=resp.message or "Teks tidak berisi catatan belanja.",
            missing=[],
        )

    blocking = [
        {"index": i, "raw_item_name": item.raw_item_name, "missing_fields": item.missing_fields}
        for i, item in enumerate(resp.items)
        if any(f in item.missing_fields for f in BLOCKING_FIELDS)
    ]
    if blocking:
        raise BackendContractError(
            status="incomplete",
            message=(
                "Nama bahan atau jumlah belum disebutkan. "
                "Kirim ulang catatan dengan nama bahan dan jumlahnya."
            ),
            missing=blocking,
        )

    return {
        "items": [to_backend_item(item) for item in resp.items],
        "input_text": resp.input_text,
        "is_complete": resp.is_complete,
        "has_anomaly": resp.has_anomaly,
        "message": resp.message,
        "raw_transcript": resp.raw_transcript,
    }
