"""Telegram bot for Dapoer Cia expense recording (text & voice note)."""

import logging
import re
import sys
from pathlib import Path

import httpx
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

sys.path.insert(0, str(Path(__file__).parents[1]))

from app.core.config import settings
from bot.storage import save_transaction, get_transaction_count

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)
# httpx mencatat URL lengkap Telegram API yang memuat bot token; jangan tampilkan di log
logging.getLogger("httpx").setLevel(logging.WARNING)

VOICE_MIN_DURATION_SEC: int = 2
VOICE_MAX_DURATION_SEC: int = 60

PENDING_KEY = "pending_transaction"
PENDING_MSG_ID_KEY = "pending_msg_id"
# Pesan konfirmasi terakhir yang sudah selesai; ketukan tombol berulang diabaikan
DONE_MSG_ID_KEY = "done_msg_id"

# Batas input sama dengan PredictRequest di app/main.py
PREDICT_MIN_POUCH: int = 1
PREDICT_MAX_POUCH: int = 500
_POUCH_ARG_RE = re.compile(r"^\s*(\d+)\s*(pouch|pcs)?\s*$", re.IGNORECASE)


def _format_rupiah(amount: int) -> str:
    """Format an integer amount into Rupiah string (e.g. 'Rp 26.000')."""
    return f"Rp {amount:,.0f}".replace(",", ".")


def _format_angka(value: float) -> str:
    """Format angka gaya Indonesia: 1783 → '1.783', 2.91 → '2,91'."""
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{value:g}".replace(".", ",")


def _parse_pouch_arg(args: list[str]) -> int | None:
    """Ambil jumlah pouch dari argumen command, mis. ['30'] atau ['30', 'pouch']."""
    match = _POUCH_ARG_RE.match(" ".join(args))
    return int(match.group(1)) if match else None


def _format_predict_message(data: dict) -> str:
    """Format response /api/v1/predict → string MarkdownV2 siap kirim ke Telegram."""
    pouch = data["input"]["jumlah_pouch"]
    ringkasan = data["ringkasan_biaya"]
    minyak = data["efisiensi_minyak"]

    lines: list[str] = [
        f"🧮 *Estimasi Bahan untuk {_escape_md(_format_angka(pouch))} Pouch*",
        "",
        "📦 *Kebutuhan Bahan:*",
    ]
    for bahan in data["bahan_baku"]:
        jumlah = f"{_format_angka(bahan['jumlah'])} {bahan['satuan']}"
        biaya = _format_rupiah(bahan["estimasi_biaya_rp"])
        lines.append(
            f"• {_escape_md(bahan['nama_bahan'])}: *{_escape_md(jumlah)}* "
            f"\\({_escape_md(biaya)}\\)"
        )

    lines += [
        "",
        "💰 *Ringkasan Biaya:*",
        f"├ Bahan baku: {_escape_md(_format_rupiah(ringkasan['total_biaya_bahan_rp']))}",
        f"├ Operasional: {_escape_md(_format_rupiah(ringkasan['biaya_operasional_tetap_rp']))}",
        f"├ *Total produksi: {_escape_md(_format_rupiah(ringkasan['total_biaya_produksi_rp']))}*",
        f"└ *HPP per pouch: {_escape_md(_format_rupiah(ringkasan['estimasi_hpp_per_pouch_rp']))}*",
    ]

    if minyak.get("penghematan_liter", 0) > 0:
        hemat_l = _format_angka(minyak["penghematan_liter"])
        hemat_rp = _format_rupiah(minyak["penghematan_biaya_rp"])
        lines += [
            "",
            f"🛢️ _Minyak lebih hemat {_escape_md(hemat_l)} L "
            f"\\({_escape_md(hemat_rp)}\\) dibanding hitungan rata\\-rata_",
        ]

    if data.get("is_extrapolation"):
        lines += [
            "",
            "━━━━━━━━━━━━━━━━━━━━",
            "⚠️ *Di luar data latih\\!*",
            f"_{_escape_md(data.get('warning') or 'Hasil ekstrapolasi, mohon dicek ulang.')}_",
        ]

    return "\n".join(lines)


def _format_response_message(data: dict, source: str = "text") -> str:
    """
    Format ExtractionResponse dict → string Markdown v2 siap kirim ke Telegram.

    Args:
        data  : dict dari JSON response API
        source: "text" atau "voice"
    """
    lines: list[str] = []

    # Header: transkripsi (hanya untuk voice)
    if source == "voice" and data.get("raw_transcript"):
        transcript = _escape_md(data["raw_transcript"])
        lines.append("🎙️ *Transkripsi:*")
        lines.append(f'_"{transcript}"_')
        lines.append("")

    # Daftar item
    items = data.get("items", [])
    if not items:
        lines.append("⚠️ Tidak ada item belanja yang terdeteksi\\.")
        lines.append("Pesan ini tidak dicatat\\. Contoh: _beli terigu 2 kilo 26 ribu_")
        return "\n".join(lines)

    lines.append("📦 *Daftar Belanja:*")
    for i, item in enumerate(items, 1):
        missing = item.get("missing_fields") or []
        nama = item["nama_bahan"]
        if "nama_bahan" in missing:
            nama = "❓ Nama bahan belum diisi"
        elif nama == "Lainnya" and item.get("raw_item_name"):
            nama = f"Lainnya ({item['raw_item_name']})"
        jumlah_asal = item["jumlah_asal"]
        satuan_asal = item["satuan_asal"]
        jumlah_baku = item["jumlah_baku"]
        satuan_baku = item["satuan_baku"]
        harga = item["total_harga_rp"]

        jumlah_str = f"{jumlah_asal:g} {satuan_asal}".strip()
        if satuan_asal.lower() != satuan_baku.lower():
            jumlah_str += f" ➜ {jumlah_baku:g} {satuan_baku}"

        lines.append(f"\n*{i}\\. {_escape_md(nama)}*")
        if "jumlah" in missing:
            lines.append("   ├ Jumlah: ❓ *belum diisi*")
        else:
            lines.append(f"   ├ Jumlah: {_escape_md(jumlah_str)}")
        if harga > 0:
            lines.append(f"   └ Harga: {_escape_md(_format_rupiah(harga))}")
        else:
            lines.append("   └ Harga: ❓ *belum diisi*")

        if item.get("is_price_anomaly") and item.get("anomaly_reason"):
            lines.append(f"   ⚠️ _{_escape_md(item['anomaly_reason'])}_")

    total = data.get("total_pengeluaran_rp", 0)
    lines.append("")
    lines.append(f"💰 *Total Pengeluaran: {_escape_md(_format_rupiah(total))}*")

    latency = data.get("latency_ms", 0)
    if source == "voice":
        stt_ms = data.get("stt_latency_ms") or 0
        lines.append(f"⏱ _Diproses dalam {_escape_md(f'{latency/1000:.1f}')}s \\(STT: {stt_ms}ms\\)_")
    else:
        lines.append(f"⏱ _Diproses dalam {_escape_md(f'{latency/1000:.1f}')}s_")

    if data.get("has_anomaly"):
        lines.append("")
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("⚠️ *PERINGATAN ANOMALI HARGA\\!*")
        lines.append(
            "_Harga satu atau lebih item menyimpang \\>15% dari acuan\\. "
            "Mohon cek kembali sebelum menyimpan\\._"
        )

    if not _is_complete(data):
        lines.append("")
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("❓ *ADA DATA YANG BELUM DIISI*")
        lines.append(
            "_Belum bisa disimpan\\. Kirim ulang pesannya lengkap dengan "
            "nama bahan, jumlah, dan harga ya Bu\\._"
        )

    return "\n".join(lines)


def _is_complete(data: dict) -> bool:
    """True if the extraction can be saved (has items and nothing is missing)."""
    if not data.get("items"):
        return False
    if "is_complete" in data:
        return bool(data["is_complete"])
    return all(not item.get("missing_fields") for item in data["items"])


def _escape_md(text: str) -> str:
    """Escape Telegram MarkdownV2 reserved characters."""
    special = r"\_*[]()~`>#+-=|{}.!"
    return "".join(f"\\{c}" if c in special else c for c in str(text))


async def _safe_delete(msg) -> None:
    """Delete a Telegram message silently if it no longer exists."""
    try:
        await msg.delete()
    except Exception:
        pass


def _build_confirm_keyboard(
    has_anomaly: bool = False, can_save: bool = True
) -> InlineKeyboardMarkup:
    """Build [Save] [Cancel] inline keyboard; only [Cancel] when data is incomplete."""
    cancel_btn = InlineKeyboardButton("❌ Batal", callback_data="action:cancel")
    if not can_save:
        return InlineKeyboardMarkup([[cancel_btn]])
    save_label = "✅ Simpan Tetap" if has_anomaly else "✅ Simpan"
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(save_label, callback_data="action:save"),
            cancel_btn,
        ]
    ])


async def _call_extract_text(text: str) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{settings.ai_api_base_url}/api/v1/extract-text",
            json={"text": text},
        )
        resp.raise_for_status()
        return resp.json()


async def _call_predict(jumlah_pouch: int) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{settings.ai_api_base_url}/api/v1/predict",
            json={"jumlah_pouch": jumlah_pouch},
        )
        resp.raise_for_status()
        return resp.json()


async def _call_extract_voice(audio_bytes: bytes, filename: str) -> dict:
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            f"{settings.ai_api_base_url}/api/v1/extract-voice",
            files={"file": (filename, audio_bytes, "audio/ogg")},
        )
        resp.raise_for_status()
        return resp.json()


def _backend_enabled() -> bool:
    """True if purchases go to the backend (Express) instead of local storage."""
    return bool(settings.backend_api_url and settings.telegram_bot_api_key)


def _to_backend_item(item: dict) -> dict:
    """Map one extracted item to the backend contract (same rules as app/services/backend_adapter.py)."""
    if item.get("is_known_ingredient"):
        nama, jumlah, satuan = item["nama_bahan"], item["jumlah_baku"], item["satuan_baku"]
    else:
        nama, jumlah, satuan = item["raw_item_name"], item["jumlah_asal"], item["satuan_asal"]
    return {
        "nama_bahan": nama,
        "jumlah": round(jumlah, 4),
        "satuan": (satuan or "").strip() or "unit",
        "harga_satuan": round(item["total_harga_rp"] / jumlah, 4),
    }


def _build_purchase_request(update: Update, data: dict, source: str, text: str) -> dict:
    """Prepare the backend request now, so Simpan sends exactly what the preview shows."""
    msg = update.message
    is_voice = source == "voice"
    body = {
        "sumber_input": "telegram",
        "metode_input": "suara" if is_voice else "teks",
        "input_asli": text,
        "telegram_user_id": str(update.effective_user.id),
        "items": [_to_backend_item(item) for item in data["items"]],
    }
    if is_voice:
        body["transkrip"] = text
    # Key dari pesan asli: tekan Simpan ulang setelah timeout tidak mencatat dua kali
    return {"idempotency_key": f"tg-{msg.chat_id}-{msg.message_id}", "body": body}


async def _post_purchase(request: dict) -> dict:
    """POST /pembelian/draft: backend validates and saves the confirmed purchase."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{settings.backend_api_url.rstrip('/')}/pembelian/draft",
            headers={
                "X-Bot-Key": settings.telegram_bot_api_key,
                "Idempotency-Key": request["idempotency_key"],
            },
            json=request["body"],
        )
        resp.raise_for_status()
        return resp.json()["data"]


def _format_saved_purchase(data: dict) -> str:
    """Format backend response {draft, pembelian, idempotent_replayed} → MarkdownV2."""
    pembelian = data.get("pembelian") or {}
    draft = data.get("draft") or {}
    lines: list[str] = []

    if draft.get("transkrip"):
        lines += ["🎙️ *Transkripsi:*", f'_"{_escape_md(draft["transkrip"])}"_', ""]

    lines.append("✅ *Belanja berhasil dicatat\\!*")
    for item in pembelian.get("items", []):
        satuan = item.get("simbol_satuan") or item.get("nama_satuan") or item.get("satuan_input") or ""
        jumlah = f"{_format_angka(item.get('jumlah') or 0)} {satuan}".strip()
        lines.append(
            f"• {_escape_md(item.get('nama_bahan') or '-')}: {_escape_md(jumlah)} "
            f"\\({_escape_md(_format_rupiah(item.get('subtotal') or 0))}\\)"
        )

    lines += ["", f"💰 *Total: {_escape_md(_format_rupiah(pembelian.get('total_pembelian') or 0))}*"]
    if data.get("idempotent_replayed"):
        lines += ["", "_Pesan ini sudah pernah dicatat, tidak disimpan dua kali\\._"]
    return "\n".join(lines)


def _format_http_error(exc: httpx.HTTPStatusError, what: str) -> str:
    """Turn an AI/backend error response into a MarkdownV2 message for Bu Eka."""
    body: dict = {}
    try:
        body = exc.response.json()
    except Exception:
        pass
    status = exc.response.status_code

    if status in (401, 403):
        logger.error("Backend menolak kredensial bot (%d): %s", status, body.get("message"))
        return (
            "❌ Bot belum diizinkan menyimpan ke sistem\\.\n"
            "_Hubungi admin untuk cek TELEGRAM\\_BOT\\_API\\_KEY\\._"
        )

    if status == 422 and isinstance(body.get("errors"), list):
        lines = ["❓ *Belanja belum bisa dicatat:*"]
        lines += [f"• {_escape_md(e.get('message', ''))}" for e in body["errors"]]
        lines += ["", "_Kirim ulang dengan nama bahan, jumlah, satuan, dan harga yang jelas ya Bu\\._"]
        return "\n".join(lines)

    detail = body.get("message") or body.get("detail") or str(exc)
    return (
        f"❌ Gagal memproses {what}\\.\n"
        f"_{_escape_md(str(detail))}_\n\n"
        f"Coba kirim ulang ya Bu\\!"
    )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    name = update.effective_user.first_name or "Bu"
    await update.message.reply_text(
        f"Halo {name}\\! 👋 Selamat datang di *Dapoer Cia Bot* 🍪\n\n"
        "Bot ini membantu Bu Eka mencatat pengeluaran belanja bahan kue "
        "secara otomatis\\.\n\n"
        "Caranya gampang banget:\n"
        "🎙️ Kirim *voice note* catatan belanja, atau\n"
        "⌨️ Ketik langsung pesannya\n\n"
        "Contoh: _\"Beli terigu 2 kilo 26 ribu\"_\n\n"
        "Mau tahu butuh bahan apa aja buat produksi? "
        "Ketik /prediksi diikuti jumlah pouch, contoh: `/prediksi 30`\n\n"
        "Ketik /help untuk panduan lengkap\\.",
        parse_mode=ParseMode.MARKDOWN_V2,
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command."""
    await update.message.reply_text(
        "📖 *Panduan Dapoer Cia Bot*\n\n"
        "*Cara Kirim Belanja:*\n"
        "1\\. Rekam voice note \\(2\\-60 detik\\)\n"
        "2\\. Atau ketik langsung pesannya\n\n"
        "*Contoh kalimat yang bisa dikenali:*\n"
        "• _\"Beli terigu segitiga biru 2 kilo 26 ribu\"_\n"
        "• _\"Minyak bimoli 2 liter 48 ribu, sama telur sekilo 30 ribu\"_\n"
        "• _\"Gula halus setengah kilo eh maaf seperempat kilo aja 8 ribu\"_\n\n"
        "*Merek yang dikenali:*\n"
        "Segitiga Biru, Bogasari, Bimoli, Blue Band, Palmia, Claris, "
        "Koepoe\\-Koepoe, Dolphin, dan banyak lagi\\.\n\n"
        "*Setelah dikirim:*\n"
        "Cek dulu hasil bacaannya, lalu:\n"
        "✅ *Simpan*: belanja dicatat ke sistem\n"
        "❌ *Batal*: tidak ada yang dicatat\n"
        "❓ Kalau datanya belum lengkap, bot minta kirim ulang\n\n"
        "*Estimasi Bahan Produksi:*\n"
        "Ketik `/prediksi <jumlah pouch>`, contoh `/prediksi 30`\\.\n"
        "Bot akan hitung kebutuhan 10 bahan, total biaya, dan HPP per pouch\\.",
        parse_mode=ParseMode.MARKDOWN_V2,
    )


async def cmd_prediksi(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /prediksi <jumlah_pouch>: estimasi kebutuhan bahan via /api/v1/predict."""
    pouch = _parse_pouch_arg(context.args or [])

    if pouch is None:
        await update.message.reply_text(
            "🧮 *Estimasi Bahan Produksi*\n\n"
            "Ketik jumlah pouch yang mau dibuat setelah perintahnya ya Bu\\.\n"
            "Contoh: `/prediksi 30`",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    if not PREDICT_MIN_POUCH <= pouch <= PREDICT_MAX_POUCH:
        await update.message.reply_text(
            f"⚠️ Jumlah pouch harus antara *{PREDICT_MIN_POUCH}* "
            f"sampai *{PREDICT_MAX_POUCH}* ya Bu\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    loading_msg = await update.message.reply_text(
        "🔄 Lagi hitung kebutuhan bahan\\.\\.\\. sebentar ya\\!",
        parse_mode=ParseMode.MARKDOWN_V2,
    )

    try:
        data = await _call_predict(pouch)
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            _format_predict_message(data),
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        logger.info(
            "Prediksi %d pouch oleh user %s",
            pouch,
            update.effective_user.username,
        )

    except httpx.HTTPStatusError as exc:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            f"❌ Gagal menghitung estimasi\\.\n_{_escape_md(str(exc))}_",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except httpx.TimeoutException:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "⏱️ Server AI terlalu lama merespons \\(timeout\\)\\.\n"
            "Silakan coba lagi ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except httpx.RequestError:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "❌ Tidak bisa terhubung ke server AI\\.\n"
            "Pastikan server sudah berjalan, lalu coba lagi\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except Exception:
        logger.exception("Error saat cmd_prediksi")
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "❌ Terjadi kesalahan tidak terduga\\. Coba lagi ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Validate voice duration, download audio, call /extract-voice, and prompt confirmation."""
    voice = update.message.voice
    duration = voice.duration

    if duration < VOICE_MIN_DURATION_SEC:
        await update.message.reply_text(
            f"⏱ Voice note terlalu pendek \\({duration}s\\)\\.\n"
            f"Minimal *{VOICE_MIN_DURATION_SEC} detik* ya Bu\\. "
            f"Coba rekam ulang dengan lebih jelas\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    if duration > VOICE_MAX_DURATION_SEC:
        await update.message.reply_text(
            f"⏱ Voice note terlalu panjang \\({duration}s\\)\\.\n"
            f"Maksimal *{VOICE_MAX_DURATION_SEC} detik* per pesan\\. "
            f"Mohon pisah jadi beberapa voice note ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    loading_msg = await update.message.reply_text(
        "🔄 Lagi proses voice note Bu\\.\\.\\. sebentar ya\\!",
        parse_mode=ParseMode.MARKDOWN_V2,
    )

    try:
        tg_file = await context.bot.get_file(voice.file_id)
        audio_bytes = await tg_file.download_as_bytearray()
        logger.info(
            "Voice note downloaded: %d bytes, duration %ds (user: %s)",
            len(audio_bytes),
            duration,
            update.effective_user.username,
        )

        data = await _call_extract_voice(bytes(audio_bytes), "voice_note.ogg")
        await _safe_delete(loading_msg)
        await _send_extraction_result(update, context, data, source="voice")

    except httpx.HTTPStatusError as exc:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            _format_http_error(exc, "voice note"),
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except httpx.TimeoutException:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "⏱️ Proses voice note timeout\\.\n"
            "Jika ini pertama kali, server mungkin baru selesai mengunduh model Whisper\\. "
            "Silakan coba kirim ulang ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except httpx.RequestError:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "❌ Tidak bisa terhubung ke server\\.\n"
            "Pastikan server sudah berjalan, lalu coba lagi\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except Exception as exc:
        logger.exception("Error saat handle_voice")
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "❌ Terjadi kesalahan tidak terduga\\. Coba lagi ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send text message to /extract-text and prompt confirmation."""
    text = update.message.text.strip()
    if not text:
        return

    loading_msg = await update.message.reply_text(
        "🔄 Lagi proses pesannya Bu\\.\\.\\. sebentar ya\\!",
        parse_mode=ParseMode.MARKDOWN_V2,
    )

    try:
        data = await _call_extract_text(text)
        await _safe_delete(loading_msg)
        await _send_extraction_result(update, context, data, source="text", text=text)

    except httpx.HTTPStatusError as exc:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            _format_http_error(exc, "pesan"),
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except httpx.TimeoutException:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "⏱️ Server terlalu lama merespons \\(timeout\\)\\.\n"
            "Silakan coba kirim ulang ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except httpx.RequestError:
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "❌ Tidak bisa terhubung ke server\\.\n"
            "Pastikan server sudah berjalan, lalu coba lagi\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
    except Exception:
        logger.exception("Error handling text message")
        await _safe_delete(loading_msg)
        await update.message.reply_text(
            "❌ Terjadi kesalahan tidak terduga\\. Coba lagi ya Bu\\!",
            parse_mode=ParseMode.MARKDOWN_V2,
        )


async def _send_extraction_result(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    data: dict,
    source: str,
    text: str = "",
) -> None:
    """Format extraction result, store pending draft, and send with confirm buttons."""
    message_text = _format_response_message(data, source=source)

    # Bukan catatan belanja: tolak tanpa tombol dan tanpa draft
    if not data.get("items"):
        context.user_data.pop(PENDING_KEY, None)
        context.user_data.pop(PENDING_MSG_ID_KEY, None)
        await update.message.reply_text(message_text, parse_mode=ParseMode.MARKDOWN_V2)
        return

    pending = dict(data)
    if _backend_enabled() and _is_complete(data):
        pending["backend_request"] = _build_purchase_request(
            update, data, source, text or data.get("raw_transcript") or data.get("input_text") or ""
        )
    context.user_data[PENDING_KEY] = pending

    has_anomaly = data.get("has_anomaly", False)
    keyboard = _build_confirm_keyboard(has_anomaly=has_anomaly, can_save=_is_complete(data))

    sent_msg = await update.message.reply_text(
        message_text,
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=keyboard,
    )
    context.user_data[PENDING_MSG_ID_KEY] = sent_msg.message_id


async def _save_to_backend(query, context: ContextTypes.DEFAULT_TYPE, pending: dict) -> None:
    """Send the confirmed purchase to the backend; keep the buttons only if a retry can help."""
    retry = False
    try:
        data = await _post_purchase(pending["backend_request"])
        if data.get("pembelian"):
            text = _format_saved_purchase(data)
        else:
            logger.error("Backend membalas draft tanpa pembelian: %s", data.get("draft"))
            text = (
                "❌ Belanja *belum tercatat*\\.\n"
                "_Kirim ulang pesannya ya Bu\\. Kalau masih gagal, hubungi admin\\._"
            )
    except httpx.HTTPStatusError as exc:
        retry = exc.response.status_code >= 500 or exc.response.status_code == 429
        text = "⏱️ Server sedang bermasalah\\." if retry else _format_http_error(exc, "belanja")
    except httpx.RequestError:
        # Termasuk timeout: mungkin sudah tersimpan, tapi idempotency key membuat ulang tetap aman
        retry = True
        text = "⏱️ Server belum merespons\\."
    except Exception:
        logger.exception("Gagal menyimpan ke backend")
        retry = True
        text = "❌ Terjadi kesalahan tidak terduga\\."

    if retry:
        text += "\n\nTekan *Simpan* lagi ya Bu, tidak akan tercatat dua kali\\."
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Simpan lagi", callback_data="action:save")]])
    else:
        keyboard = None
        context.user_data[DONE_MSG_ID_KEY] = query.message.message_id
        context.user_data.pop(PENDING_KEY, None)
        context.user_data.pop(PENDING_MSG_ID_KEY, None)

    try:
        await query.edit_message_text(text, parse_mode=ParseMode.MARKDOWN_V2, reply_markup=keyboard)
    except BadRequest as exc:
        # Telegram menolak edit kalau isi pesannya sama persis (gagal dua kali berturut-turut)
        if "not modified" not in str(exc).lower():
            raise


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle inline keyboard confirmation (save or cancel)."""
    query = update.callback_query
    await query.answer()

    action = query.data
    pending = context.user_data.get(PENDING_KEY)
    msg_id = query.message.message_id

    if msg_id == context.user_data.get(DONE_MSG_ID_KEY):
        return

    # Tombol di pesan lama tidak boleh menyimpan/membatalkan belanja yang lebih baru
    if pending and msg_id != context.user_data.get(PENDING_MSG_ID_KEY):
        await query.edit_message_text(
            "⚠️ Catatan ini sudah diganti pesan yang lebih baru\\.\n"
            "Kirim ulang kalau belum tercatat ya Bu\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    if action == "action:save":
        if not pending:
            await query.edit_message_text(
                "⚠️ Data tidak ditemukan\\. Silakan kirim ulang\\.",
                parse_mode=ParseMode.MARKDOWN_V2,
            )
            return

        # Pengaman: data yang belum lengkap tidak boleh tersimpan
        if pending.get("is_complete") is False:
            await query.edit_message_text(
                "❓ Data belum lengkap, belum bisa disimpan\\.\n"
                "Kirim ulang dengan nama bahan, jumlah, dan harga ya Bu\\.",
                parse_mode=ParseMode.MARKDOWN_V2,
            )
            context.user_data.pop(PENDING_KEY, None)
            context.user_data.pop(PENDING_MSG_ID_KEY, None)
            return

        if pending.get("backend_request"):
            await _save_to_backend(query, context, pending)
            return

        context.user_data[DONE_MSG_ID_KEY] = msg_id
        try:
            save_transaction(pending)
            count = get_transaction_count()
            total = pending.get("total_pengeluaran_rp", 0)

            await query.edit_message_text(
                f"✅ *Data berhasil disimpan\\!*\n\n"
                f"💰 Total: {_escape_md(_format_rupiah(total))}\n"
                f"📊 Total transaksi tersimpan: {count}\n\n"
                f"_Terima kasih Bu Eka\\! 🙏_",
                parse_mode=ParseMode.MARKDOWN_V2,
            )
            logger.info(
                "Transaksi disimpan oleh user %s: Rp %d",
                update.effective_user.username,
                total,
            )
        except Exception as exc:
            logger.exception("Gagal menyimpan transaksi")
            await query.edit_message_text(
                f"❌ Gagal menyimpan\\: _{_escape_md(str(exc))}_\n"
                f"Coba lagi ya Bu\\!",
                parse_mode=ParseMode.MARKDOWN_V2,
            )
        finally:
            context.user_data.pop(PENDING_KEY, None)
            context.user_data.pop(PENDING_MSG_ID_KEY, None)

    elif action == "action:cancel":
        context.user_data[DONE_MSG_ID_KEY] = msg_id
        context.user_data.pop(PENDING_KEY, None)
        context.user_data.pop(PENDING_MSG_ID_KEY, None)

        await query.edit_message_text(
            "❌ *Pencatatan dibatalkan\\.*\n\n"
            "_Silakan kirim ulang voice note atau pesan teks "
            "jika ingin mencatat belanja baru\\._",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        logger.info(
            "Transaksi dibatalkan oleh user %s",
            update.effective_user.username,
        )


def main() -> None:
    """Initialize and run the Telegram bot in polling mode."""
    token = settings.telegram_bot_token
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN tidak ditemukan. "
            "Pastikan file .env berisi TELEGRAM_BOT_TOKEN yang valid."
        )

    logger.info("Memulai Dapoer Cia Bot (polling mode)...")
    logger.info("API URL: %s", settings.ai_api_base_url)
    logger.info(
        "Pencatatan pembelian: %s",
        settings.backend_api_url if _backend_enabled() else "lokal (BACKEND_API_URL/TELEGRAM_BOT_API_KEY kosong)",
    )

    app = Application.builder().token(token).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("prediksi", cmd_prediksi))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback, pattern="^action:"))

    logger.info("Bot siap! Tekan Ctrl+C untuk berhenti.")
    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
