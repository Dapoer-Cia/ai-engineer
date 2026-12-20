"""Bot → backend Express (POST /pembelian/draft[/voice]) dengan X-Bot-Key."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import bot.telegram_bot as tb

BACKEND = "https://backend.test/api/v1"
BOT_KEY = "test-bot-key"

SAVED = {
    "draft": {"id": "d1", "status": "confirmed", "transkrip": None},
    "pembelian": {
        "id": "p1",
        "total_pembelian": 60000,
        "items": [
            {"nama_bahan": "Tepung terigu", "jumlah": 5, "simbol_satuan": "kg", "subtotal": 60000}
        ],
    },
    "idempotent_replayed": False,
}


@pytest.fixture
def backend_on():
    with patch.object(tb.settings, "backend_api_url", BACKEND), patch.object(
        tb.settings, "telegram_bot_api_key", BOT_KEY
    ):
        yield


def _mock_client(handler, captured: list):
    """Patch httpx.AsyncClient so every request goes to `handler` and is captured."""
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        def record(request):
            captured.append(request)
            return handler(request)

        kwargs["transport"] = httpx.MockTransport(record)
        return real(*args, **kwargs)

    return patch.object(tb.httpx, "AsyncClient", side_effect=factory)


def _make_update(text: str = "Beli tepung terigu 5 kg harga 60.000") -> MagicMock:
    update = MagicMock()
    update.message.text = text
    update.message.chat_id = 111
    update.message.message_id = 222
    update.effective_user.id = 123456789
    update.effective_user.username = "bu_eka"
    loading = MagicMock()
    loading.delete = AsyncMock()
    update.message.reply_text = AsyncMock(return_value=loading)
    return update


def _context() -> MagicMock:
    ctx = MagicMock()
    ctx.user_data = {}
    return ctx


@pytest.mark.asyncio
async def test_text_purchase_posts_contract_and_reports_saved(backend_on):
    captured: list[httpx.Request] = []
    update = _make_update()
    with _mock_client(lambda r: httpx.Response(201, json={"success": True, "data": SAVED}), captured):
        await tb.handle_text(update, _context())

    req = captured[0]
    assert str(req.url) == f"{BACKEND}/pembelian/draft"
    assert req.headers["X-Bot-Key"] == BOT_KEY
    assert req.headers["Idempotency-Key"] == "tg-111-222"
    assert json.loads(req.content) == {
        "sumber_input": "telegram",
        "metode_input": "teks",
        "input_asli": "Beli tepung terigu 5 kg harga 60.000",
        "telegram_user_id": "123456789",
    }
    reply = update.message.reply_text.call_args[0][0]
    assert "berhasil dicatat" in reply
    assert "Tepung terigu" in reply and "Rp 60\\.000" in reply


@pytest.mark.asyncio
async def test_text_purchase_422_shows_clarification(backend_on):
    body = {
        "success": False,
        "message": "Data pembelian belum lengkap",
        "errors": [{"message": 'Bahan baku "xyz" belum terdaftar atau ambigu.'}],
    }
    update = _make_update("beli xyz 2 kg")
    with _mock_client(lambda r: httpx.Response(422, json=body), []):
        await tb.handle_text(update, _context())

    reply = update.message.reply_text.call_args[0][0]
    assert "belum bisa dicatat" in reply
    assert "xyz" in reply


@pytest.mark.asyncio
async def test_text_purchase_401_hides_detail(backend_on):
    update = _make_update()
    with _mock_client(
        lambda r: httpx.Response(401, json={"message": "Invalid Telegram bot credentials"}), []
    ):
        await tb.handle_text(update, _context())

    assert "belum diizinkan" in update.message.reply_text.call_args[0][0]


@pytest.mark.asyncio
async def test_voice_purchase_posts_binary_audio(backend_on):
    captured: list[httpx.Request] = []
    update = _make_update()
    update.message.voice.duration = 5
    ctx = _context()
    tg_file = MagicMock()
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"OggS-audio"))
    ctx.bot.get_file = AsyncMock(return_value=tg_file)
    saved = {**SAVED, "draft": {**SAVED["draft"], "transkrip": "beli terigu lima kilo"}}

    with _mock_client(lambda r: httpx.Response(201, json={"success": True, "data": saved}), captured):
        await tb.handle_voice(update, ctx)

    req = captured[0]
    assert req.url.path == "/api/v1/pembelian/draft/voice"
    assert req.url.params["sumber_input"] == "telegram"
    assert req.headers["Content-Type"] == "audio/ogg"
    assert req.headers["X-Bot-Key"] == BOT_KEY
    assert req.content == b"OggS-audio"
    reply = update.message.reply_text.call_args[0][0]
    assert "beli terigu lima kilo" in reply and "berhasil dicatat" in reply


def test_replayed_message_is_flagged():
    text = tb._format_saved_purchase({**SAVED, "idempotent_replayed": True})
    assert "sudah pernah dicatat" in text


def test_backend_disabled_without_key():
    with patch.object(tb.settings, "backend_api_url", BACKEND), patch.object(
        tb.settings, "telegram_bot_api_key", ""
    ):
        assert tb._backend_enabled() is False
