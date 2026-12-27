"""Bot → konfirmasi Simpan/Batal → backend Express (POST /pembelian/draft) dengan X-Bot-Key."""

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


PREVIEW_ID = 42


def _item(**over) -> dict:
    return {
        "nama_bahan": "Tepung terigu", "raw_item_name": "terigu", "is_known_ingredient": True,
        "jumlah_asal": 2, "satuan_asal": "kg", "jumlah_baku": 2000, "satuan_baku": "gram",
        "total_harga_rp": 26000, "missing_fields": [], **over,
    }


def _extraction(*items, **over) -> dict:
    items = list(items) or [_item()]
    return {
        "items": items, "total_pengeluaran_rp": sum(i["total_harga_rp"] for i in items),
        "is_complete": all(not i["missing_fields"] for i in items), "latency_ms": 100, **over,
    }


def _query(action: str, message_id: int = PREVIEW_ID) -> MagicMock:
    update = MagicMock()
    update.callback_query.data = f"action:{action}"
    update.callback_query.message.message_id = message_id
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    return update


async def _send(ctx, extraction=None, text="beli terigu 2 kilo 26 ribu", preview_id=PREVIEW_ID):
    update = _make_update(text)
    update.message.reply_text.return_value.message_id = preview_id
    with patch.object(tb, "_call_extract_text", AsyncMock(return_value=extraction or _extraction())):
        await tb.handle_text(update, ctx)
    return update


async def _tap(ctx, action="save", message_id=PREVIEW_ID):
    update = _query(action, message_id)
    await tb.handle_callback(update, ctx)
    return update.callback_query.edit_message_text


def _ok(_request):
    return httpx.Response(201, json={"success": True, "data": SAVED})


def _buttons(call) -> list[str]:
    markup = call.kwargs.get("reply_markup")
    return [b.callback_data for row in markup.inline_keyboard for b in row] if markup else []


@pytest.mark.asyncio
async def test_text_shows_preview_and_saves_nothing_yet(backend_on):
    captured, ctx = [], _context()
    with _mock_client(_ok, captured):
        update = await _send(ctx)

    assert captured == []
    assert _buttons(update.message.reply_text.call_args) == ["action:save", "action:cancel"]


@pytest.mark.asyncio
async def test_save_posts_previewed_items(backend_on):
    captured, ctx = [], _context()
    with _mock_client(_ok, captured):
        await _send(ctx)
        edit = await _tap(ctx)

    req = captured[0]
    assert str(req.url) == f"{BACKEND}/pembelian/draft"
    assert req.headers["X-Bot-Key"] == BOT_KEY
    assert req.headers["Idempotency-Key"] == "tg-111-222"
    assert json.loads(req.content) == {
        "sumber_input": "telegram",
        "metode_input": "teks",
        "input_asli": "beli terigu 2 kilo 26 ribu",
        "telegram_user_id": "123456789",
        "items": [{"nama_bahan": "Tepung terigu", "jumlah": 2000, "satuan": "gram", "harga_satuan": 13}],
    }
    assert "berhasil dicatat" in edit.call_args[0][0]
    assert tb.PENDING_KEY not in ctx.user_data


@pytest.mark.asyncio
async def test_cancel_never_calls_backend(backend_on):
    captured, ctx = [], _context()
    with _mock_client(_ok, captured):
        await _send(ctx)
        edit = await _tap(ctx, "cancel")
        await _tap(ctx, "save")

    assert captured == []
    assert "dibatalkan" in edit.call_args[0][0]


@pytest.mark.asyncio
async def test_missing_price_cannot_be_saved(backend_on):
    captured, ctx = [], _context()
    egg = _item(nama_bahan="Telur", total_harga_rp=0, missing_fields=["harga"])
    with _mock_client(_ok, captured):
        update = await _send(ctx, _extraction(egg), "beli telur sekilo")
        await _tap(ctx)

    assert _buttons(update.message.reply_text.call_args) == ["action:cancel"]
    assert "Belum bisa disimpan" in update.message.reply_text.call_args[0][0]
    assert captured == []


@pytest.mark.asyncio
async def test_double_tap_saves_once_and_keeps_success_message(backend_on):
    captured, ctx = [], _context()
    with _mock_client(_ok, captured):
        await _send(ctx)
        await _tap(ctx)
        second = await _tap(ctx)

    assert len(captured) == 1
    second.assert_not_called()


@pytest.mark.asyncio
async def test_old_preview_does_not_touch_newer_purchase(backend_on):
    captured, ctx = [], _context()
    with _mock_client(_ok, captured):
        await _send(ctx, preview_id=41)
        await _send(ctx)
        await _tap(ctx, "cancel", message_id=41)
        await _tap(ctx, "save", message_id=41)
        assert captured == []
        await _tap(ctx)

    assert len(captured) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "503"])
async def test_failed_save_can_be_retried_with_same_key(backend_on, failure):
    captured, ctx = [], _context()

    def flaky(request):
        if len(captured) > 1:
            return _ok(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(503, json={"message": "down"})

    with _mock_client(flaky, captured):
        await _send(ctx)
        first = await _tap(ctx)
        second = await _tap(ctx)

    assert _buttons(first.call_args) == ["action:save"]
    assert "berhasil dicatat" in second.call_args[0][0]
    assert {r.headers["Idempotency-Key"] for r in captured} == {"tg-111-222"}


@pytest.mark.asyncio
async def test_draft_without_purchase_is_not_reported_as_saved(backend_on):
    ctx = _context()
    body = {"success": True, "data": {"draft": {"id": "d1", "status": "draft"}, "idempotent_replayed": True}}
    with _mock_client(lambda r: httpx.Response(200, json=body), []):
        await _send(ctx)
        edit = await _tap(ctx)

    assert "belum tercatat" in edit.call_args[0][0]


@pytest.mark.asyncio
async def test_save_422_shows_clarification(backend_on):
    ctx = _context()
    body = {"success": False, "errors": [{"message": 'Bahan baku "xyz" belum terdaftar atau ambigu.'}]}
    unknown = _item(nama_bahan="Lainnya", raw_item_name="xyz", is_known_ingredient=False)
    captured = []
    with _mock_client(lambda r: httpx.Response(422, json=body), captured):
        await _send(ctx, _extraction(unknown), "beli xyz 2 kg 26 ribu")
        edit = await _tap(ctx)

    item = json.loads(captured[0].content)["items"][0]
    assert (item["nama_bahan"], item["jumlah"], item["satuan"]) == ("xyz", 2, "kg")
    assert "belum bisa dicatat" in edit.call_args[0][0] and "xyz" in edit.call_args[0][0]
    assert _buttons(edit.call_args) == []


@pytest.mark.asyncio
async def test_save_401_hides_detail(backend_on):
    ctx = _context()
    with _mock_client(lambda r: httpx.Response(401, json={"message": "Invalid Telegram bot credentials"}), []):
        await _send(ctx)
        edit = await _tap(ctx)

    assert "belum diizinkan" in edit.call_args[0][0]


@pytest.mark.asyncio
async def test_voice_waits_for_save_then_posts_transcript(backend_on):
    captured, ctx = [], _context()
    update = _make_update()
    update.message.voice.duration = 5
    update.message.reply_text.return_value.message_id = PREVIEW_ID
    tg_file = MagicMock()
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"OggS-audio"))
    ctx.bot.get_file = AsyncMock(return_value=tg_file)
    extraction = _extraction(raw_transcript="beli terigu dua kilo dua enam ribu")

    with _mock_client(_ok, captured), patch.object(
        tb, "_call_extract_voice", AsyncMock(return_value=extraction)
    ):
        await tb.handle_voice(update, ctx)
        assert captured == []
        await _tap(ctx)

    body = json.loads(captured[0].content)
    assert body["metode_input"] == "suara"
    assert body["input_asli"] == body["transkrip"] == "beli terigu dua kilo dua enam ribu"


def test_item_mapping_matches_ai_service_adapter():
    from app.schemas.extraction import ExtractedItem
    from app.services.backend_adapter import to_backend_item

    for raw in (_item(), _item(is_known_ingredient=False, satuan_asal="")):
        expected = to_backend_item(ExtractedItem(**raw))
        assert tb._to_backend_item(raw) == {
            k: expected[k] for k in ("nama_bahan", "jumlah", "satuan", "harga_satuan")
        }


def test_replayed_message_is_flagged():
    text = tb._format_saved_purchase({**SAVED, "idempotent_replayed": True})
    assert "sudah pernah dicatat" in text


def test_backend_disabled_without_key():
    with patch.object(tb.settings, "backend_api_url", BACKEND), patch.object(
        tb.settings, "telegram_bot_api_key", ""
    ):
        assert tb._backend_enabled() is False
