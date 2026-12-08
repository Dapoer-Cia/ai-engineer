"""U4: kalimat tidak lengkap ditandai 'belum diisi', kalimat non-belanja ditolak."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _mock_groq(mock_get_client, items):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    resp = MagicMock()
    resp.choices[0].message.content = json.dumps({"items": items})
    mock_client.chat.completions.create.return_value = resp


def _item(**overrides):
    base = {
        "raw_item_name": "gula",
        "nama_bahan": "Gula halus",
        "is_known_ingredient": True,
        "jumlah_asal": 2,
        "satuan_asal": "kilo",
        "total_harga_rp": 64000,
    }
    base.update(overrides)
    return base


@patch("app.services.extractor._get_groq_client")
def test_complete_item_has_no_missing_fields(mock_get_client):
    _mock_groq(mock_get_client, [_item()])
    data = client.post("/api/v1/extract-text", json={"text": "beli gula 2 kilo 64 ribu"}).json()
    assert data["status"] == "success"
    assert data["is_complete"] is True
    assert data["message"] is None
    assert data["items"][0]["missing_fields"] == []


@patch("app.services.extractor._get_groq_client")
def test_missing_price_flagged(mock_get_client):
    _mock_groq(mock_get_client, [_item(total_harga_rp=0)])
    data = client.post("/api/v1/extract-text", json={"text": "beli gula 2 kilo"}).json()
    assert data["status"] == "success"
    assert data["is_complete"] is False
    assert data["message"]
    assert data["items"][0]["missing_fields"] == ["harga"]
    assert data["items"][0]["is_price_anomaly"] is False


@patch("app.services.extractor._get_groq_client")
def test_missing_quantity_flagged_not_guessed(mock_get_client):
    _mock_groq(mock_get_client, [_item(raw_item_name="telur", nama_bahan="Telur",
                                       jumlah_asal=0, satuan_asal="", total_harga_rp=50000)])
    data = client.post("/api/v1/extract-text", json={"text": "beli telur harga 50 ribu"}).json()
    item = data["items"][0]
    assert item["missing_fields"] == ["jumlah"]
    assert item["jumlah_asal"] == 0
    assert data["is_complete"] is False


@patch("app.services.extractor._get_groq_client")
def test_missing_ingredient_name_flagged(mock_get_client):
    _mock_groq(mock_get_client, [_item(raw_item_name="", nama_bahan="Lainnya",
                                       is_known_ingredient=False, total_harga_rp=130000,
                                       jumlah_asal=10)])
    data = client.post("/api/v1/extract-text", json={"text": "10 kilo harga 130 ribu"}).json()
    assert data["items"][0]["missing_fields"] == ["nama_bahan"]
    assert data["is_complete"] is False


@patch("app.services.extractor._get_groq_client")
def test_negative_or_text_values_treated_as_missing(mock_get_client):
    _mock_groq(mock_get_client, [_item(jumlah_asal="abc", total_harga_rp=-5000)])
    resp = client.post("/api/v1/extract-text", json={"text": "beli gula"})
    assert resp.status_code == 200
    item = resp.json()["items"][0]
    assert item["total_harga_rp"] == 0
    assert set(item["missing_fields"]) == {"jumlah", "harga"}


@patch("app.services.extractor._get_groq_client")
def test_non_shopping_text_rejected(mock_get_client):
    _mock_groq(mock_get_client, [])
    data = client.post("/api/v1/extract-text", json={"text": "besok libur ya"}).json()
    assert data["status"] == "no_items"
    assert data["is_complete"] is False
    assert data["items"] == []
    assert "tidak terdeteksi" in data["message"]


@patch("app.services.extractor._get_groq_client")
def test_fully_empty_hallucinated_item_dropped(mock_get_client):
    _mock_groq(mock_get_client, [_item(raw_item_name="", nama_bahan="Lainnya",
                                       is_known_ingredient=False, jumlah_asal=0,
                                       satuan_asal="", total_harga_rp=0)])
    data = client.post("/api/v1/extract-text", json={"text": "halo bu"}).json()
    assert data["status"] == "no_items"
    assert data["items"] == []


# ---------- Bot ----------

def _bot_item(**overrides):
    base = {
        "nama_bahan": "Gula halus", "raw_item_name": "gula",
        "jumlah_asal": 2.0, "satuan_asal": "kilo",
        "jumlah_baku": 2000.0, "satuan_baku": "gram",
        "total_harga_rp": 0, "is_price_anomaly": False, "anomaly_reason": None,
        "missing_fields": ["harga"], "is_complete": False,
    }
    base.update(overrides)
    return base


def _make_update():
    update = MagicMock()
    update.message.reply_text = AsyncMock(return_value=MagicMock(message_id=7))
    return update


def test_bot_format_shows_belum_diisi():
    from bot.telegram_bot import _format_response_message
    data = {"items": [_bot_item()], "is_complete": False, "total_pengeluaran_rp": 0, "latency_ms": 100}
    text = _format_response_message(data, source="text")
    assert "belum diisi" in text.lower()
    assert "belum bisa disimpan" in text.lower()


@pytest.mark.asyncio
async def test_bot_incomplete_hides_save_button():
    from bot.telegram_bot import _send_extraction_result, PENDING_KEY
    update, context = _make_update(), MagicMock()
    context.user_data = {}
    data = {"items": [_bot_item()], "is_complete": False, "total_pengeluaran_rp": 0, "latency_ms": 100}

    await _send_extraction_result(update, context, data, source="text")

    keyboard = update.message.reply_text.call_args.kwargs["reply_markup"]
    callbacks = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert callbacks == ["action:cancel"]
    assert PENDING_KEY in context.user_data


@pytest.mark.asyncio
async def test_bot_non_shopping_no_buttons_no_draft():
    from bot.telegram_bot import _send_extraction_result, PENDING_KEY
    update, context = _make_update(), MagicMock()
    context.user_data = {}
    data = {"status": "no_items", "items": [], "is_complete": False, "total_pengeluaran_rp": 0}

    await _send_extraction_result(update, context, data, source="text")

    assert "reply_markup" not in update.message.reply_text.call_args.kwargs
    assert PENDING_KEY not in context.user_data


@pytest.mark.asyncio
async def test_bot_save_blocked_when_incomplete():
    from bot.telegram_bot import handle_callback, PENDING_KEY
    query = MagicMock()
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    query.data = "action:save"
    update = MagicMock()
    update.callback_query = query
    context = MagicMock()
    context.user_data = {PENDING_KEY: {"items": [_bot_item()], "is_complete": False}}

    with patch("bot.telegram_bot.save_transaction") as mock_save:
        await handle_callback(update, context)

    mock_save.assert_not_called()
    assert "belum lengkap" in query.edit_message_text.call_args[0][0].lower()
