"""Kontrak integrasi dengan backend Express (purchaseExtraction.interface.js)."""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)
URL = "/api/v1/backend/extract-purchase"


def _mock_groq(mock_get_client, items):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    resp = MagicMock()
    resp.choices[0].message.content = json.dumps({"items": items})
    mock_client.chat.completions.create.return_value = resp


def _item(**overrides):
    base = {
        "raw_item_name": "terigu segitiga biru",
        "nama_bahan": "Tepung terigu",
        "is_known_ingredient": True,
        "jumlah_asal": 2,
        "satuan_asal": "kilo",
        "total_harga_rp": 26000,
    }
    base.update(overrides)
    return base


def _assert_backend_contract(items):
    """Mirror of the backend zod schema (aiOutputItemSchema, min 1 item)."""
    assert len(items) >= 1
    for it in items:
        assert isinstance(it["nama_bahan"], str) and 1 <= len(it["nama_bahan"].strip()) <= 200
        assert it["jumlah"] > 0
        assert isinstance(it["satuan"], str) and 1 <= len(it["satuan"].strip()) <= 50
        assert it["harga_satuan"] >= 0


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    monkeypatch.setattr(settings, "ai_service_api_key", "")


@patch("app.services.extractor._get_groq_client")
def test_known_item_sent_in_standard_unit(mock_get_client):
    _mock_groq(mock_get_client, [_item()])
    r = client.post(URL, json={"text": "terigu segitiga biru 2 kilo 26 ribu"})
    assert r.status_code == 200
    items = r.json()["items"]
    _assert_backend_contract(items)
    it = items[0]
    assert it["nama_bahan"] == "Tepung terigu"
    assert it["jumlah"] == 2000
    assert it["satuan"] == "gram"
    assert it["harga_satuan"] == 13.0
    assert it["jumlah"] * it["harga_satuan"] == pytest.approx(26000)


@patch("app.services.extractor._get_groq_client")
def test_multi_item_total_preserved(mock_get_client):
    _mock_groq(mock_get_client, [
        _item(),
        _item(raw_item_name="minyak bimoli", nama_bahan="Minyak goreng",
              jumlah_asal=2, satuan_asal="liter", total_harga_rp=48000),
        _item(raw_item_name="telor", nama_bahan="Telur",
              jumlah_asal=1, satuan_asal="kilo", total_harga_rp=29000),
    ])
    items = client.post(URL, json={"text": "x"}).json()["items"]
    _assert_backend_contract(items)
    assert [i["satuan"] for i in items] == ["gram", "liter", "butir"]
    total = sum(i["jumlah"] * i["harga_satuan"] for i in items)
    assert total == pytest.approx(26000 + 48000 + 29000, abs=1)


@patch("app.services.extractor._get_groq_client")
def test_unknown_item_uses_raw_name_and_unit(mock_get_client):
    _mock_groq(mock_get_client, [_item(raw_item_name="cokelat batang", nama_bahan="Lainnya",
                                       is_known_ingredient=False, jumlah_asal=3,
                                       satuan_asal="batang", total_harga_rp=45000)])
    items = client.post(URL, json={"text": "x"}).json()["items"]
    _assert_backend_contract(items)
    assert items[0]["nama_bahan"] == "cokelat batang"
    assert items[0]["satuan"] == "batang"
    assert items[0]["harga_satuan"] == 15000


@patch("app.services.extractor._get_groq_client")
def test_unknown_item_without_unit_gets_placeholder(mock_get_client):
    _mock_groq(mock_get_client, [_item(raw_item_name="keju", nama_bahan="Lainnya",
                                       is_known_ingredient=False, jumlah_asal=2,
                                       satuan_asal="", total_harga_rp=40000)])
    items = client.post(URL, json={"text": "x"}).json()["items"]
    _assert_backend_contract(items)
    assert items[0]["satuan"] == "unit"


@patch("app.services.extractor._get_groq_client")
def test_missing_price_passes_with_zero_and_flag(mock_get_client):
    _mock_groq(mock_get_client, [_item(total_harga_rp=0)])
    r = client.post(URL, json={"text": "terigu 2 kilo"})
    assert r.status_code == 200
    body = r.json()
    _assert_backend_contract(body["items"])
    assert body["items"][0]["harga_satuan"] == 0
    assert body["items"][0]["missing_fields"] == ["harga"]
    assert body["is_complete"] is False


@patch("app.services.extractor._get_groq_client")
def test_missing_quantity_rejected_422(mock_get_client):
    _mock_groq(mock_get_client, [_item(jumlah_asal=0, satuan_asal="")])
    r = client.post(URL, json={"text": "beli terigu 26 ribu"})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["status"] == "incomplete"
    assert detail["message"]
    assert "jumlah" in detail["items"][0]["missing_fields"]


@patch("app.services.extractor._get_groq_client")
def test_missing_name_rejected_422(mock_get_client):
    _mock_groq(mock_get_client, [_item(raw_item_name="", nama_bahan="Lainnya",
                                       is_known_ingredient=False)])
    r = client.post(URL, json={"text": "10 kilo harga 130 ribu"})
    assert r.status_code == 422
    assert "nama_bahan" in r.json()["detail"]["items"][0]["missing_fields"]


@patch("app.services.extractor._get_groq_client")
def test_non_shopping_text_rejected_422(mock_get_client):
    _mock_groq(mock_get_client, [])
    r = client.post(URL, json={"text": "besok libur ya"})
    assert r.status_code == 422
    assert r.json()["detail"]["status"] == "no_items"


@patch("app.services.extractor._get_groq_client")
def test_api_key_enforced_when_configured(mock_get_client, monkeypatch):
    monkeypatch.setattr(settings, "ai_service_api_key", "rahasia-dapoer-cia-123")
    _mock_groq(mock_get_client, [_item()])
    assert client.post(URL, json={"text": "x"}).status_code == 401
    assert client.post(URL, json={"text": "x"}, headers={"X-API-Key": "salah"}).status_code == 401
    ok = client.post(URL, json={"text": "x"}, headers={"X-API-Key": "rahasia-dapoer-cia-123"})
    assert ok.status_code == 200


@patch("app.main.transcribe_audio")
def test_transcribe_endpoint_returns_transcript(mock_transcribe):
    mock_transcribe.return_value = ("terigu dua kilo dua puluh enam ribu", 3.2, 850)
    r = client.post(
        "/api/v1/backend/transcribe",
        files={"file": ("voice.ogg", b"fake-audio", "audio/ogg")},
    )
    assert r.status_code == 200
    assert r.json() == {
        "transcript": "terigu dua kilo dua puluh enam ribu",
        "audio_duration_sec": 3.2,
        "stt_latency_ms": 850,
    }


@patch("app.main.transcribe_audio")
def test_transcribe_empty_transcript_422(mock_transcribe):
    mock_transcribe.return_value = ("", 2.0, 400)
    r = client.post(
        "/api/v1/backend/transcribe",
        files={"file": ("voice.ogg", b"fake-audio", "audio/ogg")},
    )
    assert r.status_code == 422
