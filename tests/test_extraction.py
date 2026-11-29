"""Unit and regression tests for text extraction, unit conversion, and price guardrails."""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.extractor import check_price_anomaly, convert_unit

client = TestClient(app)

def _make_groq_response(items: list[dict]) -> MagicMock:
    """
    Membuat mock object yang meniru struktur response Groq SDK:
      response.choices[0].message.content = JSON string
    """
    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps({"items": items})
    return mock_response

class TestUnitConversion:
    """T-05: Verifikasi seluruh kamus konversi deterministik Python."""

    def test_terigu_kg_to_gram(self):
        jumlah_baku, satuan_baku = convert_unit("Tepung terigu", 2.0, "kg")
        assert jumlah_baku == 2000.0
        assert satuan_baku == "gram"

    def test_terigu_kilo_to_gram(self):
        jumlah_baku, satuan_baku = convert_unit("Tepung terigu", 1.0, "kilo")
        assert jumlah_baku == 1000.0
        assert satuan_baku == "gram"

    def test_terigu_ons_to_gram(self):
        jumlah_baku, satuan_baku = convert_unit("Tepung terigu", 5.0, "ons")
        assert jumlah_baku == 500.0
        assert satuan_baku == "gram"

    def test_telur_kg_to_butir_bugfix(self):
        """BUG-FIX CHECK: 1 kg telur = 16 butir."""
        jumlah_baku, satuan_baku = convert_unit("Telur", 1.0, "kg")
        assert jumlah_baku == 16.0
        assert satuan_baku == "butir"

    def test_telur_butir_passthrough(self):
        jumlah_baku, satuan_baku = convert_unit("Telur", 5.0, "butir")
        assert jumlah_baku == 5.0
        assert satuan_baku == "butir"

    def test_packaging_pak_to_pouch_bugfix(self):
        """BUG-FIX CHECK: 1 pak = 10 pouch (bukan 1!)."""
        jumlah_baku, satuan_baku = convert_unit("Packaging pouch", 10.0, "pak")
        assert jumlah_baku == 100.0
        assert satuan_baku == "pouch"

    def test_packaging_pack_to_pouch(self):
        jumlah_baku, satuan_baku = convert_unit("Packaging pouch", 5.0, "pack")
        assert jumlah_baku == 50.0
        assert satuan_baku == "pouch"

    def test_blueband_bungkus_to_gram(self):
        """1 bungkus Blue Band = 200 gr."""
        jumlah_baku, satuan_baku = convert_unit("Blue Band", 2.0, "bungkus")
        assert jumlah_baku == 400.0
        assert satuan_baku == "gram"

    def test_vanili_botol_to_gram(self):
        """1 botol vanili = 20 gr."""
        jumlah_baku, satuan_baku = convert_unit("Vanili", 1.0, "botol")
        assert jumlah_baku == 20.0
        assert satuan_baku == "gram"

    def test_bakingpowder_botol_to_gram(self):
        """1 botol baking powder = 45 gr."""
        jumlah_baku, satuan_baku = convert_unit("Baking powder", 1.0, "botol")
        assert jumlah_baku == 45.0
        assert satuan_baku == "gram"

    def test_minyak_liter_passthrough(self):
        jumlah_baku, satuan_baku = convert_unit("Minyak goreng", 2.0, "liter")
        assert jumlah_baku == 2.0
        assert satuan_baku == "liter"

    def test_minyak_jerigen_to_liter(self):
        """1 jerigen = 5 liter."""
        jumlah_baku, satuan_baku = convert_unit("Minyak goreng", 2.0, "jerigen")
        assert jumlah_baku == 10.0
        assert satuan_baku == "liter"

    def test_gula_halfkg_to_gram(self):
        jumlah_baku, satuan_baku = convert_unit("Gula halus", 0.5, "kg")
        assert jumlah_baku == 500.0
        assert satuan_baku == "gram"

    def test_garam_sdt_passthrough(self):
        jumlah_baku, satuan_baku = convert_unit("Garam", 2.0, "sdt")
        assert jumlah_baku == 2.0
        assert satuan_baku == "sdt"

class TestPriceGuardrail:
    """Unit test check_price_anomaly tanpa HTTP."""

    def test_terigu_normal_price(self):
        """Terigu 2kg @ Rp26.000 = Rp13/gram = acuan → no anomaly."""
        result = check_price_anomaly("Tepung terigu", 2000.0, 26000)
        assert result["is_price_anomaly"] is False
        assert result["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

    def test_terigu_anomaly_plus_900_pct(self):
        """
        T-04 math verification:
        Rp260.000 / 2000gr = Rp130/gr
        acuan = Rp13/gr
        deviasi = (130-13)/13 * 100 = +900%
        """
        result = check_price_anomaly("Tepung terigu", 2000.0, 260000)
        assert result["is_price_anomaly"] is True
        assert result["deviasi_harga_persen"] == pytest.approx(900.0, abs=0.1)
        assert result["anomaly_reason"] is not None
        assert "menyimpang" in result["anomaly_reason"]

    def test_harga_zero_no_anomaly(self):
        """Harga 0 → tidak bisa dihitung → no anomaly."""
        result = check_price_anomaly("Tepung terigu", 2000.0, 0)
        assert result["is_price_anomaly"] is False
        assert result["deviasi_harga_persen"] is None

    def test_bahan_lainnya_no_reference(self):
        """Bahan 'Lainnya' tidak ada harga acuan → no anomaly."""
        result = check_price_anomaly("Lainnya", 100.0, 50000)
        assert result["is_price_anomaly"] is False
        assert result["harga_acuan_rp"] is None

    def test_telur_normal_price(self):
        """Telur 16 butir @ Rp30.000 = Rp1875/butir = acuan."""
        result = check_price_anomaly("Telur", 16.0, 30000)
        assert result["is_price_anomaly"] is False
        assert result["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

    def test_packaging_normal_price(self):
        """100 pouch @ Rp280.000 = Rp2800/pouch = acuan."""
        result = check_price_anomaly("Packaging pouch", 100.0, 280000)
        assert result["is_price_anomaly"] is False
        assert result["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

    def test_within_15pct_no_anomaly(self):
        """14% deviasi → masih dalam batas, tidak anomaly."""
        # Acuan terigu = Rp13/gr. +14% = Rp14.82/gr
        # 2000gr * 14.82 = 29640
        result = check_price_anomaly("Tepung terigu", 2000.0, 29640)
        assert result["is_price_anomaly"] is False

    def test_exactly_15pct_no_anomaly(self):
        """Tepat 15% → masih aman (threshold adalah LEBIH DARI 15%)."""
        # 2000gr * 13 * 1.15 = 29900
        result = check_price_anomaly("Tepung terigu", 2000.0, 29900)
        assert result["is_price_anomaly"] is False

    def test_above_15pct_anomaly(self):
        """16% deviasi → melewati batas, anomaly."""
        # 2000gr * 13 * 1.16 = 30160
        result = check_price_anomaly("Tepung terigu", 2000.0, 30160)
        assert result["is_price_anomaly"] is True

@patch("app.services.extractor._get_groq_client")
def test_t01_single_item_standard(mock_get_client):
    """
    Input : "terigu segitiga biru 2 kilo 26 ribu"
    LLM   : Tepung terigu, 2.0 kilo, 26000
    Python: 2.0 kg → 2000 gr; harga 13/gr → no anomaly
    """
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_client.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "terigu segitiga biru",
            "nama_bahan": "Tepung terigu",
            "is_known_ingredient": True,
            "jumlah_asal": 2.0,
            "satuan_asal": "kilo",
            "total_harga_rp": 26000,
        }
    ])

    response = client.post("/api/v1/extract-text", json={"text": "terigu segitiga biru 2 kilo 26 ribu"})
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "success"
    assert data["has_anomaly"] is False
    assert data["total_pengeluaran_rp"] == 26000
    assert len(data["items"]) == 1

    item = data["items"][0]
    assert item["nama_bahan"] == "Tepung terigu"
    assert item["jumlah_baku"] == pytest.approx(2000.0)
    assert item["satuan_baku"] == "gram"
    assert item["total_harga_rp"] == 26000
    assert item["is_price_anomaly"] is False
    assert item["harga_per_satuan_baku_rp"] == pytest.approx(13.0, abs=0.01)
    assert item["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

@patch("app.services.extractor._get_groq_client")
def test_t02_multi_item_conversions(mock_get_client):
    """
    Input : "telur sekilo 30 ribu sama packaging 10 pak 280 ribu"
    LLM   : [Telur 1.0 kg 30000], [Packaging pouch 10.0 pak 280000]
    Python: 1 kg telur → 16 butir; 10 pak → 100 pouch; keduanya no anomaly
    """
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_client.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "telur ayam",
            "nama_bahan": "Telur",
            "is_known_ingredient": True,
            "jumlah_asal": 1.0,
            "satuan_asal": "kg",
            "total_harga_rp": 30000,
        },
        {
            "raw_item_name": "packaging",
            "nama_bahan": "Packaging pouch",
            "is_known_ingredient": True,
            "jumlah_asal": 10.0,
            "satuan_asal": "pak",
            "total_harga_rp": 280000,
        },
    ])

    response = client.post(
        "/api/v1/extract-text",
        json={"text": "telur sekilo 30 ribu sama packaging 10 pak 280 ribu"},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["has_anomaly"] is False
    assert data["total_pengeluaran_rp"] == 310000
    assert len(data["items"]) == 2

    # --- Telur ---
    telur = next(i for i in data["items"] if i["nama_bahan"] == "Telur")
    assert telur["jumlah_baku"] == pytest.approx(16.0)
    assert telur["satuan_baku"] == "butir"
    assert telur["is_price_anomaly"] is False
    assert telur["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

    # --- Packaging ---
    pkg = next(i for i in data["items"] if i["nama_bahan"] == "Packaging pouch")
    assert pkg["jumlah_baku"] == pytest.approx(100.0)
    assert pkg["satuan_baku"] == "pouch"
    assert pkg["is_price_anomaly"] is False
    assert pkg["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

@patch("app.services.extractor._get_groq_client")
def test_t03_self_correction(mock_get_client):
    """
    Input : "gula halus sekilo eh maaf setengah kilo aja 16 ribu"
    LLM   : mengambil nilai TERAKHIR setelah koreksi → 0.5 kg
    Python: 0.5 kg → 500 gr; harga 32/gr → no anomaly
    """
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_client.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "gula halus",
            "nama_bahan": "Gula halus",
            "is_known_ingredient": True,
            "jumlah_asal": 0.5,   # Hasil self-correction LLM: ambil 0.5, bukan 1.0
            "satuan_asal": "kg",
            "total_harga_rp": 16000,
        }
    ])

    response = client.post(
        "/api/v1/extract-text",
        json={"text": "gula halus sekilo eh maaf setengah kilo aja 16 ribu"},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["has_anomaly"] is False
    item = data["items"][0]
    assert item["nama_bahan"] == "Gula halus"
    assert item["jumlah_asal"] == pytest.approx(0.5)      # Nilai asli dari LLM
    assert item["jumlah_baku"] == pytest.approx(500.0)    # Setelah konversi Python
    assert item["satuan_baku"] == "gram"
    assert item["total_harga_rp"] == 16000
    assert item["is_price_anomaly"] is False
    # Rp16.000 / 500gr = Rp32/gr = tepat harga acuan
    assert item["harga_per_satuan_baku_rp"] == pytest.approx(32.0, abs=0.01)
    assert item["deviasi_harga_persen"] == pytest.approx(0.0, abs=0.01)

@patch("app.services.extractor._get_groq_client")
def test_t04_price_anomaly_trigger(mock_get_client):
    """
    Input : "terigu 2 kilo 260 ribu"
    LLM   : Tepung terigu, 2.0 kg, 260000
    Python:
      jumlah_baku = 2000 gr
      harga_satuan_aktual = 260000 / 2000 = 130 Rp/gr
      harga_acuan = 13 Rp/gr
      deviasi = (130-13)/13 * 100 = +900.0%
      |900.0| > 15.0 → is_price_anomaly = True, has_anomaly = True
    """
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_client.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "terigu",
            "nama_bahan": "Tepung terigu",
            "is_known_ingredient": True,
            "jumlah_asal": 2.0,
            "satuan_asal": "kilo",
            "total_harga_rp": 260000,
        }
    ])

    response = client.post(
        "/api/v1/extract-text",
        json={"text": "terigu 2 kilo 260 ribu"},
    )
    assert response.status_code == 200
    data = response.json()

    # Root level
    assert data["has_anomaly"] is True
    assert data["status"] == "success"

    # Item level
    item = data["items"][0]
    assert item["nama_bahan"] == "Tepung terigu"
    assert item["jumlah_baku"] == pytest.approx(2000.0)
    assert item["is_price_anomaly"] is True
    assert item["deviasi_harga_persen"] == pytest.approx(900.0, abs=0.1)
    assert item["anomaly_reason"] is not None
    assert "menyimpang" in item["anomaly_reason"]
    # Harga aktual = 130 Rp/gr
    assert item["harga_per_satuan_baku_rp"] == pytest.approx(130.0, abs=0.01)

def test_t06_regression_predict_endpoint():
    """
    Verifikasi bahwa penambahan endpoint baru TIDAK merusak endpoint lama.
    POST /api/v1/predict dengan jumlah_pouch=50 harus tetap return 200 OK.
    """
    response = client.post("/api/v1/predict", json={"jumlah_pouch": 50})
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "success"
    assert data["input"]["jumlah_pouch"] == 50
    assert "bahan_baku" in data
    assert len(data["bahan_baku"]) == 10  # Selalu 10 bahan baku
    assert "ringkasan_biaya" in data
    assert "efisiensi_minyak" in data

def test_t06_regression_health_endpoint():
    """GET /health harus tetap 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data

def test_t06_regression_predict_validation():
    """
    POST /api/v1/predict dengan input invalid (jumlah_pouch=0)
    harus tetap return 422 Unprocessable Entity (Pydantic validation).
    """
    response = client.post("/api/v1/predict", json={"jumlah_pouch": 0})
    assert response.status_code == 422

@pytest.mark.integration
def test_integration_extract_text_live():
    """
    Live call ke Groq API — jalankan manual untuk verifikasi end-to-end.
    Memerlukan GROQ_API_KEY valid di .env.

    Jalankan: python -m pytest tests/ -m integration -v -s
    """
    response = client.post(
        "/api/v1/extract-text",
        json={"text": "terigu segitiga biru 2 kilo 26 ribu"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert len(data["items"]) >= 1

    item = data["items"][0]
    assert item["nama_bahan"] == "Tepung terigu"
    assert item["jumlah_baku"] == pytest.approx(2000.0, rel=0.01)
