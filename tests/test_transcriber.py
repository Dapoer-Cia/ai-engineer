"""Unit tests for audio transcription, duration guardrails, and /extract-voice."""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.transcriber import (
    AudioDurationError,
    _validate_duration,
    AUDIO_MIN_DURATION_SEC,
    AUDIO_MAX_DURATION_SEC,
    ALLOWED_EXTENSIONS,
)

client = TestClient(app)

def _make_groq_response(items: list[dict]) -> MagicMock:
    """Mock Groq SDK response."""
    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps({"items": items})
    return mock_response

def _make_fake_audio_bytes(size: int = 1024) -> bytes:
    """Fake audio bytes (tidak perlu audio nyata karena FFmpeg di-mock)."""
    return b"\x00" * size

def _make_mock_whisper_model(transcript_text: str) -> MagicMock:
    """
    Mock faster-whisper WhisperModel.
    transcribe() harus mengembalikan (segments_iterable, info).
    """
    mock_model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.text = transcript_text
    mock_model.transcribe.return_value = ([mock_segment], MagicMock())
    return mock_model

class TestAudioDurationGuardrail:
    """Unit test _validate_duration tanpa HTTP."""

    def test_valid_duration_minimum(self):
        """Tepat di batas minimum → tidak raise."""
        _validate_duration(AUDIO_MIN_DURATION_SEC)  # 1.5s → OK

    def test_valid_duration_maximum(self):
        """Tepat di batas maksimum → tidak raise."""
        _validate_duration(AUDIO_MAX_DURATION_SEC)  # 60s → OK

    def test_valid_duration_typical(self):
        """Durasi tipikal voice note (7.4s) → OK."""
        _validate_duration(7.4)

    def test_too_short_raises(self):
        """T-08: Kurang dari 1.5s → AudioDurationError."""
        with pytest.raises(AudioDurationError, match="terlalu pendek"):
            _validate_duration(1.4)

    def test_zero_duration_raises(self):
        """Durasi 0s → AudioDurationError."""
        with pytest.raises(AudioDurationError, match="terlalu pendek"):
            _validate_duration(0.0)

    def test_too_long_raises(self):
        """T-09: Lebih dari 60s → AudioDurationError."""
        with pytest.raises(AudioDurationError, match="terlalu panjang"):
            _validate_duration(60.1)

    def test_way_too_long_raises(self):
        """Jauh melewati batas → AudioDurationError."""
        with pytest.raises(AudioDurationError, match="terlalu panjang"):
            _validate_duration(300.0)

class TestFileFormatValidation:
    """Unit test validasi ekstensi file."""

    def test_unsupported_format_raises(self):
        """T-10: Format .flac tidak ada di ALLOWED_EXTENSIONS → ValueError."""
        from app.services.transcriber import transcribe_and_extract

        # Ekstensi tidak didukung → ValueError sebelum menyentuh FFmpeg/Whisper/Groq
        with pytest.raises(ValueError, match="tidak didukung"):
            transcribe_and_extract(b"fake", "audio.flac")

    def test_unsupported_mp4_raises(self):
        """Format .mp4 tidak didukung → ValueError."""
        from app.services.transcriber import transcribe_and_extract
        with pytest.raises(ValueError, match="tidak didukung"):
            transcribe_and_extract(b"fake", "audio.mp4")

    def test_supported_formats_complete(self):
        """Verifikasi semua format yang didukung terdaftar."""
        for ext in [".ogg", ".wav", ".mp3", ".m4a"]:
            assert ext in ALLOWED_EXTENSIONS, f"{ext} harus ada di ALLOWED_EXTENSIONS"

@patch("app.services.extractor._get_groq_client")   # Groq dipanggil dari extractor.py
@patch("app.services.transcriber._get_whisper_model")
@patch("app.services.transcriber._get_audio_duration")
@patch("app.services.transcriber._convert_to_wav")
def test_t07_transcribe_and_extract_success(
    mock_convert,       # urutan LIFO: innermost decorator → argumen pertama
    mock_duration,
    mock_whisper_model,
    mock_groq_client,
):
    """
    T-07: Pipeline end-to-end dengan mock.
    Input  : audio bytes .ogg (fake)
    Mock   : FFmpeg OK, durasi 7.4s, Whisper transcript, Groq parse
    Expect : ExtractionResponse valid dengan raw_transcript & audio_duration_sec
    """
    # Mock FFmpeg konversi (tidak raise = sukses)
    mock_convert.return_value = None
    # Mock ffprobe durasi
    mock_duration.return_value = 7.4
    # Mock Whisper
    mock_whisper_model.return_value = _make_mock_whisper_model(
        "terigu segitiga biru dua kilo dua puluh enam ribu"
    )
    # Mock Groq
    mock_groq_client.return_value = MagicMock()
    mock_groq_client.return_value.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "terigu segitiga biru",
            "nama_bahan": "Tepung terigu",
            "is_known_ingredient": True,
            "jumlah_asal": 2.0,
            "satuan_asal": "kilo",
            "total_harga_rp": 26000,
        }
    ])

    from app.services.transcriber import transcribe_and_extract
    response = transcribe_and_extract(_make_fake_audio_bytes(), "voice_note.ogg")

    # Verifikasi field Step 2
    assert response.raw_transcript is not None
    assert "terigu" in response.raw_transcript.lower()
    assert response.audio_duration_sec == pytest.approx(7.4, abs=0.01)
    assert response.stt_latency_ms is not None and response.stt_latency_ms >= 0

    # Verifikasi ekstraksi
    assert response.status == "success"
    assert len(response.items) == 1
    assert response.items[0].nama_bahan == "Tepung terigu"
    assert response.items[0].jumlah_baku == pytest.approx(2000.0)
    assert response.has_anomaly is False

@patch("app.services.extractor._get_groq_client")
@patch("app.services.transcriber._get_whisper_model")
@patch("app.services.transcriber._get_audio_duration")
@patch("app.services.transcriber._convert_to_wav")
def test_t11_extract_voice_endpoint_200(
    mock_convert, mock_duration, mock_whisper_model, mock_groq_client
):
    """T-11: POST /api/v1/extract-voice dengan audio valid → HTTP 200."""
    mock_convert.return_value = None
    mock_duration.return_value = 5.0
    mock_whisper_model.return_value = _make_mock_whisper_model(
        "minyak bimoli dua liter empat puluh delapan ribu"
    )
    mock_groq_client.return_value = MagicMock()
    mock_groq_client.return_value.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "minyak bimoli",
            "nama_bahan": "Minyak goreng",
            "is_known_ingredient": True,
            "jumlah_asal": 2.0,
            "satuan_asal": "liter",
            "total_harga_rp": 48000,
        }
    ])

    response = client.post(
        "/api/v1/extract-voice",
        files={"file": ("voice_note.ogg", _make_fake_audio_bytes(), "audio/ogg")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["audio_duration_sec"] == pytest.approx(5.0, abs=0.01)
    assert data["raw_transcript"] is not None
    assert len(data["items"]) == 1
    assert data["items"][0]["nama_bahan"] == "Minyak goreng"
    assert data["items"][0]["jumlah_baku"] == pytest.approx(2.0)
    assert data["items"][0]["satuan_baku"] == "liter"
    # llm_latency_ms harus ada di voice response
    assert data["llm_latency_ms"] is not None

@patch("app.services.transcriber._get_audio_duration")
@patch("app.services.transcriber._convert_to_wav")
def test_t12_extract_voice_too_short_400(mock_convert, mock_duration):
    """T-12: POST /api/v1/extract-voice dengan durasi < 1.5s → HTTP 400."""
    mock_convert.return_value = None
    mock_duration.return_value = 0.8  # Terlalu pendek!

    response = client.post(
        "/api/v1/extract-voice",
        files={"file": ("short.ogg", _make_fake_audio_bytes(100), "audio/ogg")},
    )

    assert response.status_code == 400
    assert "pendek" in response.json()["detail"].lower()

@patch("app.services.transcriber._get_audio_duration")
@patch("app.services.transcriber._convert_to_wav")
def test_t12c_extract_voice_too_long_400(mock_convert, mock_duration):
    """T-12c: POST /api/v1/extract-voice dengan durasi > 60s → HTTP 400."""
    mock_convert.return_value = None
    mock_duration.return_value = 90.0  # Terlalu panjang!

    response = client.post(
        "/api/v1/extract-voice",
        files={"file": ("long.ogg", _make_fake_audio_bytes(), "audio/ogg")},
    )

    assert response.status_code == 400
    assert "panjang" in response.json()["detail"].lower()

def test_t12b_extract_voice_unsupported_format_415():
    """Format .flac tidak didukung → HTTP 415 Unsupported Media Type."""
    response = client.post(
        "/api/v1/extract-voice",
        files={"file": ("audio.flac", _make_fake_audio_bytes(), "audio/flac")},
    )
    assert response.status_code == 415
    assert "tidak didukung" in response.json()["detail"].lower()

@patch("app.services.extractor._get_groq_client")
def test_t13_regression_extract_text_still_works(mock_groq_client):
    """T-13: Penambahan extract-voice tidak merusak extract-text."""
    mock_groq_client.return_value = MagicMock()
    mock_groq_client.return_value.chat.completions.create.return_value = _make_groq_response([
        {
            "raw_item_name": "gula halus",
            "nama_bahan": "Gula halus",
            "is_known_ingredient": True,
            "jumlah_asal": 0.5,
            "satuan_asal": "kg",
            "total_harga_rp": 16000,
        }
    ])

    response = client.post(
        "/api/v1/extract-text",
        json={"text": "gula halus setengah kilo 16 ribu"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["items"][0]["nama_bahan"] == "Gula halus"
    assert data["items"][0]["jumlah_baku"] == pytest.approx(500.0)
    # Field Step 2 HARUS None di extract-text
    assert data["raw_transcript"] is None
    assert data["audio_duration_sec"] is None
    assert data["stt_latency_ms"] is None
    assert data["llm_latency_ms"] is None
