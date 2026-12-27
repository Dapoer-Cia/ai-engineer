"""Unit tests for Telegram bot handlers, formatters, and transaction storage."""

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

class TestStorage:
    """Unit test storage tanpa filesystem permanen (pakai tmp dir)."""

    def test_save_transaction_creates_file(self, tmp_path):
        """T-14: save_transaction() membuat file JSON baru jika belum ada."""
        with patch("bot.storage.DATA_DIR", tmp_path), \
             patch("bot.storage.TRANSACTIONS_FILE", tmp_path / "saved_transactions.json"):
            from bot.storage import save_transaction
            payload = {"status": "success", "total_pengeluaran_rp": 26000, "items": []}
            save_transaction(payload)

            result_file = tmp_path / "saved_transactions.json"
            assert result_file.exists()
            with open(result_file) as f:
                data = json.load(f)
            assert len(data) == 1
            assert data[0]["total_pengeluaran_rp"] == 26000
            assert "saved_at" in data[0]  # Timestamp ditambahkan

    def test_save_transaction_appends(self, tmp_path):
        """T-14b: save_transaction() append ke file yang sudah ada."""
        with patch("bot.storage.DATA_DIR", tmp_path), \
             patch("bot.storage.TRANSACTIONS_FILE", tmp_path / "saved_transactions.json"):
            from bot.storage import save_transaction
            save_transaction({"total_pengeluaran_rp": 10000, "items": []})
            save_transaction({"total_pengeluaran_rp": 20000, "items": []})

            result_file = tmp_path / "saved_transactions.json"
            with open(result_file) as f:
                data = json.load(f)
            assert len(data) == 2
            assert data[0]["total_pengeluaran_rp"] == 10000
            assert data[1]["total_pengeluaran_rp"] == 20000

    def test_get_transaction_count_zero(self, tmp_path):
        """T-15: Count = 0 jika file belum ada."""
        with patch("bot.storage.TRANSACTIONS_FILE", tmp_path / "nonexistent.json"):
            from bot.storage import get_transaction_count
            assert get_transaction_count() == 0

    def test_get_transaction_count_correct(self, tmp_path):
        """T-15b: Count sesuai jumlah transaksi tersimpan."""
        transactions_file = tmp_path / "saved_transactions.json"
        transactions_file.write_text(
            json.dumps([{"id": 1}, {"id": 2}, {"id": 3}]), encoding="utf-8"
        )
        with patch("bot.storage.TRANSACTIONS_FILE", transactions_file):
            from bot.storage import get_transaction_count
            assert get_transaction_count() == 3

    def test_save_transaction_atomic_on_error(self, tmp_path):
        """T-14c: Atomic write — tmp file dibuat, lalu di-replace; jika error, original aman."""
        import bot.storage as storage_module

        transactions_file = tmp_path / "saved_transactions.json"
        tmp_file = tmp_path / "saved_transactions.tmp"

        # Tulis data awal ke file asli
        transactions_file.write_text(
            json.dumps([{"total_pengeluaran_rp": 5000}]), encoding="utf-8"
        )

        # Patch hanya Path.replace di storage module agar error saat atomic replace
        original_replace = Path.replace

        def fail_replace(self, target):
            raise OSError("disk full during rename")

        with patch("bot.storage.DATA_DIR", tmp_path), \
             patch("bot.storage.TRANSACTIONS_FILE", transactions_file), \
             patch.object(Path, "replace", fail_replace):
            with pytest.raises(OSError):
                storage_module.save_transaction({"total_pengeluaran_rp": 99999})

        # File asli harus tetap intact
        with open(transactions_file) as f:
            data = json.load(f)
        assert data[0]["total_pengeluaran_rp"] == 5000

class TestFormatters:
    """Unit test helper functions di telegram_bot.py."""

    def test_format_rupiah_round(self):
        """T-16: Format integer ke string Rupiah."""
        from bot.telegram_bot import _format_rupiah
        assert _format_rupiah(26000) == "Rp 26.000"
        assert _format_rupiah(1000000) == "Rp 1.000.000"
        assert _format_rupiah(0) == "Rp 0"

    def test_escape_md_special_chars(self):
        """T-17: Escape karakter Telegram MarkdownV2."""
        from bot.telegram_bot import _escape_md
        # Titik, tanda seru, tanda kurung harus di-escape
        assert _escape_md("Rp 26.000") == r"Rp 26\.000"
        assert _escape_md("harga +900.0%!") == r"harga \+900\.0%\!"
        assert _escape_md("(batas ±15%)") == r"\(batas ±15%\)"

    def test_escape_md_no_special(self):
        """T-17b: Teks tanpa special chars tidak berubah."""
        from bot.telegram_bot import _escape_md
        assert _escape_md("Tepung terigu") == "Tepung terigu"
        assert _escape_md("") == ""

class TestFormatResponseMessage:
    """T-18 & T-19: Unit test _format_response_message()."""

    def _make_data(
        self,
        total: int = 26000,
        has_anomaly: bool = False,
        raw_transcript: str = None,
        items: list = None,
    ) -> dict:
        if items is None:
            items = [
                {
                    "nama_bahan": "Tepung terigu",
                    "jumlah_asal": 2.0,
                    "satuan_asal": "kilo",
                    "jumlah_baku": 2000.0,
                    "satuan_baku": "gram",
                    "total_harga_rp": total,
                    "is_price_anomaly": has_anomaly,
                    "anomaly_reason": (
                        "Harga menyimpang +900.0% dari acuan." if has_anomaly else None
                    ),
                }
            ]
        return {
            "status": "success",
            "input_text": "terigu 2 kilo",
            "has_anomaly": has_anomaly,
            "total_pengeluaran_rp": total,
            "items": items,
            "latency_ms": 412,
            "raw_transcript": raw_transcript,
            "audio_duration_sec": 7.4 if raw_transcript else None,
            "stt_latency_ms": 1250 if raw_transcript else None,
        }

    def test_format_text_source_no_transcript(self):
        """T-18: Response dari extract-text → tidak ada header transkripsi."""
        from bot.telegram_bot import _format_response_message
        data = self._make_data()
        result = _format_response_message(data, source="text")

        assert "🎙️" not in result  # Tidak ada header transkripsi
        assert "Tepung terigu" in result
        assert "26\\.000" in result  # Rupiah sudah di-escape
        assert "✅" not in result  # Tidak ada peringatan anomali

    def test_format_voice_source_has_transcript(self):
        """T-18b: Response dari extract-voice → ada header transkripsi."""
        from bot.telegram_bot import _format_response_message
        data = self._make_data(raw_transcript="terigu 2 kilo dua puluh enam ribu")
        result = _format_response_message(data, source="voice")

        assert "🎙️" in result
        assert "Transkripsi" in result
        assert "terigu 2 kilo" in result

    def test_format_with_anomaly(self):
        """T-19: Response dengan anomali harga → ada peringatan."""
        from bot.telegram_bot import _format_response_message
        data = self._make_data(total=260000, has_anomaly=True)
        result = _format_response_message(data, source="text")

        assert "PERINGATAN ANOMALI HARGA" in result
        assert "⚠️" in result

    def test_format_empty_items(self):
        """T-18c: Tidak ada item → pesan tidak terdeteksi."""
        from bot.telegram_bot import _format_response_message
        data = self._make_data(items=[])
        result = _format_response_message(data, source="text")

        assert "tidak ada item" in result.lower()

    def test_format_unit_conversion_shown(self):
        """T-18d: Jika satuan baku berbeda dari asal → tampilkan konversi."""
        from bot.telegram_bot import _format_response_message
        data = self._make_data()  # kilo → gram
        result = _format_response_message(data, source="text")

        # Harus tampilkan "2 kilo → 2000 gram" (atau dalam format escaped)
        assert "kilo" in result
        assert "gram" in result

class TestVoiceDurationGuardrail:
    """Unit test handle_voice dengan mock Telegram Update."""

    def _make_update(self, duration: int) -> MagicMock:
        """Buat mock Update dengan voice.duration tertentu."""
        update = MagicMock()
        update.message.voice.duration = duration
        update.message.voice.file_id = "fake_file_id"
        update.message.reply_text = AsyncMock()
        update.effective_user.username = "test_user"
        update.effective_user.first_name = "Bu Eka"
        return update

    def _make_context(self) -> MagicMock:
        ctx = MagicMock()
        ctx.user_data = {}
        ctx.bot.get_file = AsyncMock()
        return ctx

    @pytest.mark.asyncio
    async def test_voice_too_short_rejected(self):
        """T-20: Voice < 2s → reply tolak, tidak lanjut ke API."""
        from bot.telegram_bot import handle_voice

        update = self._make_update(duration=1)  # 1 detik, kurang dari min 2s
        context = self._make_context()

        await handle_voice(update, context)

        # Harus ada reply penolakan
        update.message.reply_text.assert_called_once()
        call_args = update.message.reply_text.call_args[0][0]
        assert "pendek" in call_args.lower() or "terlalu" in call_args.lower()
        # Tidak boleh download file
        context.bot.get_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_voice_too_long_rejected(self):
        """T-21: Voice > 60s → reply tolak, tidak lanjut ke API."""
        from bot.telegram_bot import handle_voice

        update = self._make_update(duration=90)  # 90 detik
        context = self._make_context()

        await handle_voice(update, context)

        update.message.reply_text.assert_called_once()
        call_args = update.message.reply_text.call_args[0][0]
        assert "panjang" in call_args.lower() or "terlalu" in call_args.lower()
        context.bot.get_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_voice_valid_duration_proceeds(self):
        """Voice 7s (valid) → download dipanggil."""
        from bot.telegram_bot import handle_voice

        update = self._make_update(duration=7)
        context = self._make_context()

        # Mock download dan API call
        fake_file = MagicMock()
        fake_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"\x00" * 1024))
        context.bot.get_file = AsyncMock(return_value=fake_file)

        # Mock loading message
        loading_msg = MagicMock()
        loading_msg.delete = AsyncMock()
        update.message.reply_text = AsyncMock(return_value=loading_msg)

        with patch("bot.telegram_bot._call_extract_voice", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {
                "status": "success",
                "has_anomaly": False,
                "total_pengeluaran_rp": 26000,
                "items": [
                    {
                        "nama_bahan": "Tepung terigu",
                        "jumlah_asal": 2.0,
                        "satuan_asal": "kilo",
                        "jumlah_baku": 2000.0,
                        "satuan_baku": "gram",
                        "total_harga_rp": 26000,
                        "is_price_anomaly": False,
                        "anomaly_reason": None,
                    }
                ],
                "latency_ms": 500,
                "raw_transcript": "terigu 2 kilo",
                "audio_duration_sec": 7.0,
                "stt_latency_ms": 1200,
            }

            await handle_voice(update, context)

        # File harus didownload
        context.bot.get_file.assert_called_once()
        # API harus dipanggil
        mock_api.assert_called_once()
        # Draft tersimpan di user_data
        assert "pending_transaction" in context.user_data

@pytest.mark.asyncio
async def test_t22_callback_save():
    """T-22: Klik [✅ Simpan] → save_transaction dipanggil + edit message."""
    from bot.telegram_bot import handle_callback, PENDING_KEY, PENDING_MSG_ID_KEY

    # Setup mock query
    query = MagicMock()
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    query.data = "action:save"
    query.message.message_id = 42

    update = MagicMock()
    update.callback_query = query
    update.effective_user.username = "bu_eka"

    context = MagicMock()
    context.user_data = {
        PENDING_KEY: {
            "status": "success",
            "total_pengeluaran_rp": 26000,
            "items": [],
        },
        PENDING_MSG_ID_KEY: 42,
    }

    with patch("bot.telegram_bot.save_transaction") as mock_save, \
         patch("bot.telegram_bot.get_transaction_count", return_value=1):
        await handle_callback(update, context)

    # save_transaction harus dipanggil
    mock_save.assert_called_once()
    # Pesan harus diedit jadi konfirmasi sukses
    query.edit_message_text.assert_called_once()
    edit_text = query.edit_message_text.call_args[0][0]
    assert "berhasil disimpan" in edit_text.lower() or "Disimpan" in edit_text
    # user_data harus dibersihkan
    assert PENDING_KEY not in context.user_data

@pytest.mark.asyncio
async def test_t23_callback_cancel():
    """T-23: Klik [❌ Batal] → user_data dibersihkan + edit message batal."""
    from bot.telegram_bot import handle_callback, PENDING_KEY, PENDING_MSG_ID_KEY

    query = MagicMock()
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    query.data = "action:cancel"
    query.message.message_id = 42

    update = MagicMock()
    update.callback_query = query
    update.effective_user.username = "bu_eka"

    context = MagicMock()
    context.user_data = {
        PENDING_KEY: {"total_pengeluaran_rp": 26000},
        PENDING_MSG_ID_KEY: 42,
    }

    with patch("bot.telegram_bot.save_transaction") as mock_save:
        await handle_callback(update, context)

    # save_transaction TIDAK boleh dipanggil
    mock_save.assert_not_called()
    # Pesan diedit jadi pembatalan
    query.edit_message_text.assert_called_once()
    edit_text = query.edit_message_text.call_args[0][0]
    assert "batal" in edit_text.lower() or "Batal" in edit_text
    # user_data dibersihkan
    assert PENDING_KEY not in context.user_data


# ---------------------------------------------------------------------------
# /prediksi command
# ---------------------------------------------------------------------------

PREDICT_RESPONSE = {
    "status": "success",
    "input": {"jumlah_pouch": 30},
    "is_extrapolation": False,
    "warning": None,
    "ringkasan_biaya": {
        "total_biaya_bahan_rp": 342619,
        "biaya_operasional_tetap_rp": 40000,
        "total_biaya_produksi_rp": 382619,
        "estimasi_hpp_per_pouch_rp": 12754,
    },
    "efisiensi_minyak": {
        "prediksi_mlp_liter": 2.91,
        "hitungan_linear_polos_liter": 4.5,
        "penghematan_liter": 1.59,
        "penghematan_biaya_rp": 38160,
    },
    "bahan_baku": [
        {"key": "tepung_terigu_gr", "nama_bahan": "Tepung terigu", "jumlah": 1783,
         "satuan": "gram", "harga_per_satuan_rp": 13.0, "estimasi_biaya_rp": 23179},
        {"key": "minyak_goreng_l", "nama_bahan": "Minyak goreng", "jumlah": 2.91,
         "satuan": "liter", "harga_per_satuan_rp": 24000.0, "estimasi_biaya_rp": 69840},
    ],
}


class TestPrediksiHelpers:
    @pytest.mark.parametrize("args,expected", [
        (["30"], 30),
        (["30", "pouch"], 30),
        (["30pouch"], 30),
        (["  7  "], 7),
        ([], None),
        (["abc"], None),
        (["-5"], None),
        (["2.5"], None),
        (["30", "40"], None),
    ])
    def test_parse_pouch_arg(self, args, expected):
        from bot.telegram_bot import _parse_pouch_arg
        assert _parse_pouch_arg(args) == expected

    def test_format_angka(self):
        from bot.telegram_bot import _format_angka
        assert _format_angka(1783) == "1.783"
        assert _format_angka(2.91) == "2,91"
        assert _format_angka(12.0) == "12"

    def test_format_predict_message(self):
        from bot.telegram_bot import _format_predict_message
        msg = _format_predict_message(PREDICT_RESPONSE)
        assert "30 Pouch" in msg
        assert r"1\.783 gram" in msg
        assert "2,91 liter" in msg
        assert r"Rp 12\.754" in msg  # HPP per pouch
        assert "Di luar data latih" not in msg

    def test_format_predict_message_extrapolation(self):
        from bot.telegram_bot import _format_predict_message
        data = {**PREDICT_RESPONSE, "input": {"jumlah_pouch": 80},
                "is_extrapolation": True, "warning": "Input 80 pouch melebihi batas."}
        msg = _format_predict_message(data)
        assert "Di luar data latih" in msg
        assert r"Input 80 pouch melebihi batas\." in msg


class TestCmdPrediksi:
    def _make_update(self) -> MagicMock:
        update = MagicMock()
        loading_msg = MagicMock()
        loading_msg.delete = AsyncMock()
        update.message.reply_text = AsyncMock(return_value=loading_msg)
        update.effective_user.username = "bu_eka"
        return update

    def _make_context(self, args) -> MagicMock:
        ctx = MagicMock()
        ctx.args = args
        ctx.user_data = {}
        return ctx

    @pytest.mark.asyncio
    async def test_no_args_shows_usage(self):
        from bot.telegram_bot import cmd_prediksi
        update = self._make_update()
        with patch("bot.telegram_bot._call_predict", new_callable=AsyncMock) as mock_api:
            await cmd_prediksi(update, self._make_context([]))
        mock_api.assert_not_called()
        assert "/prediksi 30" in update.message.reply_text.call_args[0][0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("args", [["0"], ["501"]])
    async def test_out_of_range_rejected(self, args):
        from bot.telegram_bot import cmd_prediksi
        update = self._make_update()
        with patch("bot.telegram_bot._call_predict", new_callable=AsyncMock) as mock_api:
            await cmd_prediksi(update, self._make_context(args))
        mock_api.assert_not_called()
        assert "antara" in update.message.reply_text.call_args[0][0]

    @pytest.mark.asyncio
    async def test_valid_calls_api_and_replies(self):
        from bot.telegram_bot import cmd_prediksi
        update = self._make_update()
        context = self._make_context(["30"])
        with patch("bot.telegram_bot._call_predict", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = PREDICT_RESPONSE
            await cmd_prediksi(update, context)
        mock_api.assert_called_once_with(30)
        final_text = update.message.reply_text.call_args[0][0]
        assert "Estimasi Bahan untuk 30 Pouch" in final_text
        # Prediksi tidak boleh membuat draft transaksi belanja
        assert "pending_transaction" not in context.user_data

    @pytest.mark.asyncio
    async def test_server_down_message(self):
        import httpx
        from bot.telegram_bot import cmd_prediksi
        update = self._make_update()
        with patch("bot.telegram_bot._call_predict", new_callable=AsyncMock) as mock_api:
            mock_api.side_effect = httpx.ConnectError("refused")
            await cmd_prediksi(update, self._make_context(["30"]))
        assert "Tidak bisa terhubung" in update.message.reply_text.call_args[0][0]
