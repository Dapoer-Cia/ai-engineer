"""Local speech-to-text transcription using FFmpeg and faster-whisper."""

import logging
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from app.core.master_data import WHISPER_INITIAL_PROMPT
from app.schemas.extraction import ExtractionResponse
from app.services.extractor import extract_items

logger = logging.getLogger(__name__)

AUDIO_MIN_DURATION_SEC: float = 1.5
AUDIO_MAX_DURATION_SEC: float = 60.0
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".ogg", ".wav", ".mp3", ".m4a", ".oga"})

_whisper_model = None


def _get_whisper_model():
    """Lazy-load and cache the faster-whisper small model."""
    global _whisper_model
    if _whisper_model is None:
        logger.info("Loading WhisperModel 'small'...")
        try:
            from faster_whisper import WhisperModel
            _whisper_model = WhisperModel(
                "small",
                device="cpu",
                compute_type="int8",
                cpu_threads=os.cpu_count() or 4,
            )
            logger.info("WhisperModel 'small' loaded.")
        except ImportError as exc:
            raise RuntimeError(
                f"Failed to import faster-whisper ({exc}). "
                "Ensure faster-whisper and its dependencies are installed."
            ) from exc
    return _whisper_model


def _convert_to_wav(input_path: str, output_path: str) -> None:
    """Convert input audio to 16kHz mono WAV via FFmpeg."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-vn",
        "-f", "wav",
        output_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed to convert audio (returncode={result.returncode}). "
                f"Stderr: {result.stderr[-500:] if result.stderr else 'N/A'}"
            )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg not found. Install FFmpeg to process audio.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg timed out converting audio.") from exc


def _get_audio_duration(wav_path: str) -> float:
    """Return audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        wav_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(
                f"ffprobe failed to read duration (returncode={result.returncode}). "
                f"Stderr: {result.stderr[-300:] if result.stderr else 'N/A'}"
            )
        return float(result.stdout.strip())
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe not found. Ensure FFmpeg is installed.") from exc
    except (ValueError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Failed to read audio duration: {exc}") from exc


class AudioDurationError(ValueError):
    """Raised when audio duration is outside the allowed bounds."""


def _validate_duration(duration_sec: float) -> None:
    if duration_sec < AUDIO_MIN_DURATION_SEC:
        raise AudioDurationError(
            f"Audio terlalu pendek ({duration_sec:.1f}s). "
            f"Minimal {AUDIO_MIN_DURATION_SEC}s. "
            "Mohon rekam ulang dengan lebih jelas."
        )
    if duration_sec > AUDIO_MAX_DURATION_SEC:
        raise AudioDurationError(
            f"Audio terlalu panjang ({duration_sec:.1f}s). "
            f"Maksimal {AUDIO_MAX_DURATION_SEC:.0f}s per pesan. "
            "Mohon pisah menjadi beberapa pesan suara."
        )


def _transcribe(wav_path: str) -> tuple[str, int]:
    """Transcribe a 16kHz mono WAV file and return (transcript, stt_latency_ms)."""
    model = _get_whisper_model()

    t0 = time.monotonic()
    segments, _info = model.transcribe(
        wav_path,
        language="id",
        initial_prompt=WHISPER_INITIAL_PROMPT,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=1,
    )

    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    stt_latency_ms = int((time.monotonic() - t0) * 1000)

    logger.info("Transcription completed (%.1fs): '%s...'", stt_latency_ms / 1000, transcript[:80])
    return transcript, stt_latency_ms


def transcribe_audio(
    audio_bytes: bytes,
    original_filename: str,
) -> tuple[str, float, int]:
    """Convert audio, validate duration, and transcribe via Whisper.

    Returns (transcript, audio_duration_sec, stt_latency_ms).
    """
    suffix = Path(original_filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Format file '{suffix}' tidak didukung. "
            f"Format yang diterima: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    unique_id = uuid.uuid4().hex[:8]
    tmp_dir = tempfile.gettempdir()
    tmp_input = os.path.join(tmp_dir, f"dapoer_cia_{unique_id}_in{suffix}")
    tmp_wav = os.path.join(tmp_dir, f"dapoer_cia_{unique_id}_out.wav")

    try:
        with open(tmp_input, "wb") as f:
            f.write(audio_bytes)

        _convert_to_wav(tmp_input, tmp_wav)
        audio_duration_sec = _get_audio_duration(tmp_wav)
        _validate_duration(audio_duration_sec)

        transcript, stt_latency_ms = _transcribe(tmp_wav)
        if not transcript:
            transcript = ""
            logger.warning("Whisper returned an empty transcript.")

        return transcript, round(audio_duration_sec, 2), stt_latency_ms

    finally:
        for tmp_path in (tmp_input, tmp_wav):
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError as exc:
                logger.warning("Failed to remove temp file %s: %s", tmp_path, exc)


def transcribe_and_extract(
    audio_bytes: bytes,
    original_filename: str,
) -> ExtractionResponse:
    """Transcribe a voice note via Whisper, then extract items via Groq."""
    transcript, audio_duration_sec, stt_latency_ms = transcribe_audio(
        audio_bytes, original_filename
    )
    return extract_items(
        text=transcript,
        input_text_override=transcript,
        raw_transcript=transcript,
        audio_duration_sec=audio_duration_sec,
        stt_latency_ms=stt_latency_ms,
    )
