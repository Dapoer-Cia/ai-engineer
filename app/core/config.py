"""Application settings loaded from environment variables (.env)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    telegram_bot_token: str = ""
    ai_api_base_url: str = "http://localhost:8000"
    # Shared secret for /api/v1/backend/* (header X-API-Key). Empty = no check (dev only).
    ai_service_api_key: str = ""
    # Backend (Vercel) yang dipanggil bot Telegram
    backend_api_url: str = ""
    telegram_bot_api_key: str = ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (call cache_clear() in tests if overridden)."""
    return Settings()


settings: Settings = get_settings()
