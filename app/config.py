"""
Environment configuration loading.

Reads LLM provider, Redis, CORS, auth, and rate-limit settings from
environment variables / .env file so the rest of the app never touches
os.environ directly.
"""

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_SESSION_TTL_SECONDS = 24 * 60 * 60  # 24 hours — also used as the in-memory fallback's max session age
DEFAULT_SESSION_CLEANUP_INTERVAL_SECONDS = 5 * 60  # how often the in-memory fallback sweeps for expired sessions
DEFAULT_ALLOWED_ORIGINS = ("http://localhost:8000",)
DEFAULT_RATE_LIMIT_PER_MINUTE = 20


@dataclass(frozen=True)
class Settings:
    """Application settings sourced from environment variables."""

    llm_api_key: str
    llm_model: str
    transcription_model: str
    redis_url: str
    session_ttl_seconds: int
    session_cleanup_interval_seconds: int
    allowed_origins: list = field(default_factory=lambda: list(DEFAULT_ALLOWED_ORIGINS))
    app_api_key: str = ""
    rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE
    enable_voice_synthesis: bool = False
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"


def _parse_positive_int_env(name: str, raw: str | None, default: int) -> int:
    """Parse an env var as a positive int, falling back to default on a bad value."""
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value <= 0:
        logging.getLogger(__name__).warning(
            "%s=%r is not a valid positive integer; using default of %d.", name, raw, default
        )
        return default
    return value


def _parse_bool_env(raw: str | None, default: bool) -> bool:
    """Parse a boolean env var (1/true/yes/on, case-insensitive), falling back to default."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_allowed_origins(raw: str | None) -> list:
    """Parse ALLOWED_ORIGINS as a comma-separated list, falling back to the local dev default."""
    if not raw or not raw.strip():
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


@lru_cache
def get_settings() -> Settings:
    """
    Build and cache the Settings instance from environment variables.

    Raises ConfigError immediately if LLM_API_KEY or APP_API_KEY is missing,
    so the app fails fast at startup instead of erroring later. Redis
    settings have sane local defaults and are never fatal — an unreachable
    Redis is handled by conversation_state.py falling back to an in-memory
    store, not by failing startup here.
    """
    llm_api_key = os.getenv("LLM_API_KEY")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    transcription_model = os.getenv("TRANSCRIPTION_MODEL", "whisper-1")
    redis_url = os.getenv("REDIS_URL", DEFAULT_REDIS_URL)
    session_ttl_seconds = _parse_positive_int_env(
        "SESSION_TTL_SECONDS", os.getenv("SESSION_TTL_SECONDS"), DEFAULT_SESSION_TTL_SECONDS
    )
    session_cleanup_interval_seconds = _parse_positive_int_env(
        "SESSION_CLEANUP_INTERVAL_SECONDS",
        os.getenv("SESSION_CLEANUP_INTERVAL_SECONDS"),
        DEFAULT_SESSION_CLEANUP_INTERVAL_SECONDS,
    )
    allowed_origins = _parse_allowed_origins(os.getenv("ALLOWED_ORIGINS"))
    app_api_key = os.getenv("APP_API_KEY")
    rate_limit_per_minute = _parse_positive_int_env(
        "RATE_LIMIT_PER_MINUTE", os.getenv("RATE_LIMIT_PER_MINUTE"), DEFAULT_RATE_LIMIT_PER_MINUTE
    )
    enable_voice_synthesis = _parse_bool_env(os.getenv("ENABLE_VOICE_SYNTHESIS"), False)
    tts_model = os.getenv("TTS_MODEL", "tts-1")
    tts_voice = os.getenv("TTS_VOICE", "alloy")

    missing = [
        name
        for name, value in [("LLM_API_KEY", llm_api_key), ("APP_API_KEY", app_api_key)]
        if not value
    ]
    if missing:
        raise ConfigError(
            f"{', '.join(missing)} not set. Copy .env.example to .env and set valid values "
            "before starting the app."
        )

    return Settings(
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        transcription_model=transcription_model,
        redis_url=redis_url,
        session_ttl_seconds=session_ttl_seconds,
        session_cleanup_interval_seconds=session_cleanup_interval_seconds,
        allowed_origins=allowed_origins,
        app_api_key=app_api_key,
        rate_limit_per_minute=rate_limit_per_minute,
        enable_voice_synthesis=enable_voice_synthesis,
        tts_model=tts_model,
        tts_voice=tts_voice,
    )
