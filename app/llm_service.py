"""
Provider-agnostic LLM call wrapper.

Business logic and routes should only call functions in this module, never
an LLM SDK directly. The active provider (OpenAI/Claude/Gemini) is selected
via the LLM_API_KEY/LLM_MODEL env vars in config.py, so swapping providers
never requires touching callers of this module.
"""

import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import before_sleep_log, retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.prompt import SYSTEM_PROMPT, build_mode_instruction

logger = logging.getLogger(__name__)

FALLBACK_REPLY = "Sorry, I'm having a little trouble right now — let me get a human to help you."


class TranscriptionError(RuntimeError):
    """Raised when audio transcription fails after retries are exhausted."""

# Transient/retryable: rate limits, momentary server-side 5xx, connection
# drops, timeouts. NOT retryable: auth failures, bad requests, and other
# APIStatusError subclasses that represent a genuine, non-transient problem
# with the request itself — retrying those would just fail the same way 3
# more times while making the user wait longer for the same fallback message.
_RETRYABLE_LLM_ERRORS = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)

# Northstar One is a Gurugram-based business; the codebase's only other
# timezone convention (conversation_state.py's session "created_at") is UTC,
# but that's internal bookkeeping, not customer-facing — the "what time is
# it right now" context handed to the LLM should reflect local time.
IST = ZoneInfo("Asia/Kolkata")

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Lazily build and cache the OpenAI client from settings."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = OpenAI(api_key=settings.llm_api_key)
    return _client


def _current_datetime() -> datetime:
    """
    Return the current date/time in IST.

    Wrapped in its own function rather than calling datetime.now() inline in
    _build_messages so tests can monkeypatch this one call site to a fixed
    time — datetime.now is a method on an immutable C-implemented type and
    isn't a reliable thing to monkeypatch directly, so the standard pattern
    is to wrap it like this instead. Called fresh on every request (never
    cached), since it must reflect the moment the user is actually chatting.
    """
    return datetime.now(IST)


def _format_current_datetime(now: datetime) -> str:
    """
    Format a datetime human-readably, e.g. "Thursday, August 21, 2026, 4:15 PM IST".

    Built manually (not via a single strftime format string) because the
    no-leading-zero day/hour formatting codes (%-d, %-I / %#d, %#I) are
    glibc/MSVCRT extensions, not portable strftime — %-d raises on Windows
    and %#d raises on Linux, so this needed to work on both.
    """
    weekday_and_month = now.strftime("%A, %B")
    hour_12 = now.strftime("%I").lstrip("0") or "12"
    return f"{weekday_and_month} {now.day}, {now.year}, {hour_12}:{now.strftime('%M %p')} IST"


def _build_messages(mode: str, conversation_history: list, user_message: str) -> list:
    """Assemble system prompt + current date/time + mode instruction + conversation history + new user message."""
    current_datetime_line = f"Current date and time: {_format_current_datetime(_current_datetime())}"
    system_content = f"{SYSTEM_PROMPT.strip()}\n\n{current_datetime_line}\n\n{build_mode_instruction(mode)}"
    return (
        [{"role": "system", "content": system_content}]
        + list(conversation_history)
        + [{"role": "user", "content": user_message}]
    )


@retry(
    retry=retry_if_exception_type(_RETRYABLE_LLM_ERRORS),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _create_chat_completion(client: OpenAI, **kwargs):
    """The single call site that actually hits the LLM API, with retry/backoff on transient errors."""
    return client.chat.completions.create(**kwargs)


def get_agent_reply(
    session_id: str,
    user_message: str,
    mode: str,
    conversation_history: list,
) -> str:
    """
    Generate the assistant's reply for a single conversation turn.

    Builds the full message list (system prompt + mode instruction + history
    + new user message), calls the configured LLM (retrying up to 3 times
    with exponential backoff on transient errors), and returns its reply as
    plain text. On a non-retryable API failure, or after retries are
    exhausted, returns a graceful fallback message instead of raising, so one
    bad LLM call doesn't break the chat.
    """
    settings = get_settings()
    messages = _build_messages(mode, conversation_history, user_message)

    try:
        client = _get_client()
        response = _create_chat_completion(
            client,
            model=settings.llm_model,
            messages=messages,
            timeout=20,
        )
        return response.choices[0].message.content
    except APIError as exc:
        logger.warning("LLM call failed for session %s: %s", session_id, exc)
        return FALLBACK_REPLY
    except Exception:
        logger.exception("Unexpected error generating reply for session %s", session_id)
        return FALLBACK_REPLY


@retry(
    retry=retry_if_exception_type(_RETRYABLE_LLM_ERRORS),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _create_transcription(client: OpenAI, **kwargs):
    """The single call site that actually hits the transcription API, with retry/backoff on transient errors."""
    return client.audio.transcriptions.create(**kwargs)


def transcribe_audio(audio_bytes: bytes, filename: str) -> str:
    """
    Transcribe an audio clip (e.g. .wav, .webm) to text.

    Trade-off (hosted vs. self-hosted Whisper): this calls OpenAI's hosted
    Whisper endpoint via the same client/API key already configured for
    chat, rather than running a self-hosted model (e.g. `openai-whisper` or
    `faster-whisper`). Hosted means no extra model weights, no GPU/CPU
    inference cost on this box, and no heavy extra dependencies (torch etc.)
    in requirements.txt — appropriate for this assignment's scale. The cost
    is that every voice message leaves the process and goes to OpenAI,
    adding network latency and a per-minute-of-audio charge, and the audio
    briefly transits a third party. A self-hosted model would remove that
    network hop, per-call cost, and data-residency concern at the price of
    deploy complexity and needing real compute to run inference on — the
    right call for high volume or strict privacy requirements, but overkill
    here.

    Raises TranscriptionError if transcription fails after retries are
    exhausted, or on a non-retryable API error. Unlike get_agent_reply, this
    has no sensible fallback text to substitute — the whole point of the
    call is to produce the text the rest of the chat pipeline runs on, so a
    failure here is surfaced to the caller rather than silently papered over.
    """
    settings = get_settings()
    try:
        client = _get_client()
        response = _create_transcription(
            client,
            model=settings.transcription_model,
            file=(filename, audio_bytes),
        )
        return response.text
    except APIError as exc:
        logger.warning("Audio transcription failed: %s", exc)
        raise TranscriptionError("Could not transcribe the audio.") from exc
    except TranscriptionError:
        raise
    except Exception as exc:
        logger.exception("Unexpected error transcribing audio")
        raise TranscriptionError("Could not transcribe the audio.") from exc


@retry(
    retry=retry_if_exception_type(_RETRYABLE_LLM_ERRORS),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _create_speech(client: OpenAI, **kwargs):
    """The single call site that actually hits the TTS API, with retry/backoff on transient errors."""
    return client.audio.speech.create(**kwargs)


def synthesize_speech(text: str) -> bytes | None:
    """
    Synthesize `text` to speech (mp3 bytes) via OpenAI's TTS API, for voice-mode replies.

    Trade-off (hosted vs. self-hosted TTS, e.g. Coqui/Piper, or ElevenLabs):
    same reasoning as transcribe_audio's docstring — hosted means no extra
    model/voice assets or inference cost on this box and reuses the existing
    LLM_API_KEY, at the cost of a network hop and per-character cost per
    reply. Kept behind ENABLE_VOICE_SYNTHESIS (default off) specifically
    because it's the more expensive, more failure-prone leg of voice mode:
    voice mode is fully usable as text-only without it.

    Returns the raw audio bytes on success, or None on any failure —
    disabled, no text, retries exhausted, or a non-retryable API error. This
    never raises: unlike a failed chat reply or a failed transcription, a
    failed synthesis has an obvious, harmless fallback already built into
    voice mode (show/speak the text reply as before), so callers should
    treat None as "render the text reply exactly as when synthesis is off."
    """
    settings = get_settings()
    if not settings.enable_voice_synthesis or not text.strip():
        return None

    try:
        client = _get_client()
        response = _create_speech(
            client,
            model=settings.tts_model,
            voice=settings.tts_voice,
            input=text,
            response_format="mp3",
        )
        return response.content
    except APIError as exc:
        logger.warning("Speech synthesis failed: %s", exc)
        return None
    except Exception:
        logger.exception("Unexpected error synthesizing speech")
        return None
