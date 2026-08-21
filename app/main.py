"""
FastAPI application entrypoint and route definitions.
"""

import asyncio
import base64
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.analytics import extract_analytics
from app.config import get_settings
from app.conversation_state import (
    SessionClosedError,
    add_message,
    close_session,
    cleanup_expired_sessions,
    get_history,
    get_or_create_session,
)
from app.llm_service import TranscriptionError, get_agent_reply, synthesize_speech, transcribe_audio
from app.models import (
    AnalyticsResponse,
    ChatRequest,
    ChatResponse,
    EndSessionRequest,
    Mode,
    VoiceChatResponse,
)

logger = logging.getLogger(__name__)

# Fail fast at startup (not on first request) if required config is missing.
settings = get_settings()

# --------------------------------------------------------------------------
# API key auth — required on /chat and /end-session, not on /health or /static/*
# --------------------------------------------------------------------------

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    """Reject the request with 401 unless X-API-Key matches APP_API_KEY."""
    if not api_key or api_key != settings.app_api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-API-Key header.",
        )


# --------------------------------------------------------------------------
# Rate limiting — keyed by client IP, configurable via RATE_LIMIT_PER_MINUTE
# --------------------------------------------------------------------------

limiter = Limiter(key_func=get_remote_address)
_rate_limit = f"{settings.rate_limit_per_minute}/minute"


async def _rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "detail": f"Too many requests (limit: {settings.rate_limit_per_minute}/minute). "
            "Please slow down and try again shortly."
        },
    )


# --------------------------------------------------------------------------
# Background cleanup of the in-memory session store (no-op under Redis, whose
# TTL already expires keys on its own)
# --------------------------------------------------------------------------


async def _periodic_session_cleanup(interval_seconds: int) -> None:
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            removed = cleanup_expired_sessions()
            if removed:
                logger.info("Session cleanup: removed %d expired in-memory session(s).", removed)
        except Exception:
            logger.exception("Session cleanup task failed unexpectedly.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(
        _periodic_session_cleanup(settings.session_cleanup_interval_seconds)
    )
    try:
        yield
    finally:
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup_task


app = FastAPI(title="Huvo Northstar Agent", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


_MAX_VOICE_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB — matches OpenAI's Whisper API upload limit


def _process_chat_message(session_id: str, message: str, mode: str) -> str:
    """
    Shared chat-turn logic used by both /chat and /chat/voice: look up/create
    the session, reject a closed one, append the user message, generate the
    agent's reply, store it, and return the reply text.
    """
    session = get_or_create_session(session_id, mode)
    if session["closed"]:
        raise HTTPException(
            status_code=409,
            detail=f"Session '{session_id}' is closed and cannot accept new messages.",
        )

    try:
        add_message(session_id, "user", message)
    except SessionClosedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # History now includes the user message just appended above; drop it here
    # since get_agent_reply appends the new user message itself.
    prior_history = get_history(session_id)[:-1]
    reply = get_agent_reply(
        session_id=session_id,
        user_message=message,
        mode=session["mode"],
        conversation_history=prior_history,
    )
    add_message(session_id, "assistant", reply)
    return reply


def _maybe_synthesize_speech(mode: str, reply: str) -> tuple[str | None, str | None]:
    """
    Return (audio_base64, audio_format) for a voice-mode reply, or (None, None)
    if not applicable.

    Synthesis only runs at all when mode == "voice" — chat mode never pays
    for or waits on it. Whether it actually happens beyond that (feature
    flag on, synthesis didn't fail) is decided inside synthesize_speech
    itself; either way, (None, None) here means "just show/speak the text
    reply, exactly like voice mode has always worked" — text-only voice mode
    is the fallback, not an error state.
    """
    if mode != "voice":
        return None, None
    audio_bytes = synthesize_speech(reply)
    if audio_bytes is None:
        return None, None
    return base64.b64encode(audio_bytes).decode("ascii"), "mp3"


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_rate_limit)
def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    """Accept a user message for a session and return the bot's reply."""
    reply = _process_chat_message(payload.session_id, payload.message, payload.mode)
    audio_base64, audio_format = _maybe_synthesize_speech(payload.mode, reply)
    return ChatResponse(
        reply=reply,
        session_id=payload.session_id,
        audio_base64=audio_base64,
        audio_format=audio_format,
    )


@app.post("/chat/voice", response_model=VoiceChatResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_rate_limit)
def chat_voice(
    request: Request,
    session_id: str = Form(...),
    mode: Mode = Form("voice"),
    audio: UploadFile = File(...),
) -> VoiceChatResponse:
    """
    Accept an audio upload (.wav, .webm, etc.), transcribe it, and run the
    transcribed text through the same chat logic as /chat. The response
    includes the transcription alongside the reply so the frontend can show
    the user what was heard — that's what lets them catch a transcription
    error before it derails the conversation.
    """
    audio_bytes = audio.file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio_bytes) > _MAX_VOICE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file too large (max {_MAX_VOICE_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    try:
        transcription = transcribe_audio(audio_bytes, audio.filename or "audio.webm")
    except TranscriptionError as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not transcribe the audio. Please try again or use text chat.",
        ) from exc

    reply = _process_chat_message(session_id, transcription, mode)
    audio_base64, audio_format = _maybe_synthesize_speech(mode, reply)
    return VoiceChatResponse(
        transcription=transcription,
        reply=reply,
        session_id=session_id,
        audio_base64=audio_base64,
        audio_format=audio_format,
    )


@app.post("/end-session", response_model=AnalyticsResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(_rate_limit)
def end_session(request: Request, payload: EndSessionRequest) -> AnalyticsResponse:
    """Finalize a session and return its extracted analytics."""
    history = get_history(payload.session_id)
    close_session(payload.session_id)
    analytics = extract_analytics(payload.session_id, history)
    return AnalyticsResponse(session_id=payload.session_id, analytics=analytics)
