"""
Conversation state management.

Backed by Redis: each session is JSON-serialized (via session_serialization.py)
under a "session:<id>" key with a configurable TTL (SESSION_TTL_SECONDS in
config.py) so abandoned sessions expire automatically. If Redis is
unreachable at startup, this logs a clear warning and falls back to a
process-local in-memory dict instead of crashing, so local development
without Redis still works — see cleanup_expired_sessions() for how that
fallback avoids growing unbounded over a long-running process.
"""

import copy
import logging
from datetime import datetime, timedelta, timezone

import redis

from app.config import get_settings
from app.session_serialization import deserialize_session, serialize_session

logger = logging.getLogger(__name__)


class SessionClosedError(Exception):
    """Raised when a message is added to a session that has already been closed."""


def _new_session(mode: str) -> dict:
    return {
        "history": [],
        "mode": mode,
        "created_at": datetime.now(timezone.utc),
        "closed": False,
    }


class _RedisStore:
    """Session store backed by Redis: one JSON blob per "session:<id>" key."""

    def __init__(self, redis_url: str, ttl_seconds: int) -> None:
        self._client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        self._client.ping()  # fail fast here if Redis is unreachable
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"session:{session_id}"

    def get(self, session_id: str) -> dict | None:
        raw = self._client.get(self._key(session_id))
        return deserialize_session(raw) if raw is not None else None

    def set(self, session_id: str, session: dict) -> None:
        # A fresh TTL on every write means an *active* session never expires
        # mid-conversation, while a genuinely abandoned one still times out.
        self._client.set(self._key(session_id), serialize_session(session), ex=self._ttl_seconds)

    def cleanup_expired(self, max_age_seconds: int) -> int:
        """No-op: Redis already expires keys itself via the TTL set on write."""
        return 0


class _InMemoryStore:
    """Fallback session store: process-local dict, used when Redis is unreachable."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict] = {}

    def get(self, session_id: str) -> dict | None:
        session = self._sessions.get(session_id)
        # Deep-copy out so callers can't mutate stored state without going
        # through set(), matching the Redis store's serialize/deserialize
        # semantics instead of silently aliasing a shared dict.
        return copy.deepcopy(session) if session is not None else None

    def set(self, session_id: str, session: dict) -> None:
        self._sessions[session_id] = copy.deepcopy(session)

    def cleanup_expired(self, max_age_seconds: int) -> int:
        """Remove sessions whose created_at is older than max_age_seconds. Returns count removed."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)
        expired_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if session.get("created_at") and session["created_at"] < cutoff
        ]
        for session_id in expired_ids:
            del self._sessions[session_id]
        return len(expired_ids)


def _build_store():
    settings = get_settings()
    try:
        store = _RedisStore(settings.redis_url, settings.session_ttl_seconds)
        logger.info("conversation_state: connected to Redis at %s", settings.redis_url)
        return store
    except redis.RedisError as exc:
        logger.warning(
            "conversation_state: Redis unreachable at %s (%s) - falling back to an "
            "in-memory session store. Sessions will NOT persist across restarts or be "
            "shared across processes/workers until Redis is available.",
            settings.redis_url,
            exc,
        )
        return _InMemoryStore()


_store = _build_store()


def _load_or_new(session_id: str, mode: str | None = None) -> dict:
    """
    Fetch a session by id, creating a new one if it doesn't exist.

    If mode is given, it's applied whether the session is new or already
    existed (this is what lets get_or_create_session support a mid-
    conversation chat/voice toggle). If mode is None, an existing session's
    mode is left exactly as-is.
    """
    session = _store.get(session_id)
    if session is None:
        session = _new_session(mode or "chat")
    elif mode is not None:
        session["mode"] = mode
    return session


def get_or_create_session(session_id: str, mode: str = "chat") -> dict:
    """
    Return the session dict for session_id, creating it if it doesn't exist.

    If the session already exists, its "mode" is updated to the given mode so
    a mid-conversation chat/voice toggle is reflected on the next turn.
    """
    session = _load_or_new(session_id, mode)
    _store.set(session_id, session)
    return session


def add_message(session_id: str, role: str, content: str) -> None:
    """
    Append a single message to a session's history.

    Raises SessionClosedError if the session has already been closed.
    """
    session = _load_or_new(session_id)
    if session["closed"]:
        raise SessionClosedError(
            f"Session '{session_id}' is closed and cannot accept new messages."
        )
    session["history"].append({"role": role, "content": content})
    _store.set(session_id, session)


def get_history(session_id: str) -> list:
    """Return the message history for a session (empty list if it doesn't exist)."""
    session = _store.get(session_id)
    if session is None:
        return []
    return session["history"]


def close_session(session_id: str) -> None:
    """Mark a session as closed so it can no longer accept new messages."""
    session = _load_or_new(session_id)
    session["closed"] = True
    _store.set(session_id, session)


def cleanup_expired_sessions(max_age_seconds: int | None = None) -> int:
    """
    Remove sessions older than max_age_seconds from the active store.

    A no-op when backed by Redis (TTL already expires keys there); this only
    does real work for the in-memory fallback, where nothing else bounds the
    dict's size over a long-running process. Defaults to
    settings.session_ttl_seconds. Returns the number of sessions removed.
    """
    ttl = max_age_seconds if max_age_seconds is not None else get_settings().session_ttl_seconds
    return _store.cleanup_expired(ttl)
