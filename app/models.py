"""
Pydantic request/response schemas shared across routes.
"""

from typing import Literal

from pydantic import BaseModel

Mode = Literal["chat", "voice"]


class ChatRequest(BaseModel):
    """Incoming chat message from the frontend."""

    session_id: str
    message: str
    mode: Mode = "chat"


class ChatResponse(BaseModel):
    """Outgoing bot reply sent back to the frontend."""

    reply: str
    session_id: str
    # Populated only when mode == "voice" and ENABLE_VOICE_SYNTHESIS is on and
    # synthesis succeeded; None otherwise, meaning: render `reply` as text,
    # same as voice mode has always behaved.
    audio_base64: str | None = None
    audio_format: str | None = None


class VoiceChatResponse(BaseModel):
    """Outgoing transcription + bot reply for a /chat/voice audio upload."""

    transcription: str
    reply: str
    session_id: str
    audio_base64: str | None = None
    audio_format: str | None = None


class EndSessionRequest(BaseModel):
    """Request to finalize and close out a session."""

    session_id: str


class AnalyticsPayload(BaseModel):
    """Structured analytics extracted from a conversation transcript."""

    budget_mentioned: str | None = None
    configuration_interest: str | None = None
    interest_level: str = "cold"
    site_visit_status: str = "not_discussed"
    follow_up_required: bool = False
    follow_up_time: str | None = None
    opted_out: bool = False
    escalated_to_human: bool = False
    objections_raised: list[str] = []
    summary: str = ""
    extraction_failed: bool = False


class AnalyticsResponse(BaseModel):
    """Structured analytics extracted from a conversation."""

    session_id: str
    analytics: AnalyticsPayload
