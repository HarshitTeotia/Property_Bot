"""
Serialization/deserialization for the session dict, so it can round-trip
cleanly through Redis as a JSON string.

In memory, a session's "created_at" is a real datetime object (so cleanup
logic can do normal datetime arithmetic on it) — but datetime isn't natively
JSON-serializable. This module is the single place that converts it to/from
an ISO 8601 string at the JSON boundary, so conversation_state.py never has
to think about it.
"""

import json
from datetime import datetime


def serialize_session(session: dict) -> str:
    """Serialize a session dict to a JSON string, encoding created_at as ISO 8601."""
    payload = dict(session)
    created_at = payload.get("created_at")
    if isinstance(created_at, datetime):
        payload["created_at"] = created_at.isoformat()
    return json.dumps(payload)


def deserialize_session(raw: str) -> dict:
    """Parse a JSON string back into a session dict, decoding created_at to a datetime."""
    payload = json.loads(raw)
    created_at = payload.get("created_at")
    if isinstance(created_at, str):
        payload["created_at"] = datetime.fromisoformat(created_at)
    return payload
