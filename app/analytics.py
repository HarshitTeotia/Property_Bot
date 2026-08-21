"""
Analytics extraction.

Runs a separate, focused LLM call (not the conversational sales agent) over a
session's full transcript to derive structured analytics (intent, interest
level, objections, outcome, etc.).
"""

import json
import logging

from openai import APIError, OpenAI
from tenacity import before_sleep_log, retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.llm_service import _RETRYABLE_LLM_ERRORS

logger = logging.getLogger(__name__)

ANALYTICS_SYSTEM_PROMPT = """
You are an analytics extraction engine for a real-estate sales conversation transcript. You
are not the sales assistant — you only read a finished conversation between a customer and the
AI sales assistant "Aanya" (representing Northstar One, Sector 79, Gurugram) and extract
structured analytics about the customer's intent, interest, and the outcome.

Return only valid JSON matching this exact schema, no extra text:
{
  "budget_mentioned": string or null,
  "configuration_interest": one of "2 BHK", "3 BHK", "undecided", or null,
  "interest_level": one of "hot", "warm", "cold",
  "site_visit_status": one of "booked", "declined", "not_discussed", "failed",
  "follow_up_required": boolean,
  "follow_up_time": string or null,
  "opted_out": boolean,
  "escalated_to_human": boolean,
  "objections_raised": array of strings, e.g. ["price", "trust/RERA"],
  "summary": string, a 1-2 sentence human-readable summary
}

Base every field only on what is explicit or clearly implied in the transcript. Use null,
false, an empty array, or the "not_discussed" / "cold" defaults when something was not
discussed. Return only the JSON object itself — no markdown code fences, no commentary, no
extra text before or after it.
"""

DEFAULT_ANALYTICS: dict = {
    "budget_mentioned": None,
    "configuration_interest": None,
    "interest_level": "cold",
    "site_visit_status": "not_discussed",
    "follow_up_required": False,
    "follow_up_time": None,
    "opted_out": False,
    "escalated_to_human": False,
    "objections_raised": [],
    "summary": "Analytics could not be generated for this session.",
    "extraction_failed": False,
}

ANALYTICS_EXTRACTION_FAILURE_LOG_PREFIX = "ANALYTICS_EXTRACTION_FAILURE"

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Lazily build and cache the OpenAI client from settings."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = OpenAI(api_key=settings.llm_api_key)
    return _client


def _format_transcript(history: list) -> str:
    """Render a session's message history as a plain-text transcript."""
    if not history:
        return "(empty conversation — no messages were exchanged)"
    lines = [f"{message.get('role', 'unknown')}: {message.get('content', '')}" for message in history]
    return "\n".join(lines)


def _strip_code_fences(text: str) -> str:
    """Strip ```json ... ``` fences if the model wrapped its output despite instructions."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:]
    return stripped.strip()


# Two independent, deliberately small retry layers wrap this call:
#   1. Here: retry on a transient API error (rate limit, momentary 5xx,
#      timeout, connection drop) — up to 2 attempts.
#   2. In extract_analytics(): retry on a JSON-decode failure by re-running
#      the whole call — up to 2 iterations.
# These are separate concerns (a failed request vs. a malformed response)
# and layer multiplicatively, so both are kept small: 2 outer x 2 inner = 4
# API calls in the true worst case, not an open-ended retry storm.
@retry(
    retry=retry_if_exception_type(_RETRYABLE_LLM_ERRORS),
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=2),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _create_analytics_completion(client: OpenAI, **kwargs):
    return client.chat.completions.create(**kwargs)


def _call_extraction_llm(history: list) -> str:
    """Make the focused analytics-extraction LLM call and return its raw text output."""
    settings = get_settings()
    client = _get_client()
    transcript = _format_transcript(history)
    response = _create_analytics_completion(
        client,
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": ANALYTICS_SYSTEM_PROMPT},
            {"role": "user", "content": f"Conversation transcript:\n\n{transcript}"},
        ],
        response_format={"type": "json_object"},
        timeout=20,
    )
    return response.choices[0].message.content


def extract_analytics(session_id: str, history: list) -> dict:
    """
    Analyze a session's full transcript with a focused LLM call and return
    structured analytics matching the schema in ANALYTICS_SYSTEM_PROMPT.

    On a JSON parse failure, retries the whole call once (2 iterations
    total). Each of those iterations independently retries a transient API
    error up to 2 times (see _create_analytics_completion) — so the combined
    worst case is 4 underlying API calls, not 2x2 compounding indefinitely.
    If every attempt still fails to parse, or a non-transient API error
    occurs, returns a safe default analytics object (with
    extraction_failed=True) instead of raising, so a caller can tell
    "genuinely cold lead" apart from "we don't actually know — the
    extraction call failed."
    """
    last_error: Exception | None = None

    for attempt in range(2):
        try:
            raw = _call_extraction_llm(history)
            parsed = json.loads(_strip_code_fences(raw))
            parsed.setdefault("extraction_failed", False)
            return parsed
        except json.JSONDecodeError as exc:
            last_error = exc
            logger.warning(
                "Analytics JSON parse failed for session %s (attempt %d): %r",
                session_id,
                attempt + 1,
                raw,
            )
        except APIError as exc:
            last_error = exc
            logger.warning("Analytics LLM call failed for session %s: %s", session_id, exc)
            break
        except Exception as exc:
            last_error = exc
            logger.exception("Unexpected error extracting analytics for session %s", session_id)
            break

    # Structured, greppable failure line for monitoring tools to pick up on —
    # deliberately loud rather than silently masked by the default fallback.
    logger.error(
        "%s session_id=%s error=%r",
        ANALYTICS_EXTRACTION_FAILURE_LOG_PREFIX,
        session_id,
        last_error,
    )

    return {
        **DEFAULT_ANALYTICS,
        "summary": f"Analytics extraction failed for session '{session_id}'.",
        "extraction_failed": True,
    }
